"""Deep-model variants ported from `Untitled-3 copy 6.ipynb`, registered into bench.py.

Architecture is kept EXACTLY as implemented in the notebook (two GINEConv layers with
BatchNorm + dropout + residual, global mean pool -> 64; ChemBERTa CLS -> 768; vector gate
over the 832-d concatenation; 832->128->2 head).  It is deliberately NOT "corrected" into
the GAT+GCN the thesis text describes -- the point is to benchmark what produced the results.

Two fixes only, per spec:
  1. one-hot hybridization + atomic number (were raw enums cast to float, which the network
     read as ordered magnitudes)
  2. early stopping on VALIDATION auc, not test

One documented deviation: differential learning rates (ChemBERTa 2e-5, GNN/head 1e-3),
which is what the thesis text states it does.  The notebook used a single 2e-5 for
everything, which would starve the from-scratch GNN and make the ablation meaningless.

Added for Paper 1 (decision D1: keep the architecture AS WRITTEN): gatgcn_only /
gatgcn_concat / gatgcn_gated.  These are the draft's Sec. 3.2-3.4 encoder -- five raw
scalar node features -> Linear 64 -> GATConv(10 heads, dropout 0.2) -> GCNConv(640) ->
max||mean readout (1280) -> Linear 64 -- with the same ChemBERTa branch, gate, head,
optimiser, validation-only early stopping and seeds as the GINE variants.  The GINE
variants above are untouched (same code path, same parameter initialisation order).

gatgcn_oh_only / gatgcn_oh_concat / gatgcn_oh_gated: the same GAT-GCN encoder fed the
33-d one-hot features the GINE variants use instead of the five raw scalars.  The raw-vs-
one-hot control (gatgcn_oh_only vs gatgcn_only, 5 seeds x 4 settings) met the pre-registered
rule (one-hot better by >= 0.02 ROC-AUC in 4 of 4 settings), so the one-hot trio is the
Paper 1 model; the raw trio is kept only as the 'as written' reference (decision log in
bace1_earlier_draft/GATGCN_RUN.md).

v5 Stage D (rules: bace1_earlier_draft/PAPER1_V5_STAGE_D_RULES.md), additive; defaults reproduce the code above:
  train_frac            make_runner option: random seed-dependent subsample of the TRAINING split (bench.subsample_train).
  BACE_CHEMBERTA        environment variable: encoder checkpoint (default = CKPT as before).  BACE_TRUST_REMOTE_CODE=1 allows hub code (MoLFormer).
  chemberta_desc/_ecfp  ChemBERTa [CLS] || ReLU(Linear(n_feat, 64)) of the standardised RDKit descriptors / ECFP4 bits (bench.feature_block).

v5 Stage E (rules: bace1_earlier_draft/PAPER1_V5_STAGE_E_RULES.md), additive: gatgcn_oh_gated_ablate / gatgcn_oh_gated_auxmd with a D2 checkpoint, rows <variant>_ck_<tag>
  (tags mtr77, pubchem10m).  Every layer that touches the ChemBERTa vector takes its width from the checkpoint's hidden_size (gate, linear1, the _norm LayerNorm); nothing is hard-coded to 768 / 832.
"""
import os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from rdkit import Chem
from torch_geometric.nn import (GINEConv, GATConv, GCNConv, BatchNorm,
                                global_mean_pool, global_max_pool)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from transformers import AutoTokenizer, AutoModel
import bench

# Compute nodes have no runtime internet (HPC_EXECUTION_GUIDE Sec 2), so the weights must
# already be on disk.  scripts/prefetch_models.py populates this cache on the login node.
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DEFAULT_CKPT = "seyonec/ChemBERTa-zinc-base-v1"
CKPT = os.environ.get("BACE_CHEMBERTA", DEFAULT_CKPT)
_RC = {'trust_remote_code': True} if os.environ.get("BACE_TRUST_REMOTE_CODE") == "1" else {}   # hub code only when asked for
PAD_LEN = 128        # fixed shape: p99 of SMILES token length is 114
def pick_device(variant):
    """Device per variant.  Measured on this M2: ChemBERTa is 4.2x FASTER on MPS
    (0.66 vs 2.80 s/step) but the GINE stack is ~28x SLOWER there (tiny per-graph ops,
    so kernel-launch overhead dominates).  Split accordingly."""
    if torch.cuda.is_available():
        return torch.device('cuda')          # CUDA has no small-op penalty; use it for all
    if variant in ('gnn_only', 'gatgcn_only', 'gatgcn_oh_only'):
        return torch.device('cpu')           # MPS only: GINE stack is ~28x slower there
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

ELEMS = [5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]           # B C N O F Si P S Cl Br I
HYBS = [Chem.rdchem.HybridizationType.S, Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2]
CHARGES = [-2, -1, 0, 1, 2]
NODE_DIM = (len(ELEMS)+1) + 7 + (len(CHARGES)+1) + (len(HYBS)+1) + 1     # 12+7+6+7+1 = 33

def _oh(v, vocab):
    x = [0.0]*(len(vocab)+1)
    x[vocab.index(v) if v in vocab else len(vocab)] = 1.0
    return x

def atom_features(mol):
    out = []
    for a in mol.GetAtoms():
        deg = [0.0]*7; deg[min(a.GetDegree(), 6)] = 1.0
        out.append(_oh(a.GetAtomicNum(), ELEMS) + deg + _oh(a.GetFormalCharge(), CHARGES)
                   + _oh(a.GetHybridization(), HYBS) + [float(a.GetIsAromatic())])
    return torch.tensor(out, dtype=torch.float)

def atom_features_raw(mol):
    """The draft's five node features as raw scalars (Sec. 3.2): atomic number, degree,
    formal charge, hybridisation (RDKit enum, integer-encoded), aromaticity (0/1).  Not
    one-hot and not rescaled -- this is what the described GAT-GCN is fed."""
    return torch.tensor([[float(a.GetAtomicNum()), float(a.GetDegree()), float(a.GetFormalCharge()),
                          float(int(a.GetHybridization())), float(a.GetIsAromatic())]
                         for a in mol.GetAtoms()], dtype=torch.float)

RAW_NODE_DIM = 5

def edge_features(mol):
    ei, ea = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = [b.GetBondTypeAsDouble(), float(b.GetIsConjugated()), float(b.IsInRing())]
        ei += [(i, j), (j, i)]; ea += [f, f]
    if not ei:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 3), dtype=torch.float)
    return torch.tensor(ei, dtype=torch.long).T, torch.tensor(ea, dtype=torch.float)

TOK = AutoTokenizer.from_pretrained(CKPT, **_RC)

def build_dataset(df, raw=False, feats=None):
    """Carry the SMILES string, not a fixed-width token tensor, so batches can be padded
    dynamically.  Median SMILES is 47 tokens against a 128 max_length, so padding to the
    batch maximum instead of a global 128 is a ~2.5x saving with no change in semantics."""
    ds = []
    for k, s in enumerate(df['canonical_smiles'].tolist()):
        m = Chem.MolFromSmiles(s)
        ei, ea = edge_features(m)
        d = Data(x=atom_features_raw(m) if raw else atom_features(m), edge_index=ei, edge_attr=ea,
                 y=torch.tensor(int(df['y'].iloc[k]), dtype=torch.long))
        d.smiles = s                      # PyG collates non-tensor attrs into a list
        if feats is not None: d.feat = torch.from_numpy(feats[k:k+1])      # (1, n_feat) -> (B, n_feat) per batch
        ds.append(d)
    return ds

class CustomGNN(nn.Module):
    def __init__(self, gnn_in, h=64, dropout=0.2):
        super().__init__()
        self.node_proj = nn.Linear(gnn_in, h)
        mk = lambda: nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.conv1, self.conv2 = GINEConv(mk(), edge_dim=3), GINEConv(mk(), edge_dim=3)
        self.bn1, self.bn2 = BatchNorm(h), BatchNorm(h)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_proj(x)
        h = self.dropout(self.bn1(F.relu(self.conv1(x, edge_index, edge_attr))))
        hr = h
        h = self.dropout(self.bn2(F.relu(self.conv2(h, edge_index, edge_attr))))
        return global_mean_pool(h + hr, batch)

class GATGCN(nn.Module):
    """Graph encoder as described in the draft, Sec. 3.2 Eqs. (1)-(4).  Node features and
    connectivity only (the draft says edge features are not used); no BatchNorm, no
    residual.  edge_attr is accepted and ignored so it is a drop-in for CustomGNN."""
    def __init__(self, in_dim=RAW_NODE_DIM, h=64, heads=10, final_relu=True, dropout=0.2):
        super().__init__()
        self.final_relu = final_relu                                # False only for the *_norm variant
        self.node_proj = nn.Linear(in_dim, h)                       # Eq. (1): 5 -> 64
        self.gat = GATConv(h, h, heads=heads, dropout=dropout)      # Eq. (2): 10 heads, concat -> 640
        self.gcn = GCNConv(h * heads, h * heads)                    # Eq. (3): 640 -> 640
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(2 * h * heads, h)                  # Eq. (4): 1280 -> 64
    def forward(self, x, edge_index, edge_attr, batch):
        x = F.relu(self.node_proj(x))
        x = F.relu(self.gat(x, edge_index))
        x = self.dropout(F.relu(self.gcn(x, edge_index)))
        z = self.readout(torch.cat([global_max_pool(x, batch), global_mean_pool(x, batch)], dim=1))
        return F.relu(z) if self.final_relu else z

GATGCN_BASE = {'gatgcn_only': 'gnn_only', 'gatgcn_concat': 'concat_fusion',
               'gatgcn_gated': 'gated_fusion',     # which GINE variant each one mirrors
               'gatgcn_oh_only': 'gnn_only', 'gatgcn_oh_concat': 'concat_fusion',
               'gatgcn_oh_gated': 'gated_fusion',  # one-hot input, see docstring
               'gatgcn_oh_gated_ablate': 'gated_fusion',  # same model; also records branch-ablation metrics
               'gatgcn_oh_gated_diag': 'gated_fusion',    # same model; ablation + branch diagnostics (review round 2)
               'gatgcn_oh_gated_norm': 'gated_fusion',    # + LayerNorm per branch, no terminal ReLU on the graph projection
               # review round 3: remedies for an ignored graph branch, all on the _norm architecture
               'gatgcn_oh_gated_aux': 'gated_fusion',     # + auxiliary classifier on the graph vector alone (loss weight AUX_W)
               'gatgcn_oh_gated_mdrop': 'gated_fusion',   # + ChemBERTa vector zeroed for a random MDROP_P of training samples
               'gatgcn_oh_gated_auxmd': 'gated_fusion'}   # both
FEAT_KIND = {'chemberta_desc': 'desc', 'chemberta_ecfp': 'ecfp'}   # Stage D4: ChemBERTa-only + a feature branch
FEAT_H = 64
RAW_FEATS = {'gatgcn_only', 'gatgcn_concat', 'gatgcn_gated'}   # fed the five raw scalars
NORM_VARIANTS = {'gatgcn_oh_gated_norm', 'gatgcn_oh_gated_aux', 'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd'}
AUX_VARIANTS = {'gatgcn_oh_gated_aux', 'gatgcn_oh_gated_auxmd'}
MDROP_VARIANTS = {'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd'}
AUX_W, MDROP_P = 0.5, 0.3                       # fixed in advance (review_round.py, section R); never tuned
ABLATE_VARIANTS = {'gatgcn_oh_gated_ablate', 'gatgcn_oh_gated_diag'} | NORM_VARIANTS

class Model(nn.Module):
    def __init__(self, variant, gnn_h=64, bert_h=768, dropout=None, record_parts=False, n_feat=0):
        super().__init__()
        self.variant = variant
        base = 'chemberta_only' if variant in FEAT_KIND else GATGCN_BASE.get(variant, variant)
        self.use_gnn = base in ('gnn_only', 'concat_fusion', 'gated_fusion')
        self.use_bert = base in ('chemberta_only', 'concat_fusion', 'gated_fusion')
        # tuning hook (src/tune.py): dropout=None keeps every layer's native p (graph encoders 0.2, ChemBERTa's own);
        # a float sets p on every dropout layer: graph-encoder Dropout and GAT attention dropout, ChemBERTa hidden and attention dropout.
        dp = {} if dropout is None else {'dropout': dropout}
        if self.use_gnn:
            if variant in GATGCN_BASE:
                self.gnn = GATGCN(in_dim=RAW_NODE_DIM if variant in RAW_FEATS else NODE_DIM, h=gnn_h,
                                  final_relu=variant not in NORM_VARIANTS, **dp)
            else:
                self.gnn = CustomGNN(NODE_DIM, gnn_h, **dp)
        if self.use_bert:
            bp = {} if dropout is None else {'hidden_dropout_prob': dropout, 'attention_probs_dropout_prob': dropout}
            if CKPT == DEFAULT_CKPT:
                self.chembert = AutoModel.from_pretrained(CKPT, **bp)
            else:                                    # another checkpoint: refuse silently random-initialised encoder weights
                self.chembert, info = AutoModel.from_pretrained(CKPT, output_loading_info=True, **bp, **_RC)
                miss = [k for k in info['missing_keys'] if 'pooler' not in k]
                assert not miss, f'{CKPT}: encoder weights missing from the checkpoint, e.g. {miss[:3]}'
            bert_h = self.chembert.config.hidden_size            # 768 for the default checkpoint
        self.feat_proj = nn.Linear(n_feat, FEAT_H) if variant in FEAT_KIND else None
        d = (gnn_h if self.use_gnn else 0) + (bert_h if self.use_bert else 0) + (FEAT_H if self.feat_proj is not None else 0)
        self.d, self.gnn_h = d, gnn_h
        self.gate = nn.Sequential(nn.Linear(d, d), nn.Sigmoid()) if base == 'gated_fusion' else None
        self.linear1, self.linear2 = nn.Linear(d, 128), nn.Linear(128, 2)
        self.last_gate = None
        self.ablate, self.fill_mode, self.fill = None, 'zero', {}   # branch ablation (inference only)
        self.record_parts = variant in ABLATE_VARIANTS or record_parts
        self.norm = variant in NORM_VARIANTS
        self.aux = nn.Linear(gnn_h, 2) if variant in AUX_VARIANTS else None   # graph-only classifier (training signal + test AUC)
        self.mdrop = variant in MDROP_VARIANTS
        self.aux_logits = None
        if self.norm:                                   # scale-match the two branches before concatenation
            self.ln_gnn, self.ln_bert = nn.LayerNorm(gnn_h), nn.LayerNorm(bert_h)
    def forward(self, data):
        parts = []
        if self.use_gnn:
            parts.append(self.gnn(data.x, data.edge_index, data.edge_attr, data.batch))
        if self.use_bert:
            smis = data.smiles if isinstance(data.smiles, list) else [data.smiles]
            # Pad to a FIXED bucket, not to the batch maximum.  Dynamic padding looks
            # cheaper but changes the tensor shape every step, which defeats MPS kernel
            # caching and measured 6.4x SLOWER end-to-end (4.25 vs 0.66 s/step).
            enc = TOK(smis, padding='max_length', truncation=True, max_length=PAD_LEN,
                      return_tensors='pt')
            dev = next(self.chembert.parameters()).device
            out = self.chembert(input_ids=enc['input_ids'].to(dev),
                                attention_mask=enc['attention_mask'].to(dev))
            parts.append(out.last_hidden_state[:, 0, :])
        if self.feat_proj is not None:
            parts.append(F.relu(self.feat_proj(data.feat)))
        if self.norm:
            parts = [self.ln_gnn(parts[0]), self.ln_bert(parts[1])]
        if self.aux is not None: self.aux_logits = self.aux(parts[0])
        if self.mdrop and self.training:                      # force the classifier to use the graph vector
            keep = (torch.rand(parts[1].size(0), 1, device=parts[1].device) >= MDROP_P).to(parts[1].dtype)
            parts[1] = parts[1] * keep
        if self.record_parts: self.last_parts = [p.detach().float().cpu() for p in parts]
        if self.ablate is not None and len(parts) == 2:      # replace one branch's vector before the gate
            i = 0 if self.ablate == 'gnn' else 1
            parts[i] = (self.fill[self.ablate].to(parts[i].device).expand_as(parts[i])
                        if self.fill_mode == 'mean' else torch.zeros_like(parts[i]))
        h = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        if self.gate is not None:
            g = self.gate(h); h = h * g; self.last_gate = g.detach().float().cpu()
        return self.linear2(F.relu(self.linear1(h)))

@torch.no_grad()
def _probs(model, loader, DEV):
    model.eval(); P, Y = [], []
    for d in loader:
        d = d.to(DEV)
        P.append(torch.softmax(model(d), 1)[:, 1].float().cpu().numpy())   # PROBABILITIES
        Y.append(d.y.cpu().numpy())
    return np.concatenate(Y), np.concatenate(P)

def make_runner(variant, epochs=20, patience=5, bs=64, lr_bert=2e-5, lr_rest=1e-3, weight_decay=None,
                dropout=None, force_ablate=False, train_frac=1.0, expect_ckpt=None):
    """The keyword arguments after `bs` are the src/tune.py hooks; their defaults reproduce the runner exactly
    (weight_decay=None -> AdamW's own default 0.01; dropout=None -> native dropout p; force_ablate=False ->
    ablation/diagnostic metrics only for ABLATE_VARIANTS).  force_ablate records them for a plain gated variant too.
    Stage D: train_frac < 1 trains on that fraction of the training split (validation and test unchanged); expect_ckpt is the
    checkpoint this row name stands for (None = the default) and the run refuses to start with another one."""
    assert 0.0 < train_frac <= 1.0, train_frac
    assert not force_ablate or GATGCN_BASE.get(variant, variant) == 'gated_fusion', variant
    abl = force_ablate or variant in ABLATE_VARIANTS
    def run(df, tr, va, te, seed, preds_path=None):
        assert CKPT == (expect_ckpt or DEFAULT_CKPT), f'row name stands for {expect_ckpt or DEFAULT_CKPT}, process has {CKPT} (BACE_CHEMBERTA)'
        torch.manual_seed(seed); np.random.seed(seed)
        DEV = pick_device(variant)
        feats = None
        if variant in FEAT_KIND:       # statistics from the full training split of this run, before any subsampling
            feats = bench.feature_block(bench.featurize(df['canonical_smiles'].tolist()), tr, FEAT_KIND[variant])
        if train_frac < 1.0: tr = bench.subsample_train(tr, train_frac, seed)
        ds = build_dataset(df, raw=variant in RAW_FEATS, feats=feats)
        L = lambda idx, sh: DataLoader([ds[i] for i in idx], batch_size=bs, shuffle=sh)
        ltr, lva, lte = L(tr, True), L(va, False), L(te, False)
        model = Model(variant, dropout=dropout, record_parts=force_ablate,
                      n_feat=0 if feats is None else feats.shape[1]).to(DEV)
        groups = []
        if model.use_bert: groups.append({'params': model.chembert.parameters(), 'lr': lr_bert})
        rest = [p for n, p in model.named_parameters() if not n.startswith('chembert.')]
        groups.append({'params': rest, 'lr': lr_rest})
        opt = torch.optim.AdamW(groups) if weight_decay is None else torch.optim.AdamW(groups, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)
        crit = nn.CrossEntropyLoss()
        best_auc, best_state, bad, best_gate = -1, None, 0, None
        import time as _t
        for ep in range(epochs):
            model.train(); _e0 = _t.time(); _nb = 0
            for d in ltr:
                d = d.to(DEV); opt.zero_grad()
                loss = crit(model(d), d.y)
                if model.aux is not None: loss = loss + AUX_W * crit(model.aux_logits, d.y)
                loss.backward(); opt.step(); _nb += 1
            _tr = _t.time() - _e0
            yv, pv = _probs(model, lva, DEV)                     # VALIDATION only
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
            print(f"      [{variant} s{seed}] ep{ep+1}/{epochs} {_tr:.1f}s "
                  f"({_tr/max(_nb,1):.2f}s/step, {_nb} steps) val_auc={auc:.4f} dev={DEV.type}",
                  flush=True)
            sched.step(auc)
            if auc > best_auc:
                best_auc, bad = auc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_gate = model.last_gate.mean(0).numpy() if model.last_gate is not None else None
            else:
                bad += 1
                if bad >= patience: break
        model.load_state_dict(best_state)
        yt, pt = _probs(model, lte, DEV)                          # test touched once
        if preds_path: bench.save_predictions(preds_path, df, te, yt, pt)
        r = bench.metrics(yt, pt); r['val_auc'] = float(best_auc)
        if train_frac < 1.0: r['train_frac'], r['n_train'] = train_frac, int(len(tr))
        if CKPT != DEFAULT_CKPT: r['ckpt'] = CKPT
        if feats is not None: r['n_feat'] = int(feats.shape[1])
        if abl:
            # Modality ablation at the selected checkpoint: replace one branch's vector (before the gate)
            # by zeros, or by its mean over the VALIDATION set, and re-score the test set. No retraining.
            model.eval(); sums = {'gnn': 0., 'bert': 0.}; n = 0
            with torch.no_grad():
                for d in lva:
                    model(d.to(DEV)); gp, bp = model.last_parts
                    sums['gnn'] = sums['gnn'] + gp.sum(0); sums['bert'] = sums['bert'] + bp.sum(0); n += len(gp)
            fills = {k: (v / n).unsqueeze(0) for k, v in sums.items()}
            for mode in ('zero', 'mean'):
                for branch in ('gnn', 'bert'):
                    model.ablate, model.fill_mode, model.fill = branch, mode, fills
                    ya, pa = _probs(model, lte, DEV)
                    ma = bench.metrics(ya, pa)
                    for k in ('roc_auc', 'bal_acc', 'mcc', 'accuracy'):
                        r[f'abl_{mode}_{branch}_{k}'] = float(ma[k])
            model.ablate = None
            # Branch diagnostics on the TEST set at the selected checkpoint (does the graph vector carry anything?).
            W1 = model.linear1.weight.detach().float().cpu()
            W1g, W1b = W1[:, :model.gnn_h], W1[:, model.gnn_h:]
            zf, dead, ng, nb, cg, cb, n2 = 0., None, 0., 0., 0., 0., 0
            with torch.no_grad():
                for d in lte:
                    model(d.to(DEV)); gp, bp = model.last_parts; g = model.last_gate
                    zf += float((gp == 0).float().sum()); n2 += len(gp)
                    z = (gp == 0).all(0); dead = z if dead is None else (dead & z)
                    ng += float(gp.norm(dim=1).sum()); nb += float(bp.norm(dim=1).sum())
                    cg += float(((gp * g[:, :model.gnn_h]) @ W1g.T).norm(dim=1).sum())
                    cb += float(((bp * g[:, model.gnn_h:]) @ W1b.T).norm(dim=1).sum())
            r['diag_gnn_zero_frac'] = zf / (n2 * model.gnn_h)
            r['diag_gnn_dead_units'] = float(dead.float().mean())      # units that are 0 for every test molecule
            r['diag_gnn_norm'], r['diag_bert_norm'] = ng / n2, nb / n2   # mean L2 norm of each branch vector
            r['diag_w1_gnn'] = float(W1g.norm(dim=0).mean()); r['diag_w1_bert'] = float(W1b.norm(dim=0).mean())
            r['diag_contrib_gnn'], r['diag_contrib_bert'] = cg / n2, cb / n2   # norm of each branch's input to hidden layer
            if model.aux is not None:                       # how predictive is the graph vector by itself (test ROC-AUC)?
                from sklearn.metrics import roc_auc_score as _auc
                ya_, pa_ = [], []
                with torch.no_grad():
                    for d in lte:
                        model(d.to(DEV)); pa_.append(torch.softmax(model.aux_logits, 1)[:, 1].float().cpu().numpy()); ya_.append(d.y.cpu().numpy())
                r['aux_gnn_roc_auc'] = float(_auc(np.concatenate(ya_), np.concatenate(pa_)))
        if best_gate is not None:                            # which modality does the gate favour?
            r['gate_gnn'] = float(best_gate[:model.gnn_h].mean())
            r['gate_bert'] = float(best_gate[model.gnn_h:].mean())
        return r
    return run

RUNNERS = {v: make_runner(v) for v in
           ['gnn_only', 'chemberta_only', 'concat_fusion', 'gated_fusion',
            'gatgcn_only', 'gatgcn_concat', 'gatgcn_gated',
            'gatgcn_oh_only', 'gatgcn_oh_concat', 'gatgcn_oh_gated', 'gatgcn_oh_gated_ablate',
            'gatgcn_oh_gated_diag', 'gatgcn_oh_gated_norm',
            'gatgcn_oh_gated_aux', 'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd']}
# v5 Stage D rows (bench.STAGE_D).  *_f100 is a smoke row only (train_frac=1.0 must reproduce the default within 0.02); it is not in the task grid.
for _m in ('chemberta_only', 'gatgcn_oh_gated'):
    for _f in (25, 50, 75, 100):
        RUNNERS[f'{_m}_f{_f}'] = make_runner(_m, train_frac=_f / 100)
for _v in FEAT_KIND:
    RUNNERS[_v] = make_runner(_v)
for _t, _ck in bench.D2_CKPTS.items():
    RUNNERS[f'chemberta_only_ck_{_t}'] = make_runner('chemberta_only', expect_ckpt=_ck)
# v5 Stage E rows (bench.STAGE_E): the gated variants with a D2 checkpoint; the head, gate and LayerNorm widths follow the checkpoint's hidden size (Model.__init__).
for _v in bench.STAGE_E_VARIANTS:
    for _t in bench.STAGE_E_TAGS:
        RUNNERS[f'{_v}_ck_{_t}'] = make_runner(_v, expect_ckpt=bench.D2_CKPTS[_t])
bench.REGISTRY.update(RUNNERS)      # when bench is imported as a module
