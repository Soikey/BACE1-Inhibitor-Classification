#!/usr/bin/env python
"""Reproducible benchmark harness for BACE1 bioactivity classification.

Design rules (non-negotiable, these are the point of the file):
  * three-way 70/10/20 split; model selection + LR scheduling on VALIDATION only
  * test set touched exactly once, at final evaluation
  * every metric derived from PROBABILITIES, never argmax
  * majority-class baseline emitted for every single split
  * one tidy row per (model, scheme, split, seed) appended to results.csv
"""
import argparse, os, json, hashlib, warnings, sys, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             balanced_accuracy_score, matthews_corrcoef,
                             accuracy_score, f1_score, confusion_matrix)
RDLogger.DisableLog('rdApp.*')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
RESULTS = os.environ.get('BACE_RESULTS', os.path.join(_ROOT, 'results', 'results.jsonl'))
CSV = os.environ.get('BACE_DATA', os.path.join(_ROOT, 'data', 'bace1_bioactivity_data_curated.csv'))
# Tags which benchmark a run belongs to. Both CSVs share (molecule_chembl_id, class) but
# are different compound universes -- (scheme, split, model, seed) alone is not a unique
# key once both are run, so every row and every already-done check carries this tag too.
DATASET = os.environ.get('BACE_DATASET_TAG', 'legacy')

# ---------------------------------------------------------------- data
def load(scheme):
    df = pd.read_csv(CSV)
    if 'std_smiles' in df.columns and 'canonical_smiles' not in df.columns:
        df = df.rename(columns={'std_smiles': 'canonical_smiles'})   # rebuilt curated.csv
    if scheme == 'drop_intermediate':
        df = df[df['class'] != 'intermediate'].copy()
    elif scheme == 'intermediate_as_inactive':
        pass
    else:
        raise ValueError(scheme)
    df['y'] = (df['class'] == 'active').astype(int)
    keep = [Chem.MolFromSmiles(s) is not None for s in df['canonical_smiles']]
    df = df[keep].reset_index(drop=True)
    return df

_FPCACHE = {}
def featurize(smiles):
    """ECFP4-2048 + full RDKit descriptor block, clipped to float32 range."""
    key = hashlib.md5('|'.join(smiles).encode()).hexdigest()
    if key in _FPCACHE: return _FPCACHE[key]
    names = [d[0] for d in Descriptors._descList]
    X = np.zeros((len(smiles), 2048 + len(names)), dtype=np.float64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        arr = np.zeros(2048, dtype=np.int8); DataStructs.ConvertToNumpyArray(fp, arr)
        d = Descriptors.CalcMolDescriptors(m)
        X[i, :2048] = arr
        X[i, 2048:] = [d.get(k, 0.0) for k in names]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -3e38, 3e38).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    _FPCACHE[key] = X
    return X

# ---------------------------------------------------------------- splits
def scaffold_groups(smiles):
    from collections import defaultdict
    g = defaultdict(list)
    for i, s in enumerate(smiles):
        try:
            k = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        except Exception:
            k = ''
        g[k].append(i)
    return list(g.values())

def split(smiles, y, kind, seed, fracs=(0.7, 0.1, 0.2)):
    n = len(y); ntr, nva = int(fracs[0]*n), int(fracs[1]*n)
    if kind == 'random':
        from sklearn.model_selection import train_test_split as tts
        idx = np.arange(n)
        tr, rest = tts(idx, train_size=ntr, stratify=y, random_state=seed)
        va, te = tts(rest, train_size=nva, stratify=y[rest], random_state=seed)
        return tr, va, te
    groups = scaffold_groups(smiles)
    if kind == 'scaffold_det':          # classic MoleculeNet: largest groups to train
        groups.sort(key=lambda g: (-len(g), g[0]))
    elif kind == 'scaffold':            # seeded group shuffle -> honest split variance
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(groups))
        groups = [groups[i] for i in order]
    else:
        raise ValueError(kind)
    tr, va, te = [], [], []
    for g in groups:
        if len(tr) + len(g) <= ntr: tr += g
        elif len(va) + len(g) <= nva: va += g
        else: te += g
    return np.array(tr), np.array(va), np.array(te)

# ---------------------------------------------------------------- metrics
def metrics(y, p):
    """y: true labels. p: P(active). Everything from probabilities."""
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        roc_auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else float('nan'),
        pr_auc=average_precision_score(y, p) if len(np.unique(y)) > 1 else float('nan'),
        bal_acc=balanced_accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred),
        accuracy=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        n=int(len(y)), pos_rate=float(y.mean()))

# ---------------------------------------------------------------- registry
REGISTRY = {}
def register(name):
    def deco(fn): REGISTRY[name] = fn; return fn
    return deco

def save_predictions(path, df, te, y, p):
    """Per-compound TEST predictions, for activity-cliff error analysis (cliffs.py).
    One row per test compound: identifiers + the label + P(active), never argmax."""
    out = pd.DataFrame({
        'molecule_chembl_id': df['molecule_chembl_id'].values[te],
        'canonical_smiles': df['canonical_smiles'].values[te],
        'y_true': y, 'y_prob': p})
    out.to_csv(path, index=False)

@register('majority')
def m_majority(df, tr, va, te, seed, preds_path=None):
    y = df['y'].values
    maj = int(round(y[tr].mean()))          # fit on TRAIN only
    p = np.full(len(te), float(maj))
    if preds_path: save_predictions(preds_path, df, te, y[te], p)
    return metrics(y[te], p)

def _sk(make, use_val=True):
    """use_val=False fits on the TRAIN split only (the deep models' 70%), for the symmetric-data control."""
    def run(df, tr, va, te, seed, preds_path=None):
        X = featurize(df['canonical_smiles'].tolist()); y = df['y'].values
        mdl = make(seed)
        fit = np.concatenate([tr, va]) if use_val else np.asarray(tr)
        mdl.fit(X[fit], y[fit])
        p = mdl.predict_proba(X[te])[:, 1]
        if preds_path: save_predictions(preds_path, df, te, y[te], p)
        return metrics(y[te], p)
    return run

@register('lgbm')
def _(): pass
REGISTRY['lgbm'] = _sk(lambda s: __import__('lightgbm').LGBMClassifier(
    n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=s, n_jobs=-1))
REGISTRY['rf'] = _sk(lambda s: __import__('sklearn.ensemble', fromlist=['x']).RandomForestClassifier(
    n_estimators=500, n_jobs=-1, random_state=s))
REGISTRY['svm'] = _sk(lambda s: __import__('sklearn.pipeline', fromlist=['x']).make_pipeline(
    __import__('sklearn.preprocessing', fromlist=['x']).StandardScaler(),
    __import__('sklearn.svm', fromlist=['x']).SVC(probability=True, random_state=s)))

REGISTRY['lgbm_tr'] = _sk(lambda s: __import__('lightgbm').LGBMClassifier(
    n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=s, n_jobs=-1), use_val=False)
REGISTRY['rf_tr'] = _sk(lambda s: __import__('sklearn.ensemble', fromlist=['x']).RandomForestClassifier(
    n_estimators=500, n_jobs=-1, random_state=s), use_val=False)
REGISTRY['svm_tr'] = _sk(lambda s: __import__('sklearn.pipeline', fromlist=['x']).make_pipeline(
    __import__('sklearn.preprocessing', fromlist=['x']).StandardScaler(),
    __import__('sklearn.svm', fromlist=['x']).SVC(probability=True, random_state=s)), use_val=False)

# Review round 3 quick checks. Which feature family carries LightGBM's signal, and how does it scale with data?
# Same LightGBM settings and the same 80% fit set as `lgbm`; only the columns or the number of training rows change.
_SIZE = ['MolWt', 'HeavyAtomCount', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors',
         'NumRotatableBonds', 'RingCount', 'NumAromaticRings', 'FractionCSP3']       # ten bulk properties

def _cols(kind):
    names = [d[0] for d in Descriptors._descList]
    if kind == 'ecfp': return np.arange(2048)
    if kind == 'desc': return np.arange(2048, 2048 + len(names))
    return np.array([2048 + names.index(n) for n in _SIZE])                           # 'size'

def _sk_sub(make, kind=None, frac=1.0):
    def run(df, tr, va, te, seed, preds_path=None):
        X = featurize(df['canonical_smiles'].tolist()); y = df['y'].values
        if kind is not None: X = X[:, _cols(kind)]
        fit = np.concatenate([tr, va])
        if frac < 1.0: fit = np.random.RandomState(seed).choice(fit, size=int(frac * len(fit)), replace=False)
        mdl = make(seed); mdl.fit(X[fit], y[fit])
        p = mdl.predict_proba(X[te])[:, 1]
        if preds_path: save_predictions(preds_path, df, te, y[te], p)
        return metrics(y[te], p)
    return run

_LGB = lambda s: __import__('lightgbm').LGBMClassifier(
    n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=s, n_jobs=-1)
for _k in ('ecfp', 'desc', 'size'): REGISTRY['lgbm_' + _k] = _sk_sub(_LGB, kind=_k)
for _f in (25, 50, 75): REGISTRY[f'lgbm_f{_f}'] = _sk_sub(_LGB, frac=_f / 100)

# ---------------------------------------------------------------- v5 Stage D helpers (rules in bace1_earlier_draft/PAPER1_V5_STAGE_D_RULES.md)
def subsample_train(tr, frac, seed):
    """D1: a random, seed-dependent subset of the TRAINING indices.  A function of (tr, frac, seed) only, so every
    model of a seed gets the same subsample; subsamples of one seed are nested (prefixes of one permutation)."""
    tr = np.asarray(tr)
    if frac >= 1.0: return tr
    assert 0.0 < frac < 1.0, frac
    perm = np.random.RandomState(seed).permutation(len(tr))
    return np.sort(tr[perm[:int(frac * len(tr))]])

def feature_block(X, tr, kind):
    """D4: the ECFP4 ('ecfp') or RDKit-descriptor ('desc') columns of featurize(), standardised with statistics from the
    TRAINING indices only (float64); zero-variance training columns dropped; NaN/inf -> 0 after standardising; clipped to +-5."""
    B = X[:, _cols(kind)].astype(np.float64)
    ref = B[np.asarray(tr)]
    keep = np.ptp(ref, axis=0) > 0
    Z = (B[:, keep] - ref[:, keep].mean(0)) / ref[:, keep].std(0)
    return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0).astype(np.float32)

# D2 candidates (UNVERIFIED hub names; scripts/prefetch_models.py --verify).  Row name = chemberta_only_ck_<tag>.
D2_CKPTS = {'mlm77': 'DeepChem/ChemBERTa-77M-MLM', 'mtr77': 'DeepChem/ChemBERTa-77M-MTR',
            'pubchem10m': 'seyonec/PubChem10M_SMILES_BPE_450k', 'molformer': 'ibm/MoLFormer-XL-both-10pct'}

# ---------------------------------------------------------------- driver
def load_results():
    if not os.path.exists(RESULTS): return pd.DataFrame()
    return pd.read_json(RESULTS, lines=True)

def already_done(scheme, split_kind, model, seed):
    d = load_results()
    if len(d) == 0: return False
    if 'dataset' not in d.columns: d['dataset'] = 'legacy'
    d['dataset'] = d['dataset'].fillna('legacy')
    return len(d[(d.dataset == DATASET) & (d.scheme == scheme) & (d.split == split_kind) &
                 (d.model == model) & (d.seed == seed)]) > 0

SCHEMES  = ['drop_intermediate', 'intermediate_as_inactive']
SPLITS   = ['scaffold', 'random']
DEEPV    = ['gnn_only', 'chemberta_only', 'concat_fusion', 'gated_fusion']
CHEMPROPV = ['chemprop']
GATGCNV  = ['gatgcn_only', 'gatgcn_concat', 'gatgcn_gated']   # draft's GAT-GCN encoder (deep.py)
GATGCN_CTRL = ['gatgcn_oh_only']      # one-hot GNN alone (control; 28-31, done)
GATGCN_OH = ['gatgcn_oh_concat', 'gatgcn_oh_gated']   # one-hot fusion variants (32-39)
GATGCN_ABL = ['gatgcn_oh_gated_ablate']   # gated retrained + branch-ablation metrics (40-43)
GATGCN_DIAG = ['gatgcn_oh_gated_diag', 'gatgcn_oh_gated_norm']   # review round 2: diag 44-47, norm 48-51
GATGCN_FIX = ['gatgcn_oh_gated_aux', 'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd']   # review round 3: tasks 52-55 / 56-59 / 60-63
CPUCHK = ['lgbm_ecfp', 'lgbm_desc', 'lgbm_size', 'lgbm_f25', 'lgbm_f50', 'lgbm_f75']   # review round 3 quick checks (CPU)
BASETR = ['lgbm_tr', 'rf_tr', 'svm_tr']   # descriptor baselines fitted on the train split only
STAGE_D4 = ['chemberta_desc', 'chemberta_ecfp']                                                  # tasks 64-71
STAGE_D1 = [f'{m}_f{f}' for m in ('chemberta_only', 'gatgcn_oh_gated') for f in (25, 50, 75)]    # tasks 72-95
STAGE_D2 = [f'chemberta_only_ck_{t}' for t in D2_CKPTS]                                          # tasks 96-111
STAGE_D = STAGE_D4 + STAGE_D1 + STAGE_D2
STAGE_D_SMOKE = [f'{m}_f100' for m in ('chemberta_only', 'gatgcn_oh_gated')]    # train_frac=1.0 smoke rows; not in the task grid, but deep must be imported for them

# v5 Stage E (rules: bace1_earlier_draft/PAPER1_V5_STAGE_E_RULES.md): the gated variants with a D2 checkpoint, row name <variant>_ck_<tag>.
# Tags are the two checkpoints that "helped" under rule D2; the D2 mechanism (BACE_CHEMBERTA set from the row name before deep is imported) is reused.
STAGE_E_VARIANTS = ['gatgcn_oh_gated_ablate', 'gatgcn_oh_gated_auxmd']
STAGE_E_TAGS = ['mtr77', 'pubchem10m']
STAGE_E = [f'{v}_ck_{t}' for v in STAGE_E_VARIANTS for t in STAGE_E_TAGS]    # tasks 112-115 ablate/mtr77, 116-119 ablate/pubchem10m, 120-123 auxmd/mtr77, 124-127 auxmd/pubchem10m

def ck_split(name):
    """(variant, tag) of a checkpoint row name '<variant>_ck_<tag>' (variant chemberta_only = D2, or a Stage E variant), else None."""
    for v in ['chemberta_only'] + STAGE_E_VARIANTS:
        if name.startswith(v + '_ck_'): return v, name[len(v) + len('_ck_'):]
    return None

def deep_tasks():
    """One SLURM array task per (scheme, split, variant); each runs all seeds.
    Tasks 0-15 are the original GINE grid and must never be renumbered (finished shards
    are named by task index); the GAT-GCN grid is appended as tasks 16-27, the one-hot
    GNN-only control as 28-31 and the one-hot concat/gated variants as 32-39; tasks 40-63 are the review-round
    variants and 64-111 are v5 Stage D (D4 64-71, D1 72-95, D2 96-111)."""
    return ([(sc, sp, v) for sc in SCHEMES for sp in SPLITS for v in DEEPV]
            + [(sc, sp, v) for sc in SCHEMES for sp in SPLITS for v in GATGCNV]
            + [(sc, sp, v) for sc in SCHEMES for sp in SPLITS for v in GATGCN_CTRL]
            + [(sc, sp, v) for sc in SCHEMES for sp in SPLITS for v in GATGCN_OH]
            + [(sc, sp, v) for sc in SCHEMES for sp in SPLITS for v in GATGCN_ABL]
            + [(sc, sp, v) for v in GATGCN_DIAG for sc in SCHEMES for sp in SPLITS]
            + [(sc, sp, v) for v in GATGCN_FIX for sc in SCHEMES for sp in SPLITS]
            + [(sc, sp, v) for v in STAGE_D for sc in SCHEMES for sp in SPLITS])      # v5 Stage D: 64-71 D4, 72-95 D1, 96-111 D2

_deep_tasks_to_stage_d = deep_tasks
def deep_tasks():
    """Tasks 0-111 as defined above (never renumbered); v5 Stage E is appended as 112-127, one task per (scheme, split, Stage E row), each running all seeds."""
    return _deep_tasks_to_stage_d() + [(sc, sp, v) for v in STAGE_E for sc in SCHEMES for sp in SPLITS]

def baseline_tr_tasks():
    return [(sc, sp, ','.join(BASETR)) for sc in SCHEMES for sp in SPLITS]

def baseline_cpu_tasks():
    return [(sc, sp, ','.join(CPUCHK)) for sc in SCHEMES for sp in SPLITS]

def baseline_tasks():
    return [(sc, sp, 'majority,lgbm,rf,svm') for sc in SCHEMES for sp in SPLITS]

def chemprop_tasks():
    """Own task-kind so it doesn't renumber the existing 16-task deep array; chemprop
    trains via a CLI subprocess, so it never shares a process with torch/PyG anyway."""
    return [(sc, sp, v) for sc in SCHEMES for sp in SPLITS for v in CHEMPROPV]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, default=None,
                    help='SLURM array index into --task-kind grid')
    ap.add_argument('--task-kind', default='deep', choices=['deep', 'baseline', 'baseline_tr', 'baseline_cpu', 'chemprop'])
    ap.add_argument('--scheme', default='drop_intermediate',
                    choices=['drop_intermediate', 'intermediate_as_inactive'])
    ap.add_argument('--split', default='scaffold', choices=['scaffold', 'scaffold_det', 'random'])
    ap.add_argument('--models', default=None,
                    help='explicit list; overrides the --task grid when both are given')
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--save-preds', action='store_true',
                    help='write results/preds_<dataset>_<scheme>_<split>_<model>_<seed>.csv '
                         'per-compound test predictions (needed by src/cliffs.py)')
    a = ap.parse_args()

    if a.task is not None:
        grid = {'deep': deep_tasks, 'baseline': baseline_tasks,
                 'baseline_tr': baseline_tr_tasks, 'baseline_cpu': baseline_cpu_tasks, 'chemprop': chemprop_tasks}[a.task_kind]()
        if a.task >= len(grid):
            print(f"[task] index {a.task} beyond grid size {len(grid)} -- nothing to do"); return
        _sc, _sp, _mo = grid[a.task]
        a.scheme, a.split = _sc, _sp
        a.models = a.models or _mo        # an explicit --models wins over the grid
        print(f"[task] {a.task}/{len(grid)-1} -> scheme={a.scheme} split={a.split} "
              f"models={a.models} dataset={DATASET}", flush=True)

    if a.models is None:
        a.models = 'majority,lgbm,rf'
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    df = load(a.scheme)
    smiles, y = df['canonical_smiles'].tolist(), df['y'].values
    print(f"[data] scheme={a.scheme} n={len(df)} active={y.mean():.3f} dataset={DATASET}", flush=True)

    for seed in [int(s) for s in a.seeds.split(',')]:
        tr, va, te = split(smiles, y, a.split, seed)
        ov = set(tr) & set(te)
        assert not ov, f"train/test overlap: {len(ov)}"
        if a.split.startswith('scaffold'):
            sc = {i: MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles[i], includeChirality=False)
                  for i in list(tr) + list(te)}
            leak = set(sc[i] for i in tr) & set(sc[i] for i in te)
            assert not leak, f"scaffold leakage: {len(leak)} shared scaffolds"
        print(f"[split] {a.split} seed={seed} tr={len(tr)} va={len(va)} te={len(te)} "
              f"test_pos={y[te].mean():.3f}", flush=True)
        for name in a.models.split(','):
            if not a.force and already_done(a.scheme, a.split, name, seed):
                print(f"  skip {name} seed={seed} (done)"); continue
            t0 = time.time()
            preds_path = None
            if a.save_preds:
                preds_path = os.path.join(os.path.dirname(RESULTS),
                    f'preds_{DATASET}_{a.scheme}_{a.split}_{name}_{seed}.csv')
            r = REGISTRY[name](df, tr, va, te, seed, preds_path=preds_path)
            r.update(model=name, scheme=a.scheme, split=a.split, seed=seed, dataset=DATASET,
                     secs=round(time.time()-t0, 1))
            with open(RESULTS, 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"  {name:16s} seed={seed} AUC={r['roc_auc']:.4f} bacc={r['bal_acc']:.4f} "
                  f"MCC={r['mcc']:.3f} acc={r['accuracy']:.4f} ({r['secs']}s)", flush=True)

DEEP = {'gnn_only', 'chemberta_only', 'concat_fusion', 'gated_fusion'} | set(GATGCNV) | set(GATGCN_CTRL) | set(GATGCN_OH) | set(GATGCN_ABL) | set(GATGCN_DIAG) | set(GATGCN_FIX) | set(STAGE_D) | set(STAGE_D_SMOKE)
DEEP |= set(STAGE_E)
CHEMPROP = {'chemprop'}

if __name__ == '__main__':
    # Import the torch/PyG/ChemBERTa stack ONLY when a deep model is requested, and
    # chemprop_runner ONLY when chemprop is requested (it shells out to the chemprop CLI
    # in its own subprocess, so it never actually needs torch in THIS process -- kept as
    # its own gate anyway so a `--models chemprop` override still resolves the registry).
    # NOTE: for grid-driven runs, --models is never on argv -- it's resolved from the
    # --task index inside main(). So --task-kind must also gate this, unless an explicit
    # --models overrides it (matching main()'s own override rule).
    if '--models' in sys.argv:
        _want = set(sys.argv[sys.argv.index('--models')+1].split(','))
    elif '--task-kind' in sys.argv and sys.argv[sys.argv.index('--task-kind')+1] == 'deep':
        _want = set(DEEPV) | set(GATGCNV) | set(GATGCN_CTRL) | set(GATGCN_OH) | set(GATGCN_ABL) | set(GATGCN_DIAG) | set(GATGCN_FIX) | set(STAGE_D)
    elif '--task-kind' in sys.argv and sys.argv[sys.argv.index('--task-kind')+1] == 'chemprop':
        _want = set(CHEMPROPV)
    else:
        _want = {'majority', 'lgbm', 'rf'}
    # D2: the checkpoint is process-wide (tokenizer and encoder are read at import), so a D2 task sets it BEFORE deep is imported.
    # An explicit BACE_CHEMBERTA from the shell wins; deep.py then refuses to run if it does not match the row name.
    _a = sys.argv
    _run = (_a[_a.index('--models')+1].split(',') if '--models' in _a else
            [deep_tasks()[int(_a[_a.index('--task')+1])][2]] if ('--task' in _a and '--task-kind' in _a and _a[_a.index('--task-kind')+1] == 'deep'
                                                                and int(_a[_a.index('--task')+1]) < len(deep_tasks())) else [])
    _tags = {m[len('chemberta_only_ck_'):] for m in _run if m.startswith('chemberta_only_ck_')}
    assert len(_tags) <= 1 and _tags <= set(D2_CKPTS), f'one D2 checkpoint per process: {_tags}'
    if _tags:
        _t = next(iter(_tags))
        os.environ.setdefault('BACE_CHEMBERTA', D2_CKPTS[_t])
        if _t == 'molformer': os.environ.setdefault('BACE_TRUST_REMOTE_CODE', '1')
    # Stage E: the full deep grid also contains the Stage E rows; their checkpoint is set the same way (one per process, D2 rows included).
    if set(STAGE_D) <= _want: _want |= set(STAGE_E)
    _etags = {ck_split(m)[1] for m in _run if ck_split(m) and ck_split(m)[0] in STAGE_E_VARIANTS}
    assert len(_tags | _etags) <= 1 and _etags <= set(STAGE_E_TAGS), f'one checkpoint per process, Stage E tags {STAGE_E_TAGS}: {_tags | _etags}'
    if _etags: os.environ.setdefault('BACE_CHEMBERTA', D2_CKPTS[next(iter(_etags))])
    if _want & DEEP:
        import deep
        REGISTRY.update(deep.RUNNERS)
    if _want & CHEMPROP:
        import chemprop_runner
        REGISTRY.update(chemprop_runner.RUNNERS)
    main()
