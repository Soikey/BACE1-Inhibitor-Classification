#!/usr/bin/env python
"""Analyses for the review round (revised_v2_review.md); each section skips itself if its data is absent.

Pre-declared decision rules (fixed before any of these runs were seen):
  C  Complementarity. Equal-weight average of P(active) from `--fused` and `--desc` on the SAME test
     compounds, per (scheme, split, seed). The claim "adds complementary signal" is made only if the
     ensemble beats the descriptor model on ROC-AUC with Holm-adjusted p < 0.05 across the four settings.
     Otherwise it is reported as not found.
  M  Modality ablation (rows of gatgcn_oh_gated_ablate in results.jsonl): drop in test ROC-AUC when one
     branch vector is zeroed (or replaced by its validation mean) at the selected checkpoint.
  T  Train-only baselines (lgbm_tr / rf_tr / svm_tr, fitted on the 70% train split): paired differences
     against the gated model, and against the 80% baselines to size the data effect.

  D  Graph-branch diagnosis (rows of gatgcn_oh_gated_diag; gatgcn_oh_gated_norm = same model with LayerNorm per
     branch and no terminal ReLU). Fixed reading, set before the runs are seen:
       dead      mean zero-fraction of the graph vector > 0.90 (or dead units > 0.90)       -> training collapse
       ignored   graph vector live (zero-fraction <= 0.90) but its input to the hidden layer
                 is < 10% of the ChemBERTa branch's (diag_contrib_gnn / diag_contrib_bert)  -> classifier ignores it
       used      neither of the above, yet zeroing it changes ROC-AUC by < 0.001            -> redundant information
     The *_norm variant 'rescues' the branch only if zeroing the graph vector lowers its ROC-AUC by >= 0.005 with
     paired p < 0.05 in at least one setting.

  F  Feature families (LightGBM, same 80% fit set as `lgbm`): ECFP4-only, RDKit-descriptor-only, ten bulk properties only.
     Fixed reading, set before the runs are seen, on test ROC-AUC means in the four settings:
       bulk properties are 'competitive with the fused model' if lgbm_size is within 0.02 of gatgcn_oh_gated in >= 3 of 4
       settings, and 'far below it' if lower by more than 0.05 in >= 3 of 4; otherwise 'intermediate'.
       ECFP bits 'carry the signal' if lgbm_ecfp is within 0.01 of lgbm in >= 3 of 4 settings (same test for lgbm_desc).
  L  Learning curve (lgbm_f25/f50/f75 vs lgbm = 100% of the fit set). Gain = AUC(100%) - AUC(50%):
       'not data-limited' if gain <= 0.01 in all four settings; 'data-limited' if gain >= 0.02 in >= 3 of 4; else 'intermediate'.
  R  Graph-branch remedies (gatgcn_oh_gated_aux / _mdrop / _auxmd; _norm architecture + auxiliary graph-only loss with weight 0.5 /
     ChemBERTa-vector dropout with p = 0.3 / both; settings fixed before the runs). Per variant, over the four settings:
       used     = zeroing the graph vector lowers ROC-AUC by >= 0.005 with paired p < 0.05 in >= 1 setting
       improves = variant ROC-AUC exceeds chemberta_only by >= 0.005 with paired p < 0.05 in >= 1 setting
     used & improves -> the branch can be made useful (the inactivity was an optimisation failure);
     used & not improves -> used but redundant; not used -> still ignored even when trained to be predictive on its own.

  Stage D (v5, rules D1 learning curve / D2 checkpoint swap / D4 descriptor access): declared in bace1_earlier_draft/PAPER1_V5_STAGE_D_RULES.md,
     printed by `--only D` (never part of the default run; unrelated to the graph-branch reading "D" above, which is printed under M).
     Seeds 0-4 on both sides; comparators (chemberta_only, gatgcn_oh_gated, lgbm, lgbm_f*) come from --base, Stage D rows from --results.

  Stage E (v5, rules E1 / E2: does the graph-branch conclusion survive a stronger sequence encoder?): declared in bace1_earlier_draft/PAPER1_V5_STAGE_E_RULES.md,
     printed by `--only E` (never part of the default run).  Rows <gatgcn_oh_gated_ablate|gatgcn_oh_gated_auxmd>_ck_<mtr77|pubchem10m> come from --results;
     comparators (chemberta_only_ck_<tag> = the D2 rows, lgbm) from --base (default results/frozen/results_v5_stageE.jsonl).
       E1 matters  = zeroing the graph vector lowers ROC-AUC by >= 0.005 with paired p < 0.05 in >= 2 of 4 settings (rule T4)
       E2 improves = ROC-AUC(v, c) minus ROC-AUC(chemberta_only_ck_c) >= 0.005 with paired p < 0.05 in >= 1 of 4 settings

Usage:  python src/review_round.py [--dataset legacy] [--fused gatgcn_oh_gated] [--desc lgbm]
v5: `--k 10 --only FL [--results FILE]` re-evaluates rules F and L on ten seeds with the thresholds above UNCHANGED (rule R and the other sections stay at
five seeds and are skipped by --only).  Defaults (k = 5, all sections) reproduce the earlier output.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, matthews_corrcoef, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
SCHEMES = ['intermediate_as_inactive', 'drop_intermediate']
SPLITS = ['random', 'scaffold']


def holm(ps):
    n = len(ps); order = sorted(range(n), key=lambda i: ps[i]); adj = [0.0] * n; run = 0.0
    for r, i in enumerate(order):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a - b).mean()), float(stats.ttest_rel(a, b).pvalue)


def load_preds(ds, sc, sp, model, seed):
    f = RES / f'preds_{ds}_{sc}_{sp}_{model}_{seed}.csv'
    return pd.read_csv(f) if f.exists() else None


def metrics(y, p):
    return {'roc_auc': roc_auc_score(y, p), 'bal_acc': balanced_accuracy_score(y, p > .5),
            'mcc': matthews_corrcoef(y, p > .5), 'accuracy': accuracy_score(y, p > .5)}


def complementarity(ds, fused, desc, k=5):
    print(f'\n== C. Complementarity: mean({fused}, {desc}) vs {desc}  [{ds}]' + (f' (re-evaluation at {k} seeds)' if k != 5 else '') + ' ==')
    rows = []
    for sc in SCHEMES:
        for sp in SPLITS:
            E, D, F = [], [], []
            for s in range(k):
                a, b = load_preds(ds, sc, sp, desc, s), load_preds(ds, sc, sp, fused, s)
                if a is None or b is None:
                    break
                m = a.merge(b, on='molecule_chembl_id', suffixes=('_d', '_f'))
                assert len(m) == len(a) == len(b) and (m.y_true_d == m.y_true_f).all(), 'test sets differ'
                y = m.y_true_d.values; pd_, pf = m.y_prob_d.values, m.y_prob_f.values
                D.append(metrics(y, pd_)); F.append(metrics(y, pf)); E.append(metrics(y, (pd_ + pf) / 2))
            if len(E) < k:
                print(f'  {sc:26s} {sp:9s} predictions missing ({len(E)}/{k} seeds)'); continue
            g = lambda L, k: [x[k] for x in L]
            d_auc, p_auc = paired(g(E, 'roc_auc'), g(D, 'roc_auc'))
            d_bal, p_bal = paired(g(E, 'bal_acc'), g(D, 'bal_acc'))
            d_mcc, p_mcc = paired(g(E, 'mcc'), g(D, 'mcc'))
            rows.append((sc, sp, np.mean(g(D, 'roc_auc')), np.mean(g(F, 'roc_auc')), np.mean(g(E, 'roc_auc')),
                         d_auc, p_auc, d_bal, p_bal, d_mcc, p_mcc))
    if not rows:
        return
    adj = holm([r[6] for r in rows])
    print(f'  {"scheme":26s} {"split":9s} AUC desc  fused  ens  | dAUC    p     holm  | dBal    p     | dMCC    p')
    for r, q in zip(rows, adj):
        print(f'  {r[0]:26s} {r[1]:9s}     {r[2]:.3f} {r[3]:.3f} {r[4]:.3f} | {r[5]:+.4f} {r[6]:.3f} {q:.3f} | '
              f'{r[7]:+.4f} {r[8]:.3f} | {r[9]:+.4f} {r[10]:.3f}')
    ok = [r[5] > 0 and q < .05 for r, q in zip(rows, adj)]
    print(f'  RULE: complementarity claimed only if dAUC>0 and Holm p<0.05 -> met in {sum(ok)}/{len(ok)} settings')


def load_results(path=None):
    f = Path(path) if path else RES / 'results.jsonl'
    return pd.read_json(f, lines=True) if f.exists() else pd.DataFrame()


def modality(df, ds):
    for model in ('gatgcn_oh_gated_ablate', 'gatgcn_oh_gated_diag', 'gatgcn_oh_gated_norm'):
        print(f'\n== M. Modality ablation, {model} [{ds}] (test ROC-AUC) ==')
        d = df[(df.model == model) & (df.dataset.fillna('legacy') == ds)]
        if d.empty:
            print('  no rows yet'); continue
        for (sc, sp), g in d.groupby(['scheme', 'split']):
            out = [f'  {sc:26s} {sp:9s} n={len(g)} full {g.roc_auc.mean():.3f}']
            for mode in ('zero', 'mean'):
                for br in ('gnn', 'bert'):
                    dm, p = paired(g[f'abl_{mode}_{br}_roc_auc'], g.roc_auc)
                    out.append(f'{mode}-{br}: {dm:+.4f} (p={p:.3f})')
            print(' | '.join(out))
        if 'diag_gnn_zero_frac' in d.columns and d.diag_gnn_zero_frac.notna().any():
            cols = ['diag_gnn_zero_frac', 'diag_gnn_dead_units', 'diag_gnn_norm', 'diag_bert_norm',
                    'diag_w1_gnn', 'diag_w1_bert', 'diag_contrib_gnn', 'diag_contrib_bert']
            print('  branch diagnostics (mean over seeds), per setting:')
            print(d.groupby(['scheme', 'split'])[cols].mean().round(3).to_string())
            zf, ratio = d.diag_gnn_zero_frac.mean(), (d.diag_contrib_gnn / d.diag_contrib_bert).mean()
            verdict = ('dead' if zf > .9 or d.diag_gnn_dead_units.mean() > .9 else
                       'ignored' if ratio < .1 else 'used/redundant')
            print(f'  reading: zero-fraction {zf:.3f}, graph/BERT input-to-hidden ratio {ratio:.3f} -> {verdict}')
    print('  *-gnn = graph branch removed; *-bert = ChemBERTa branch removed. A large drop means the model relies on it.')


def train_only(df, ds, fused):
    print(f'\n== T. Train-only baselines vs {fused} [{ds}] (paired over seeds; first minus second) ==')
    d = df[df.dataset.fillna('legacy') == ds]
    if not d.model.isin(['lgbm_tr', 'rf_tr', 'svm_tr']).any():
        print('  no rows yet'); return
    for sc in SCHEMES:
        for sp in SPLITS:
            cell = d[(d.scheme == sc) & (d.split == sp)]
            for base in ('lgbm', 'rf', 'svm'):
                a, b, c = (cell[cell.model == m].sort_values('seed') for m in (fused, base + '_tr', base))
                if len(b) < 5:
                    continue
                out = f'  {sc:26s} {sp:9s} {base:4s}'
                for k in ('roc_auc', 'bal_acc', 'accuracy'):
                    dm, p = paired(a[k], b[k]); dd, _ = paired(c[k], b[k])
                    out += f' | {k}: fused-tr {dm:+.3f} (p={p:.3f}), 80%-70% {dd:+.3f}'
                print(out)


def _cell(d, model, sc, sp, k=5):
    g = d[(d.model == model) & (d.scheme == sc) & (d.split == sp)].sort_values('seed')
    return g if len(g) == k else None


def feature_families(df, ds, k=5):
    print(f'\n== F. Feature families, LightGBM test ROC-AUC [{ds}]' + (f' (re-evaluation at {k} seeds)' if k != 5 else '') + ' ==')
    d = df[df.dataset.fillna('legacy') == ds]
    rows = {m: 0 for m in ('size_comp', 'size_far', 'ecfp', 'desc')}; n = 0
    for sc in SCHEMES:
        for sp in SPLITS:
            c = {m: _cell(d, m, sc, sp, k) for m in ('lgbm', 'lgbm_ecfp', 'lgbm_desc', 'lgbm_size', 'gatgcn_oh_gated')}
            if any(v is None for v in c.values()):
                print(f'  {sc:26s} {sp:9s} rows missing'); continue
            n += 1; a = {m: c[m].roc_auc.mean() for m in c}
            out = f'  {sc:26s} {sp:9s} ' + ' '.join(f'{m.replace("lgbm_", "")}:{a[m]:.3f}' for m in c)
            for m in ('lgbm_ecfp', 'lgbm_desc', 'lgbm_size'):
                dm, p = paired(c[m].roc_auc, c['lgbm'].roc_auc); out += f' | {m[5:]}-lgbm {dm:+.3f} (p={p:.3f})'
            print(out)
            rows['size_comp'] += a['lgbm_size'] >= a['gatgcn_oh_gated'] - 0.02
            rows['size_far'] += a['lgbm_size'] < a['gatgcn_oh_gated'] - 0.05
            rows['ecfp'] += a['lgbm_ecfp'] >= a['lgbm'] - 0.01
            rows['desc'] += a['lgbm_desc'] >= a['lgbm'] - 0.01
    if n < 4:
        return
    sz = 'competitive with the fused model' if rows['size_comp'] >= 3 else 'far below it' if rows['size_far'] >= 3 else 'intermediate'
    print(f'  RULE: ten bulk properties {sz} (competitive {rows["size_comp"]}/4, far below {rows["size_far"]}/4); '
          f'ECFP-only carries the signal in {rows["ecfp"]}/4 settings, descriptors-only in {rows["desc"]}/4')


def learning_curve(df, ds, k=5):
    print(f'\n== L. LightGBM learning curve, test ROC-AUC [{ds}] (fraction of the 80% fit set)' + (f' (re-evaluation at {k} seeds)' if k != 5 else '') + ' ==')
    d = df[df.dataset.fillna('legacy') == ds]; gains = []
    for sc in SCHEMES:
        for sp in SPLITS:
            c = {f: _cell(d, m, sc, sp, k) for f, m in ((25, 'lgbm_f25'), (50, 'lgbm_f50'), (75, 'lgbm_f75'), (100, 'lgbm'))}
            if any(v is None for v in c.values()):
                print(f'  {sc:26s} {sp:9s} rows missing'); continue
            g, p = paired(c[100].roc_auc, c[50].roc_auc); gains.append(g)
            print(f'  {sc:26s} {sp:9s} ' + ' '.join(f'{f}%:{v.roc_auc.mean():.3f}' for f, v in c.items())
                  + f' | gain 50->100%: {g:+.4f} (p={p:.3f})')
    if len(gains) == 4:
        v = ('not data-limited' if all(g <= .01 for g in gains) else 'data-limited' if sum(g >= .02 for g in gains) >= 3 else 'intermediate')
        print(f'  RULE: LightGBM is {v} at this size (gains {", ".join(f"{g:+.3f}" for g in gains)})')


def remedies(df, ds):
    print(f'\n== R. Graph-branch remedies [{ds}] ==')
    d = df[df.dataset.fillna('legacy') == ds]
    for m in ('gatgcn_oh_gated_aux', 'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd'):
        if d[d.model == m].empty:
            print(f'  {m}: no rows yet'); continue
        used = improves = False; ok = 0
        for sc in SCHEMES:
            for sp in SPLITS:
                g, c = _cell(d, m, sc, sp), _cell(d, 'chemberta_only', sc, sp)
                if g is None or c is None:
                    print(f'  {m} {sc} {sp}: rows missing'); continue
                ok += 1
                dz, pz = paired(g.abl_zero_gnn_roc_auc, g.roc_auc); di, pi = paired(g.roc_auc, c.roc_auc)
                used |= dz <= -.005 and pz < .05; improves |= di >= .005 and pi < .05
                aux = f' graph-head AUC {g.aux_gnn_roc_auc.mean():.3f}' if 'aux_gnn_roc_auc' in g and g.aux_gnn_roc_auc.notna().any() else ''
                print(f'  {m:23s} {sc:24s} {sp:9s} AUC {g.roc_auc.mean():.3f} | zero-graph {dz:+.4f} (p={pz:.3f}) | '
                      f'vs ChemBERTa-only {di:+.4f} (p={pi:.3f}) | graph share {(g.diag_contrib_gnn / g.diag_contrib_bert).mean():.3f}{aux}')
        if ok == 4:
            v = ('branch made useful (optimisation failure)' if used and improves else
                 'used but redundant (no gain over ChemBERTa alone)' if used else 'still ignored')
            print(f'  RULE {m}: used={used}, improves on ChemBERTa-only={improves} -> {v}')


BASE_RESULTS = RES / 'frozen' / 'results_v5_stageE.jsonl'   # the file that holds every v5 row (the ten-seed rows, Stage D and Stage E): comparators are selected by model name
D2_TAGS = {'mlm77': 'DeepChem/ChemBERTa-77M-MLM', 'mtr77': 'DeepChem/ChemBERTa-77M-MTR',
           'pubchem10m': 'seyonec/PubChem10M_SMILES_BPE_450k', 'molformer': 'ibm/MoLFormer-XL-both-10pct'}   # = src/bench.py D2_CKPTS
D4_READING = ('"closes" or "partly" is consistent with the deep models lacking access to information that descriptors or fingerprints supply; '
              '"no" is consistent with the gap not being an access problem (for example a difference between tree ensembles and neural networks '
              'on this feature type); neither is a proof.')


def _cellk(d, model, sc, sp, k=5):
    """Rows of `model` in one setting, seeds 0..k-1 only, sorted by seed; None unless every one of the k seeds is present."""
    g = d[(d.model == model) & (d.scheme == sc) & (d.split == sp) & (d.seed < k)].sort_values('seed')
    return g if list(g.seed) == list(range(k)) else None


def _stage_d_frame(path, ds):
    df = load_results(path)
    if df.empty:
        return df
    if 'dataset' not in df.columns:
        df['dataset'] = 'legacy'
    return df[df.dataset.fillna('legacy') == ds]


def stage_d(ds, results, base, k=5):
    """Rules D1, D2, D4 exactly as declared in PAPER1_V5_STAGE_D_RULES.md.  A verdict is printed only when every cell it needs has seeds 0..k-1."""
    new, old = _stage_d_frame(results, ds), _stage_d_frame(base or BASE_RESULTS, ds)
    print(f'\n== Stage D [{ds}] seeds 0-{k-1}; comparators from {base or BASE_RESULTS.relative_to(ROOT)}, Stage D rows from {results or "results/results.jsonl"} ==')
    if k != 5:
        print(f'  note: the rules are declared for seeds 0-4 (k = 5); k = {k} was requested')
    if old.empty:
        print('  comparator file missing or empty: rows missing, no verdicts'); return
    if new.empty:
        new = pd.DataFrame({c: [] for c in old.columns})
    cells = [(sc, sp) for sc in SCHEMES for sp in SPLITS]

    print('\n-- D1. Deep learning curve: test ROC-AUC at 25/50/75% (Stage D rows) and 100% (default row) of the training split --')
    for m in ('chemberta_only', 'gatgcn_oh_gated'):
        gains = []
        for sc, sp in cells:
            c = {f: _cellk(new, f'{m}_f{f}', sc, sp, k) for f in (25, 50, 75)}; c[100] = _cellk(old, m, sc, sp, k)
            if any(v is None for v in c.values()):
                print(f'  {m:16s} {sc:24s} {sp:9s} rows missing ({", ".join(str(f) + "%" for f, v in c.items() if v is None)})'); continue
            g, p = paired(c[100].roc_auc, c[50].roc_auc); gains.append(g)
            lg = {f: _cellk(old, n, sc, sp, k) for f, n in ((25, 'lgbm_f25'), (50, 'lgbm_f50'), (75, 'lgbm_f75'), (100, 'lgbm'))}
            ctx = (' | LightGBM (80% fit set, qualitative): ' + ' '.join(f'{f}%:{v.roc_auc.mean():.3f}' for f, v in lg.items())) if all(v is not None for v in lg.values()) else ''
            print(f'  {m:16s} {sc:24s} {sp:9s} ' + ' '.join(f'{f}%:{v.roc_auc.mean():.3f}' for f, v in sorted(c.items()))
                  + f' | gain 50->100%: {g:+.4f} (p={p:.3f}){ctx}')
        if len(gains) == 4:
            v = ('not data-limited' if all(g <= .01 for g in gains) else 'data-limited' if sum(g >= .02 for g in gains) >= 3 else 'intermediate')
            print(f'  RULE D1 {m}: {v} (gains {", ".join(f"{g:+.3f}" for g in gains)})')
        else:
            print(f'  RULE D1 {m}: rows missing in {4 - len(gains)} of 4 settings; no verdict')

    print('\n-- D2. Checkpoint swap: chemberta_only with checkpoint c minus the default checkpoint (paired, unadjusted) --')
    done, any_help, partial, n_cmp = 0, False, False, 0
    for tag, repo in D2_TAGS.items():
        name = f'chemberta_only_ck_{tag}'
        if new[new.model == name].empty:
            print(f'  {tag:11s} {repo}: not run (no rows)'); continue
        helps, near, n_ok = False, 0, 0
        for sc, sp in cells:
            a, b, l = _cellk(new, name, sc, sp, k), _cellk(old, 'chemberta_only', sc, sp, k), _cellk(old, 'lgbm', sc, sp, k)
            if a is None or b is None or l is None:
                print(f'  {tag:11s} {sc:24s} {sp:9s} rows missing'); continue
            n_ok += 1; n_cmp += 1; dm, p = paired(a.roc_auc, b.roc_auc)
            helps |= dm >= .005 and p < .05; near += a.roc_auc.mean() >= l.roc_auc.mean() - .01
            print(f'  {tag:11s} {sc:24s} {sp:9s} ck {a.roc_auc.mean():.3f} default {b.roc_auc.mean():.3f} | diff {dm:+.4f} (p={p:.3f}) | lgbm {l.roc_auc.mean():.3f}')
        if n_ok == 4:
            done += 1; any_help |= helps
            print(f'  RULE D2 {tag}: {"helps" if helps else "does not help"}; descriptive: within 0.01 of LightGBM in {near}/4 settings')
        else:
            partial = True; any_help |= helps; print(f'  RULE D2 {tag}: rows missing in {4 - n_ok} of 4 settings; no verdict')
    if any_help:      # a hit in any complete cell already licenses the sentence
        print(f'  RULE D2: "pretraining is limiting" is licensed ({n_cmp} unadjusted checkpoint x setting comparisons made)')
    elif partial:
        print('  RULE D2: incomplete, no overall verdict ("pretraining is limiting" is not ruled out until every started checkpoint has all cells)')
    elif done == 0:
        print('  RULE D2: not run (no rows for any checkpoint)')
    else:
        print(f'  RULE D2: "pretraining is limiting" is NOT licensed ({n_cmp} unadjusted checkpoint x setting comparisons made)')

    print('\n-- D4. Descriptor access: variant minus chemberta_only (default), and vs LightGBM (default) --')
    for v in ('chemberta_desc', 'chemberta_ecfp'):
        imp = ge01 = near = n_ok = 0
        for sc, sp in cells:
            a, b, l = _cellk(new, v, sc, sp, k), _cellk(old, 'chemberta_only', sc, sp, k), _cellk(old, 'lgbm', sc, sp, k)
            if a is None or b is None or l is None:
                print(f'  {v:15s} {sc:24s} {sp:9s} rows missing'); continue
            n_ok += 1; dm, p = paired(a.roc_auc, b.roc_auc)
            imp += dm >= .02 and p < .05; ge01 += dm >= .01; near += a.roc_auc.mean() >= l.roc_auc.mean() - .01
            nf = f' n_feat {a.n_feat.mean():.0f}' if 'n_feat' in a and a.n_feat.notna().any() else ''
            print(f'  {v:15s} {sc:24s} {sp:9s} variant {a.roc_auc.mean():.3f} chemberta_only {b.roc_auc.mean():.3f} | diff {dm:+.4f} (p={p:.3f}) | lgbm {l.roc_auc.mean():.3f}{nf}')
        if n_ok < 4:
            print(f'  RULE D4 {v}: rows missing in {4 - n_ok} of 4 settings; no verdict'); continue
        improves = imp >= 3; closes = improves and near >= 3
        verdict = 'closes the gap' if closes else 'partly' if ge01 >= 3 else 'no'
        print(f'  RULE D4 {v}: {verdict} (improves={improves}: {imp}/4 settings with diff >= 0.02 and p < 0.05; diff >= 0.01 in {ge01}/4; within 0.01 of LightGBM in {near}/4)')
    print('  Pre-declared reading (quoted as written): ' + D4_READING)


E_BASE = RES / 'frozen' / 'results_v5_stageE.jsonl'      # holds the D2 comparator rows chemberta_only_ck_<tag> and lgbm, seeds 0-4
E_VARIANTS = ('gatgcn_oh_gated_ablate', 'gatgcn_oh_gated_auxmd')
E_TAGS = ('mtr77', 'pubchem10m')                           # = src/bench.py STAGE_E_TAGS
E_READING = ('if E1 and E2 are both "no" for every (v, c), the branch conclusion holds with both stronger encoders at the default configuration; '
             'if any cell says "matters" or "improves" it is reported as a boundary condition of the central claim, with the same prominence.')


def stage_e(ds, results, base, k=5):
    """Rules E1, E2 exactly as declared in PAPER1_V5_STAGE_E_RULES.md.  A verdict is printed only when every cell it needs has seeds 0..k-1."""
    new, old = _stage_d_frame(results, ds), _stage_d_frame(base or E_BASE, ds)
    print(f'\n== Stage E [{ds}] seeds 0-{k-1}; comparators from {base or E_BASE.relative_to(ROOT)}, Stage E rows from {results or "results/results.jsonl"} ==')
    if k != 5:
        print(f'  note: the rules are declared for seeds 0-4 (k = 5); k = {k} was requested')
    if old.empty:
        print('  comparator file missing or empty: rows missing, no verdicts'); return
    if new.empty:
        new = pd.DataFrame({c: [] for c in old.columns})
    cells = [(sc, sp) for sc in SCHEMES for sp in SPLITS]
    n_cmp, hit, incomplete, done = 0, False, False, 0
    for v in E_VARIANTS:
        for tag in E_TAGS:
            name, comp = f'{v}_ck_{tag}', f'chemberta_only_ck_{tag}'
            print(f'\n-- {name}: E1 zeroing the graph vector; E2 minus {comp} (paired, unadjusted) --')
            if new[new.model == name].empty:
                print('  rows missing (no Stage E rows for this cell: not run)'); incomplete = True; continue
            e1 = e2 = near = n_ok = 0
            for sc, sp in cells:
                a, b, l = _cellk(new, name, sc, sp, k), _cellk(old, comp, sc, sp, k), _cellk(old, 'lgbm', sc, sp, k)
                if a is None or b is None or l is None:
                    print(f'  {sc:24s} {sp:9s} rows missing'); continue
                if 'abl_zero_gnn_roc_auc' not in a or a.abl_zero_gnn_roc_auc.isna().any():
                    print(f'  {sc:24s} {sp:9s} rows missing (no zero-graph ablation fields)'); continue
                n_ok += 1; n_cmp += 1
                dz, pz = paired(a.abl_zero_gnn_roc_auc, a.roc_auc); df_, pf = paired(a.roc_auc, b.roc_auc)
                e1 += dz <= -.005 and pz < .05; e2 += df_ >= .005 and pf < .05; near += a.roc_auc.mean() >= l.roc_auc.mean() - .01
                aux = f' | graph-head AUC {a.aux_gnn_roc_auc.mean():.3f}' if 'aux_gnn_roc_auc' in a and a.aux_gnn_roc_auc.notna().any() else ''
                print(f'  {sc:24s} {sp:9s} {name.split("_ck_")[0].replace("gatgcn_oh_gated_", ""):6s} {a.roc_auc.mean():.3f} {comp.replace("chemberta_only_ck_", "cb_only_"):17s} {b.roc_auc.mean():.3f} | '
                      f'E2 diff {df_:+.4f} (p={pf:.3f}) | E1 zero-graph {dz:+.4f} (p={pz:.3f}) | lgbm {l.roc_auc.mean():.3f}{aux}')
            if n_ok < 4:
                incomplete = True
                print(f'  RULE E1 {name}: rows missing in {4 - n_ok} of 4 settings; no verdict')
                print(f'  RULE E2 {name}: rows missing in {4 - n_ok} of 4 settings; no verdict')
                continue
            done += 1; hit |= e1 >= 2 or e2 >= 1
            print(f'  RULE E1 {name}: {"the graph branch matters" if e1 >= 2 else "does not matter"} ({e1}/4 settings with zero-graph drop >= 0.005 and p < 0.05; needs 2)')
            print(f'  RULE E2 {name}: {"fusion improves" if e2 >= 1 else "does not improve"} ({e2}/4 settings with gain over {comp} >= 0.005 and p < 0.05; needs 1); '
                  f'descriptive: within 0.01 of LightGBM in {near}/4 settings')
    print(f'\n  Multiplicity: {n_cmp} unadjusted comparisons per rule were evaluated ({len(E_VARIANTS) * len(E_TAGS)} cells x 4 settings = 16 when complete).')
    if hit:
        print('  RULE E: at least one cell says "matters" or "improves": reported as a boundary condition of the central claim, with the same prominence (rules file, section 2).')
    elif incomplete or done < len(E_VARIANTS) * len(E_TAGS):
        print('  RULE E: incomplete, no overall verdict (the null reading needs all four cells complete)')
    else:
        print('  RULE E: E1 and E2 are both "no" for every (v, c).')
    print('  Pre-declared reading (quoted as written): ' + E_READING)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='legacy')
    ap.add_argument('--fused', default='gatgcn_oh_gated')
    ap.add_argument('--desc', default='lgbm')
    ap.add_argument('--k', type=int, default=5, help='seeds per cell for rules C, F and L (v5: 10; C needs results/preds_* files for all k seeds)')
    ap.add_argument('--only', default='', help='run only these sections, e.g. FL (default: all); D = v5 Stage D (rules D1, D2, D4; never in the default run), E = v5 Stage E (rules E1, E2; never in the default run)')
    ap.add_argument('--results', default=None, help='results file to read (default results/results.jsonl)')
    ap.add_argument('--base', default=None, help='comparators file for --only D and --only E (default for both: results/frozen/results_v5_stageE.jsonl, which contains every v5 row)')
    a = ap.parse_args()
    on = lambda x: not a.only or x in a.only
    if 'D' in a.only: stage_d(a.dataset, a.results, a.base, a.k)       # explicit only; --only D alone skips every other section
    if 'E' in a.only: stage_e(a.dataset, a.results, a.base, a.k)       # v5 Stage E (rules E1, E2); explicit only
    if on('C'): complementarity(a.dataset, a.fused, a.desc, a.k)
    df = load_results(a.results)
    if len(df):
        if on('M'): modality(df, a.dataset)
        if on('T'): train_only(df, a.dataset, a.fused)
        if on('F'): feature_families(df, a.dataset, a.k)
        if on('L'): learning_curve(df, a.dataset, a.k)
        if on('R'): remedies(df, a.dataset)
