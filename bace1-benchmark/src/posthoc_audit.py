#!/usr/bin/env python
"""POST HOC audit of the v5 results (descriptive; no rule, no verdict, nothing here is pre-declared).

Reads only committed files: results/frozen/results_v5_stageE.jsonl (every v5 row: the 1,421 ten-seed rows, Stage D and Stage E; 1,721 in all) and
results/frozen/tune_logs_v5.tgz (the per-config tuning logs).  Prints five sections; the output is kept in
bace1_earlier_draft/V5_POSTHOC_OUTPUT.txt and every post hoc number in the manuscript must come from there.

 P1  Holm adjustment of the Stage D comparisons that the rules applied unadjusted (D2: 12 checkpoint x setting; D4: 8 variant x setting).
 P2  Tuning headroom of the deep models: default vs validation-selected vs best-test-of-12 ("oracle", test used only to measure headroom,
     never to select) configuration, and how well validation ranks configurations on test.  CPU models log validation AUC only.
 P3  Gated-fusion configurations by variant and by learning-rate ratio: test ROC-AUC and the change when the graph vector is zeroed
     (confounding check for the descriptive T5 line of V5_TUNING_RESULTS.md).
 P4  Seed-block check: the gap to default LightGBM in seeds 0-4 against seeds 5-9 (Stage A ran on other nodes).
 P5  Tuned gated fusion: graph-branch diagnostic of the validation-selected configurations at ten seeds.

Usage (from bace1-benchmark/):  python src/posthoc_audit.py | tee ../bace1_earlier_draft/V5_POSTHOC_OUTPUT.txt
"""
import io, json, tarfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
S = [('intermediate_as_inactive', 'random'), ('intermediate_as_inactive', 'scaffold'),
     ('drop_intermediate', 'random'), ('drop_intermediate', 'scaffold')]
TAG = lambda sc, sp: f'{"fold" if sc.startswith("inter") else "drop"}/{sp}'

R = pd.read_json(ROOT / 'results' / 'frozen' / 'results_v5_stageE.jsonl', lines=True)
R['dataset'] = R.dataset.fillna('legacy').replace({'': 'legacy'})
A = R[R.dataset == 'legacy']


def v(m, sc, sp, k=10, col='roc_auc'):
    g = A[(A.model == m) & (A.scheme == sc) & (A.split == sp) & (A.seed < k)].sort_values('seed')
    return pd.Series(g[col].to_numpy(float), index=g.seed.to_numpy())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
    return adj


print('== P1. Holm adjustment of the Stage D comparisons (post hoc; the pre-declared rules are unadjusted) ==')
rows = []
for ck in ('mlm77', 'mtr77', 'pubchem10m'):
    for sc, sp in S:
        a, b = v(f'chemberta_only_ck_{ck}', sc, sp, 5), v('chemberta_only', sc, sp, 5)
        rows.append((f'D2 {ck}', TAG(sc, sp), float((a - b).mean()), float(stats.ttest_rel(a, b).pvalue)))
adj = holm([r[3] for r in rows])
for r, q in zip(rows, adj): print(f'  {r[0]:16s} {r[1]:14s} diff {r[2]:+.4f}  p {r[3]:.3f}  Holm(12) {q:.3f}')
print(f'  D2: {int((adj < 0.05).sum())} of 12 comparisons significant after Holm(12); all 8 mtr77 and pubchem10m differences positive: '
      f'{all(r[2] > 0 for r in rows if "mlm77" not in r[0])}')
rows = []
for m in ('chemberta_desc', 'chemberta_ecfp'):
    for sc, sp in S:
        a, b = v(m, sc, sp, 5), v('chemberta_only', sc, sp, 5)
        rows.append((f'D4 {m}', TAG(sc, sp), float((a - b).mean()), float(stats.ttest_rel(a, b).pvalue)))
adj = holm([r[3] for r in rows])
for r, q in zip(rows, adj): print(f'  {r[0]:24s} {r[1]:14s} diff vs chemberta_only {r[2]:+.4f}  p {r[3]:.3f}  Holm(8) {q:.3f}')
print('  D4: chemberta_ecfp significant after Holm(8) in', int(sum(q < 0.05 for r, q in zip(rows, adj) if 'ecfp' in r[0])), 'of 4 settings;',
      'chemberta_desc in', int(sum(q < 0.05 for r, q in zip(rows, adj) if 'desc' in r[0])), 'of 4')

# ---- tuning logs (from the committed tarball) -----------------------------------------------------------------------------
L = []
with tarfile.open(ROOT / 'results' / 'frozen' / 'tune_logs_v5.tgz') as tf:
    for mem in tf.getmembers():
        if not mem.name.endswith('.jsonl'): continue
        model = Path(mem.name).name.split('_drop_')[0].split('_intermediate_as')[0]
        last = {}
        for line in io.TextIOWrapper(tf.extractfile(mem)):
            r = json.loads(line)
            if r.get('status', 'ok') == 'ok': last[r['cfg_id']] = r             # a restart can repeat a config line: keep the last ok
        stem = Path(mem.name).stem; seed = int(stem.rsplit('_', 1)[1])
        for r in last.values():
            r['model'], r['seed'], r['file'] = model, seed, stem
            r['scheme'] = 'intermediate_as_inactive' if '_intermediate_as_inactive_' in stem else 'drop_intermediate'
            r['split'] = 'random' if '_random_' in stem else 'scaffold'
            L.append(r)
L = pd.DataFrame(L)

print('\n== P2. Tuning headroom, deep models (test AUC over the logged configs; "oracle" = best test AUC among them, for measuring headroom only) ==')
for m in ('chemberta_only', 'gatgcn_oh_gated'):
    g = L[L.model == m]; rows = []
    for _, c in g.groupby('file'):
        d = c[c.cfg_id == 0].roc_auc.iloc[0]; best = c.roc_auc.max(); sel = c.loc[c.val_roc_auc.idxmax()].roc_auc
        rows.append((d, best, sel, stats.spearmanr(c.val_roc_auc, c.roc_auc).correlation, c.roc_auc.std(), len(c)))
    r = np.array(rows, float)
    print(f'  {m:16s} cells {len(r)}  configs/cell {int(r[:, 5].min())}-{int(r[:, 5].max())}  default {r[:, 0].mean():.4f}  validation-selected {r[:, 2].mean():.4f}  '
          f'oracle {r[:, 1].mean():.4f}  oracle minus default {np.mean(r[:, 1] - r[:, 0]):+.4f}  mean Spearman(val, test) across configs {np.nanmean(r[:, 3]):+.2f}  '
          f'mean s.d. of test AUC across configs {r[:, 4].mean():.4f}')
print('  oracle gated fusion minus tuned LightGBM (tuned LightGBM = the validation-selected rows), per setting:')
for sc, sp in S:
    og = L[(L.model == 'gatgcn_oh_gated') & (L.scheme == sc) & (L.split == sp)].groupby('seed').roc_auc.max()
    lg = v('lgbm_tuned', sc, sp)
    print(f'    {TAG(sc, sp):14s} oracle gated {og.mean():.4f}   tuned LightGBM {lg.mean():.4f}   gap {og.mean() - lg.mean():+.4f}   (10 seeds)')

print('\n== P3. Gated-fusion configurations by variant and learning-rate ratio (all logged configs) ==')
g = L[L.model == 'gatgcn_oh_gated'].copy()
g['variant'] = g.cfg.apply(lambda s: json.loads(s)['variant']); g['dz'] = g.abl_zero_gnn_roc_auc - g.roc_auc
g['ratio_bin'] = pd.cut(g.lr_ratio, [0, 0.03, 0.07, 0.15, 1], labels=['<=0.03', '0.03-0.07', '0.07-0.15', '>0.15'])
print(g.groupby('variant').agg(n=('roc_auc', 'size'), test_auc=('roc_auc', 'mean'), zero_graph_change=('dz', 'mean')).round(4).to_string())
print(g.groupby(['variant', 'ratio_bin'], observed=True).agg(n=('roc_auc', 'size'), test_auc=('roc_auc', 'mean'),
                                                              zero_graph_change=('dz', 'mean')).round(4).to_string())

print('\n== P4. Seed-block check: gap to default LightGBM (ROC-AUC), seeds 0-4 against seeds 5-9, per setting ==')
for m in ('gatgcn_oh_gated', 'chemberta_only', 'chemprop', 'gatgcn_oh_only'):
    for blk, (lo, hi) in {'0-4': (0, 5), '5-9': (5, 10)}.items():
        gaps = [(v(m, sc, sp) - v('lgbm', sc, sp))[lo:hi].mean() for sc, sp in S]
        print(f'  {m:16s} minus lgbm, seeds {blk}: ' + '  '.join(f'{TAG(sc, sp)} {x:+.4f}' for (sc, sp), x in zip(S, gaps)))

print('\n== P5. Tuned gated fusion: graph-branch diagnostic of the validation-selected configurations, 10 seeds ==')
T = A[A.model == 'gatgcn_oh_gated_tuned'].copy(); T['share'] = T.diag_contrib_gnn / T.diag_contrib_bert
print(T.groupby(['scheme', 'split']).agg(n=('seed', 'size'), input_share=('share', 'mean'), zero_fraction=('diag_gnn_zero_frac', 'mean'),
                                         dead_units=('diag_gnn_dead_units', 'mean'), graph_norm=('diag_gnn_norm', 'mean'),
                                         bert_norm=('diag_bert_norm', 'mean')).round(3).to_string())
