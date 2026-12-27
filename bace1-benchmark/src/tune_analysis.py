"""v5 rules T2-T5 on the tuned results (PAPER1_V5_PLAN.md section 3).  Descriptive plus the pre-declared thresholds; nothing is tuned here.

Usage (repo root):  python src/tune_analysis.py [results/results.jsonl]
Prints the pre-flight, the rule evidence, one RULE line per rule (with the number of seeds used), an independent pandas re-computation of two random
cells, and writes bace1_earlier_draft/revised_v5/paper1_tuned.tex.  If the pre-flight fails it writes bace1_earlier_draft/V5_TUNING_STOP.md and exits 1.
Reads results.jsonl (Set A = legacy rows) and results/tune/*.jsonl.  Per-cell vectors come from paper1_tables.seed_values (the accessor of the tables).
Tests: two-sided scipy ttest_rel paired by seed, as in paper1_tables.py; Holm over the four settings where a rule says "Holm-adjusted".
Thresholds are those of the plan (T2: 0.005, p < 0.05; T3: -0.01 / +0.005, Holm p < 0.05; T4: 0.005, p < 0.05, two of four settings) and are not options.
"""
import json, os, random, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune
DRAFT = HERE.parents[1] / 'bace1_earlier_draft'
V5 = DRAFT / 'revised_v5'
_argv, sys.argv = sys.argv, ['paper1_tables.py', '--out', str(V5)]     # paper1_tables reads sys.argv at import
import paper1_tables as pt
sys.argv = _argv

PATH = sys.argv[1] if len(sys.argv) > 1 else 'results/results.jsonl'
TUNE_DIR = Path(PATH).resolve().parent / 'tune'
raw = pd.DataFrame(map(json.loads, open(PATH)))
raw['dataset'] = raw['dataset'].fillna('legacy').replace({'': 'legacy'}) if 'dataset' in raw else 'legacy'
df = raw[raw.dataset == 'legacy']
SET = tune.SETTINGS
FAM = ['lgbm', 'rf', 'svm', 'chemberta_only', 'gatgcn_oh_gated']
NSEED = 10
short = lambda sc, sp: f"{'drop' if sc.startswith('drop') else 'fold'}/{sp}"
col = lambda model, sc, sp, key: pt.seed_values(df, 'legacy', sc, sp, model, key)
log_file = lambda m, sc, sp, s: TUNE_DIR / f'{m}_{sc}_{sp}_{s}.jsonl'

def paired(a, b):
    s = a.index.intersection(b.index); assert len(s) == NSEED, (len(s), 'seeds shared')
    d = a[s] - b[s]
    return float(d.mean()), float(stats.ttest_rel(a[s], b[s]).pvalue), len(s)

def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj

def read_ok(path):
    """{cfg_id: record} of the ok lines of a per-config log (an ok line supersedes a failed one, as tune.read_log)."""
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if r['status'] == 'ok': out[r['cfg_id']] = r
    return out

# ---------------------------------------------------------------- pre-flight
print('=== PRE-FLIGHT ===')
problems = []
print('seeds per cell (rows of <model>_tuned / of <model>, Set A); expected', NSEED)
print(f'{"family":18s}' + ''.join(f'{short(sc, sp):>14s}' for sc, sp in SET))
for m in FAM:
    cells = []
    for sc, sp in SET:
        nt, nd = len(col(f'{m}_tuned', sc, sp, 'roc_auc')), len(col(m, sc, sp, 'roc_auc'))
        cells.append(f'{nt}/{nd}')
        if nt != NSEED or nd != NSEED: problems.append(f'{m} {short(sc, sp)}: {nt} tuned / {nd} default seeds (want {NSEED})')
        for mm in (m, f'{m}_tuned'):
            k = df[(df.model == mm) & (df.scheme == sc) & (df.split == sp)]
            if k.seed.duplicated().any(): problems.append(f'{mm} {short(sc, sp)}: duplicated seed rows')
    print(f'{m:18s}' + ''.join(f'{c:>14s}' for c in cells))
nlog = len(list(TUNE_DIR.glob('*.jsonl'))) if TUNE_DIR.exists() else 0
print(f'results/tune/*.jsonl: {nlog} per-config logs (expected {len(FAM) * len(SET) * NSEED})')
if nlog < len(FAM) * len(SET) * NSEED: problems.append(f'only {nlog} per-config logs')
n_chk = n_bad = 0
for m in FAM:
    for sc, sp in SET:
        t = df[(df.model == f'{m}_tuned') & (df.scheme == sc) & (df.split == sp)].set_index('seed')
        for s, r in t.iterrows():
            n_chk += 1
            if not log_file(m, sc, sp, s).exists(): problems.append(f'{m} {short(sc, sp)} seed {s}: no per-config log'); continue
            lg = read_ok(log_file(m, sc, sp, s))
            best = min(lg.values(), key=lambda x: (-x['val_roc_auc'], x['cfg_id']))      # tune.select_best: highest val_roc_auc, ties -> lower cfg_id
            if r.cfg_id != best['cfg_id'] or abs(r.val_roc_auc - best['val_roc_auc']) > 1e-9 or len(lg) != tune.BUDGET[m]:
                n_bad += 1; problems.append(f'{m} {short(sc, sp)} seed {s}: row cfg_id {r.cfg_id}, log argmax {best["cfg_id"]} ({len(lg)} ok configs, budget {tune.BUDGET[m]})')
print(f'reported cfg_id == argmax of val_roc_auc over the per-config log (and val_roc_auc equal, all budget configs ok): {n_chk - n_bad}/{n_chk}')
if problems:
    msg = '# V5 tuning: pre-flight STOP\n\n' + '\n'.join(f'- {p}' for p in problems) + '\n'
    (DRAFT / 'V5_TUNING_STOP.md').write_text(msg); print('PRE-FLIGHT FAILED; wrote V5_TUNING_STOP.md\n' + msg); sys.exit(1)
print('PRE-FLIGHT PASS')
res = {}          # (rule, family-or-None, setting) -> (mean difference, unadjusted p), reused by the independent check

print('\n=== 0. Gate on Grid numbers: tuned rows whose selected config is config 0 vs the stored default (CPU, deterministic) ===')
worst, n = 0, 0
for m in tune.CPU_MODELS:
    for sc, sp in SET:
        t = df[(df.model == f'{m}_tuned') & (df.scheme == sc) & (df.split == sp)].set_index('seed')
        d = col(m, sc, sp, 'roc_auc')
        for s, r in t[t.cfg_id == 0].iterrows(): worst = max(worst, abs(r.roc_auc - d[s])); n += 1
print(f'{n} cells with cfg_id==0 selected; max |tuned - default| ROC-AUC = {worst:.1e}  (gate 1e-4: {"PASS" if worst <= 1e-4 else "FAIL"})')
print('Deep (GPU runs are not bit-deterministic; smoke rule: config 0 test ROC-AUC within 0.02 of the stored default), from the per-config logs')
for m in ('chemberta_only', 'gatgcn_oh_gated'):
    dd, d0 = [], []
    for sc, sp in SET:
        d = col(m, sc, sp, 'roc_auc')
        for s in range(NSEED):
            r = read_ok(log_file(m, sc, sp, s)).get(0)
            if r is not None: dd.append(r['roc_auc'] - d[s]); d0 += [dd[-1]] if s == 0 else []
    dd, d0 = np.array(dd), np.array(d0)
    print(f'{m:18s} seed 0: max |diff| {np.abs(d0).max():.4f} ({"PASS" if np.abs(d0).max() <= 0.02 else "FAIL"} at 0.02);  all {len(dd)} cells: mean {dd.mean():+.4f}, sd {dd.std():.4f}, '
          f'{int((np.abs(dd) > 0.02).sum())} beyond 0.02 (max {np.abs(dd).max():.3f})')

print('\n=== Selection frequency (cfg_id of the validation-selected config, counts over the 40 cells of each model; cfg_id 0 = default) ===')
for m in FAM:
    t = df[df.model == f'{m}_tuned']
    cnt = t.cfg_id.astype(int).value_counts()
    print(f'{m}: ' + ', '.join(f'{i}x{n}' for i, n in cnt.items()) + f'   ({len(cnt)} distinct of {tune.BUDGET[m]})')
    for i in cnt.index[:3]: print(f'    cfg {i}: {t[t.cfg_id == i].cfg.iloc[0]}')

print('\n=== Optimism check (no rule): mean validation ROC-AUC of the selected config minus mean test ROC-AUC, all 40 cells of a family ===')
for m in FAM:
    t = df[df.model == f'{m}_tuned']
    per = ', '.join(f'{short(sc, sp)} {float((t[(t.scheme == sc) & (t.split == sp)].val_roc_auc - t[(t.scheme == sc) & (t.split == sp)].roc_auc).mean()):+.4f}' for sc, sp in SET)
    print(f'{m:18s} val {t.val_roc_auc.mean():.4f}  test {t.roc_auc.mean():.4f}  val - test = {float((t.val_roc_auc - t.roc_auc).mean()):+.4f}   per setting: {per}')

print('\n=== T2  tuned minus default ROC-AUC (mean over seeds; paired over seeds, unadjusted two-sided p) ===')
rules = []
for m in FAM:
    hit = []
    for sc, sp in SET:
        dm, p, k = paired(col(f'{m}_tuned', sc, sp, 'roc_auc'), col(m, sc, sp, 'roc_auc')); res[('T2', m, (sc, sp))] = (dm, p)
        ok = dm >= 0.005 and p < 0.05; hit.append(ok)
        print(f'{m:18s} {short(sc, sp):10s} default {col(m, sc, sp, "roc_auc").mean():.4f}  tuned {col(f"{m}_tuned", sc, sp, "roc_auc").mean():.4f}  diff {dm:+.4f}  p={p:.4f}  n={k}{"  <-- meets" if ok else ""}')
    rules.append(f'RULE T2 {m}: tuned minus default ROC-AUC >= 0.005 with p < 0.05 (paired, unadjusted) in at least one setting -> '
                 f'{"helped" if any(hit) else "NOT helped"}  [{sum(hit)}/4 settings meet it; seeds used: {NSEED}]')

print('\n=== T3  tuned gated GAT-GCN minus tuned LightGBM, ROC-AUC ===')
rows = []
for sc, sp in SET:
    dm, p, k = paired(col('gatgcn_oh_gated_tuned', sc, sp, 'roc_auc'), col('lgbm_tuned', sc, sp, 'roc_auc')); res[('T3', None, (sc, sp))] = (dm, p); rows.append((sc, sp, dm, p, k))
adj = holm([r[3] for r in rows])
for (sc, sp, dm, p, k), pa in zip(rows, adj):
    print(f'{short(sc, sp):10s} gated {col("gatgcn_oh_gated_tuned", sc, sp, "roc_auc").mean():.4f}  lgbm {col("lgbm_tuned", sc, sp, "roc_auc").mean():.4f}  diff {dm:+.4f}  p={p:.3g}  Holm p={pa:.3g}  n={k}')
comp = sum(r[2] >= -0.01 for r in rows); better = sum(r[2] >= 0.005 and pa < 0.05 for r, pa in zip(rows, adj))
verdict = 'better' if better >= 1 else 'competitive' if comp >= 3 else 'behind'
rules.append(f'RULE T3: tuned gated minus tuned LightGBM ROC-AUC: competitive if >= -0.01 in >= 3 of 4 settings ({comp}/4); better if >= +0.005 with Holm-adjusted p < 0.05 in >= 1 setting ({better}/4) '
             f'-> {verdict}  [seeds used: {NSEED}]')

print('\n=== T4  tuned gated: change in test ROC-AUC when the graph vector is zeroed (abl_zero_gnn_roc_auc minus roc_auc; negative = lower) ===')
hit = 0
for sc, sp in SET:
    r = col('gatgcn_oh_gated_tuned', sc, sp, 'roc_auc')
    dz, pz, k = paired(col('gatgcn_oh_gated_tuned', sc, sp, 'abl_zero_gnn_roc_auc'), r); res[('T4', None, (sc, sp))] = (dz, pz)
    dmn, pm_, _ = paired(col('gatgcn_oh_gated_tuned', sc, sp, 'abl_mean_gnn_roc_auc'), r)
    ok = pt.t4_meets(dz, pz); hit += ok
    print(f'{short(sc, sp):10s} zero-graph change {dz:+.4f} (p={pz:.4f}, n={k})   [mean-graph change {dmn:+.4f} (p={pm_:.4f})]{"  <-- meets" if ok else ""}')
rules.append(pt.t4_rule_line(hit, NSEED))

print('\n=== T5  learning-rate balance (descriptive, no threshold) ===')
for m in ('chemberta_only', 'gatgcn_oh_gated'):
    t = df[df.model == f'{m}_tuned']
    print(f'{m}: selected lr_bert/lr_rest per setting: min / median / max; count of each ratio')
    for sc, sp in SET:
        r = t[(t.scheme == sc) & (t.split == sp)].lr_ratio
        print(f'  {short(sc, sp):10s} {r.min():.4f} / {r.median():.4f} / {r.max():.4f}   ' + ', '.join(f'{k:.3g}x{v}' for k, v in r.round(5).value_counts().sort_index().items()))
g = df[df.model == 'gatgcn_oh_gated_tuned'].copy()
g['variant'] = [json.loads(c)['variant'] for c in g.cfg]
print('gatgcn_oh_gated: selected variant per setting: ' + '; '.join(f'{short(sc, sp)}: ' + str({k: int(v) for k, v in g[(g.scheme == sc) & (g.split == sp)].variant.value_counts().items()}) for sc, sp in SET))
g['chg'] = g.abl_zero_gnn_roc_auc - g.roc_auc          # the T4 quantity, per run
def split_by(label, cut, lo_mask, hi_mask):
    lo, hi = g[lo_mask]['chg'], g[hi_mask]['chg']
    print(f'  {label}: cut {cut:.4g}: ratio below -> mean zero-graph change {lo.mean():+.4f} (n={len(lo)});  ratio above -> {hi.mean():+.4f} (n={len(hi)});  at the cut (excluded): {len(g) - len(lo) - len(hi)}')
print('T4 quantity (zero-graph change in ROC-AUC, tuned gated runs) by learning-rate ratio, pooled over the 40 runs (no test):')
med = float(g.lr_ratio.median()); split_by('median of the selected ratios', med, g.lr_ratio < med - 1e-9, g.lr_ratio > med + 1e-9)
cut = float(np.median([c['lr_bert'] / c['lr_rest'] for c in tune.configs_for('gatgcn_oh_gated')]))
split_by('median of the 12 searched ratios', cut, g.lr_ratio < cut - 1e-9, g.lr_ratio >= cut - 1e-9)

# ---------------------------------------------------------------- paper1_tuned.tex
def tuned_tex():
    metrics = [('roc_auc', 'ROC-AUC'), ('bal_acc', 'Bal.\\ acc.')]
    lab = lambda sc, sp: f"{pt.SCHEME_TAG[sc]}, {sp[:4] if sp == 'random' else 'scaf.'}"
    sets = [s for s in pt.LEGACY_SETTINGS]
    head = ' & '.join(f'\\multicolumn{{4}}{{c}}{{{h}}}' for _, h in metrics)
    sub = ' & '.join(lab(sc, sp) for _ in metrics for (_, sc, sp) in sets)
    lines = ['\\begin{tabular}{l' + 'c' * (4 * len(metrics)) + '}', '\\toprule', f' & {head} \\\\',
             '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}', f'Model & {sub} \\\\', '\\midrule']
    def row(name, model):
        return f'{name} & ' + ' & '.join(pt.pm(*pt.mean_sd(pt.seed_values(df, *s, model, key))) for key, _ in metrics for s in sets) + ' \\\\'
    for m in FAM:
        lines += [row(f'{pt.NAMES[m]}, default', m), row(f'{pt.NAMES[m]}, tuned', f'{m}_tuned')]
        lines.append('\\midrule')
    lines += [row('Chemprop (untuned)', 'chemprop'), '\\bottomrule', '\\end{tabular}']
    ks = sorted({len(pt.seed_values(df, *s, mm, 'roc_auc')) for s in sets for mm in [*FAM, *(f'{m}_tuned' for m in FAM), 'chemprop']})
    assert len(ks) == 1, ks
    bud = '/'.join(str(tune.BUDGET[m]) for m in FAM)
    cap = (f'Default and tuned results on Set A. Tuned: per setting and seed, the configuration with the best validation ROC-AUC out of a fixed random search '
           f'(budgets {bud} for LightGBM, RF, SVM, ChemBERTa only, gated fusion), refitted and scored once on the test split. Default: the settings of the main tables. '
           f'Chemprop was not tuned. Mean $\\pm$ s.d. over {ks[0]} seeds. Gated fusion is the GAT-GCN model on one-hot atom features; ``tuned\'\' gated fusion chooses among three gated variants.')
    return pt.float_env('tab:tuned', cap, '\n'.join(lines) + '\n', wide=True)
V5.mkdir(parents=True, exist_ok=True)
(V5 / 'paper1_tuned.tex').write_text(tuned_tex())
print(f'\nwrote {V5 / "paper1_tuned.tex"}')

# ---------------------------------------------------------------- independent check
print('\n=== Independent re-computation of two randomly chosen cells (raw pandas on the results file, not the accessor above) ===')
S = lambda m, sc, sp: raw[(raw.dataset == 'legacy') & (raw.model == m) & (raw.scheme == sc) & (raw.split == sp)].sort_values('seed')
pool = list(res)
for key in random.sample(pool, 2):
    rule, m, (sc, sp) = key
    if rule == 'T2': expr = "(lambda a, b: ((a.roc_auc.to_numpy() - b.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.roc_auc, b.roc_auc).pvalue, len(a)))(S(m + '_tuned', sc, sp), S(m, sc, sp))"
    elif rule == 'T3': expr = "(lambda a, b: ((a.roc_auc.to_numpy() - b.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.roc_auc, b.roc_auc).pvalue, len(a)))(S('gatgcn_oh_gated_tuned', sc, sp), S('lgbm_tuned', sc, sp))"
    else: expr = "(lambda a: ((a.abl_zero_gnn_roc_auc.to_numpy() - a.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.abl_zero_gnn_roc_auc, a.roc_auc).pvalue, len(a)))(S('gatgcn_oh_gated_tuned', sc, sp))"
    ind = eval(expr)
    print(f'{rule} {m or ""} {short(sc, sp)}\n  one-liner: {expr}\n  independent: diff {ind[0]:+.6f}  p={ind[1]:.6f}  n={ind[2]}\n  script     : diff {res[key][0]:+.6f}  p={res[key][1]:.6f}'
          f'   -> {"MATCH" if abs(ind[0] - res[key][0]) < 1e-9 and abs(ind[1] - res[key][1]) < 1e-9 else "MISMATCH"}')

print('\n=== RULE LINES ===')
print('\n'.join(rules))
