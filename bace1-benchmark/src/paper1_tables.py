"""Paper 1 tables, generated from results/results.jsonl and nothing else.

Every number in the emitted .tex is read through `seed_values` (one accessor, per-seed
vector for a (dataset, scheme, split, model, metric) cell); means, s.d. (ddof=1), margins
and paired t-tests (scipy ttest_rel across shared seeds, as in tables.py) are derived from
that. Nothing is typed by hand. The outcome gates at the bottom are fixed in advance
(PAPER1_PROMPTS.md, Prompt A); if one fails, the script writes PAPER1_TABLES_STOP.md,
leaves the .tex unwritten, and exits 1. A gate is never adjusted to pass.

Models: the paper's GNN branch is the GAT-GCN encoder on one-hot atom features
(`gatgcn_oh_*`, shown as "GNN only / Concat fusion / Gated fusion"); the earlier GINE
encoder (`gnn_only / concat_fusion / gated_fusion`) is shown as extra "GINE" rows. The raw-feature
GAT-GCN variants (`gatgcn_only/concat/gated`) are a reference run and are not tabulated.
A GAT-GCN cell missing from results.jsonl (rebuilt set, while the optional runs finish) is
printed as "--" and listed in the check report; the legacy cells that feed T-A to T-C and T-E are required.

Gate history: the Prompt A gates (GINE-based, 360 rows) are kept below as GINE regression checks.
The GAT-GCN gates were agreed with the user on 2026-10-28 after the GAT-GCN runs, from
GATGCN_RESULTS.md; they check that the code reads the right columns, not the science.

v5 (ten seeds on Set A): the number of seeds per Set A cell is a variable (K['legacy'], read from the data; Set B stays at 5), and
`--max-seed N` reads only seeds 0..N. G1 (regression): `--results <10-seed file> --max-seed 4 --regress revised_v4/paper1_tables.tex`
must reproduce the v4 table file byte for byte (same columns read). G2: row counts are the formula models x settings x seeds, printed.
G3: identical test-set n per seed across models. The 5-seed numeric range gates below are ranges around seeds 0-4 and run only when
K['legacy'] == 5; they are not applied at ten seeds and no replacement ranges are derived from the new results. Rows of *_tuned models
(v5 tuning) are not tabulated here.

v5 J0 (additive; nothing above changes unless the new options are given): `--extra FILE` concatenates the rows of FILE (the post hoc file) to the results,
and `--within` prints (and writes V5_WITHIN_COUNTS.txt) the rule-F within-0.01-of-LightGBM counts of the Stage D and post hoc variants;
`--j0` emits five more tables (paper1_tunedabl, paper1_tuned_diag, paper1_stageD, paper1_posthoc, paper1_spaces .tex) plus PAPER1_J0_CHECK.txt into
--out, from the Stage D snapshot + post hoc file; the main tables and PAPER1_TABLES_CHECK.txt are not rewritten in that mode. A failed gate writes
V5_J0_STOP.md next to --out (bace1_earlier_draft/) and exits 1.

v5 Stage E (additive; nothing above changes unless the option is given): `--stage-e --results results/frozen/results_v5_stageE.jsonl --out DIR` emits paper1_stageE.tex
(rules E1, E2 of PAPER1_V5_STAGE_E_RULES.md: per cell and setting, fused model, its own encoder, difference and p, zero-graph change and p, within-0.01-of-LightGBM flag)
and PAPER1_STAGE_E_CHECK.txt (MANIFEST hash, row integrity, the 16 E1 and 16 E2 cells against the printed `review_round.py --only E` output, two cells recomputed in raw pandas).
A failed gate writes V5_STAGE_E_STOP.md next to the draft and exits 1.

Run:  python src/paper1_tables.py   [--results FILE] [--out DIR] [--max-seed N] [--regress FILE] [--extra FILE] [--j0 | --within | --stage-e]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
# `--results FILE` selects another results file; v4 was generated from results/results_v4_5seed.jsonl (5 seeds, frozen).
RESULTS = (Path(sys.argv[sys.argv.index('--results') + 1]).resolve() if '--results' in sys.argv
           else ROOT / 'results' / 'results.jsonl')
# Output directory: `--out DIR` (default ROOT/paper_tables). Paper 1 v3 was generated into
# bace1_earlier_draft/revised/ and is frozen; later versions pass their own --out.
OUT = Path(sys.argv[sys.argv.index('--out') + 1]).resolve() if '--out' in sys.argv else ROOT / 'paper_tables'
# `--max-seed N`: use seeds 0..N only (regression against the five-seed v4 tables); `--regress FILE`: G1, the emitted paper1_tables.tex must equal FILE byte for byte.
MAX_SEED = int(sys.argv[sys.argv.index('--max-seed') + 1]) if '--max-seed' in sys.argv else None
REGRESS = Path(sys.argv[sys.argv.index('--regress') + 1]).resolve() if '--regress' in sys.argv else None
# v5 J0: `--extra FILE` adds rows (post hoc file); `--j0` selects the J0 emission mode (see main_j0).
EXTRA = Path(sys.argv[sys.argv.index('--extra') + 1]).resolve() if '--extra' in sys.argv else None
J0 = '--j0' in sys.argv
WITHIN = '--within' in sys.argv
STAGE_E = '--stage-e' in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
TEX = OUT / 'paper1_tables.tex'
CHECK = OUT / 'PAPER1_TABLES_CHECK.txt'
STOP = OUT / 'PAPER1_TABLES_STOP.md'

SEEDS_B = 5                    # Set B (rebuilt) cells keep five seeds
K = {'legacy': 5, 'rebuilt': SEEDS_B}   # seeds per cell, by dataset; K['legacy'] is read from the data in set_k()
N_TUNED_EXCLUDED = 0
EPS = 1e-9

SCHEME_TAG = {'intermediate_as_inactive': 'fold', 'drop_intermediate': 'drop'}
FOLD, DROP = 'intermediate_as_inactive', 'drop_intermediate'
ORIGINAL = ['majority', 'lgbm', 'rf', 'svm', 'chemprop', 'gnn_only', 'chemberta_only',
            'concat_fusion', 'gated_fusion']
GATGCN = ['gatgcn_oh_only', 'gatgcn_oh_concat', 'gatgcn_oh_gated']
GROUPS = [['majority'],
          ['lgbm', 'rf', 'svm', 'chemprop'],
          ['chemberta_only'] + GATGCN,
          ['gnn_only', 'concat_fusion', 'gated_fusion']]
MODELS = [m for g in GROUPS for m in g]
PERF_GROUPS = GROUPS[:3] + [['gated_fusion']]
NAMES = {'majority': 'Majority', 'lgbm': 'LightGBM', 'rf': 'RF', 'svm': 'SVM',
         'chemprop': 'Chemprop', 'chemberta_only': 'ChemBERTa only',
         'gatgcn_oh_only': 'GNN only', 'gatgcn_oh_concat': 'Concat fusion',
         'gatgcn_oh_gated': 'Gated fusion',
         'gnn_only': 'GINE only', 'concat_fusion': 'GINE concat', 'gated_fusion': 'GINE gated'}
GATED = {'gated_fusion', 'gatgcn_oh_gated', 'gatgcn_gated', 'gatgcn_oh_gated_ablate',
         'gatgcn_oh_gated_diag', 'gatgcn_oh_gated_norm',
         'gatgcn_oh_gated_aux', 'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd'}
METRICS = [('accuracy', 'Acc.'), ('bal_acc', 'Bal.\\ acc.'), ('roc_auc', 'ROC-AUC'), ('mcc', 'MCC')]
ABLATION = [('gatgcn_oh_gated', 'gatgcn_oh_only'), ('gatgcn_oh_gated', 'gatgcn_oh_concat'), ('gatgcn_oh_concat', 'chemberta_only'),
            ('gatgcn_oh_gated', 'chemberta_only'), ('gatgcn_oh_gated', 'lgbm'),
            ('gatgcn_oh_gated', 'svm'), ('gatgcn_oh_gated', 'gated_fusion')]
ALL_SETTINGS = [(d, sc, sp) for d in ('legacy', 'rebuilt') for sc in (DROP, FOLD)
                for sp in ('random', 'scaffold')]
GATE_SETTINGS = ALL_SETTINGS
LEGACY_SETTINGS = [s for s in ALL_SETTINGS if s[0] == 'legacy']


# ---- data access: the only place numbers leave the dataframe -----------------------------

ALL_ROWS = None                  # every row read (tuned rows and --extra rows included), set by load(); used by the J0 tables only


def load():
    global N_TUNED_EXCLUDED, ALL_ROWS
    df = pd.read_json(RESULTS, lines=True)
    if EXTRA is not None:
        df = pd.concat([df, pd.read_json(EXTRA, lines=True)], ignore_index=True)
    if 'dataset' not in df:
        df['dataset'] = np.nan
    df['dataset'] = df['dataset'].fillna('legacy').replace({'': 'legacy'})
    ALL_ROWS = df
    tuned = df.model.str.endswith('_tuned')       # v5 tuning rows: analysed by src/tune_analysis.py, not tabulated here
    N_TUNED_EXCLUDED = int(tuned.sum())
    df = df[~tuned]
    if MAX_SEED is not None:
        df = df[df.seed <= MAX_SEED]
    return df


def set_k(df):
    """Seeds per Set A cell = highest seed of the required legacy models + 1 (completeness is checked in preflight)."""
    leg = df[(df.dataset == 'legacy') & df.model.isin(ORIGINAL + GATGCN)]
    K['legacy'] = int(leg.seed.max()) + 1


def seeds_txt():
    ka, kb = K['legacy'], K['rebuilt']
    return f'{ka} seeds' if ka == kb else f'{ka} seeds on Set A and {kb} on Set B'


def part_k(df, models):
    """Distinct seeds behind a part whose models may have fewer seeds than the main tables (optional blocks)."""
    return df[df.model.isin(models) & (df.dataset == 'legacy')].seed.nunique()


def seed_values(df, dataset, scheme, split, model, metric, seeds=None):
    sub = df[(df.dataset == dataset) & (df.scheme == scheme)
             & (df.split == split) & (df.model == model)]
    if seeds is not None:
        sub = sub[sub.seed.isin(list(seeds))]
    return pd.Series(sub[metric].to_numpy(float), index=sub.seed.to_numpy()).sort_index()


def complete(df, setting, model, k=None):
    k = K[setting[0]] if k is None else k
    return seed_values(df, *setting, model, 'accuracy').index.tolist() == list(range(k))


def mean_sd(v):
    return float(v.mean()), float(v.std(ddof=1))


def margin(df, setting, model):
    a = seed_values(df, *setting, model, 'accuracy')
    b = seed_values(df, *setting, 'majority', 'accuracy')
    assert a.index.equals(b.index)
    return a - b


def paired(a, b):
    """First minus second, paired by seed: (mean difference, two-sided p)."""
    assert a.index.equals(b.index)
    return float((a - b).mean()), float(stats.ttest_rel(a.to_numpy(), b.to_numpy()).pvalue)


# ---- report ------------------------------------------------------------------------------

class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def note(self, s):
        self.lines.append(s)

    def check(self, name, ok, detail):
        self.failed += (not ok)
        self.lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    def in_range(self, name, x, lo, hi, nd=4):
        self.check(name, lo - EPS <= x <= hi + EPS, f"{x:.{nd}f} in [{lo}, {hi}]")

    def text(self):
        status = 'ALL GATES PASSED' if not self.failed else f'{self.failed} CHECK(S) FAILED'
        return '\n'.join(self.lines + ['', status]) + '\n'


def preflight(df, rep):
    rep.note(f'results file: {RESULTS}')
    ka, kb = K['legacy'], K['rebuilt']
    if MAX_SEED is not None:
        rep.note(f'[NOTE] --max-seed {MAX_SEED}: only seeds 0..{MAX_SEED} are read')
    rep.note(f'[NOTE] seeds per cell: Set A {ka} (0..{ka - 1}), Set B {kb}; {N_TUNED_EXCLUDED} rows of *_tuned models excluded (src/tune_analysis.py)')
    # G2: row counts equal the formula models x settings x seeds.
    exp = len(ORIGINAL) * (4 * ka + 4 * kb)
    orig = df[df.model.isin(ORIGINAL)]
    rep.check('[G2] original-model row count', len(orig) == exp,
              f'{len(orig)} rows (expected {len(ORIGINAL)} models x (4 Set A settings x {ka} seeds + 4 Set B settings x {kb}) = {exp})')
    gl = df[df.model.isin(GATGCN) & (df.dataset == 'legacy')]
    rep.check('[G2] gatgcn_oh legacy row count', len(gl) == len(GATGCN) * 4 * ka,
              f'{len(gl)} rows (expected {len(GATGCN)} models x 4 settings x {ka} seeds = {len(GATGCN) * 4 * ka})')
    # Optional blocks (branch ablation, diagnostic, remedies) may have fewer seeds than the main tables: k is read from the data,
    # every cell must hold exactly seeds 0..k-1, and the caption of the part says k.
    for m in ('gatgcn_oh_gated_ablate', 'gatgcn_oh_gated_diag', 'gatgcn_oh_gated_norm',
              'gatgcn_oh_gated_aux', 'gatgcn_oh_gated_mdrop', 'gatgcn_oh_gated_auxmd'):
        d = df[(df.model == m) & (df.dataset == 'legacy')]
        k = d.seed.nunique()
        cells_ok = all(sorted(g_.seed) == list(range(k)) for _, g_ in d.groupby(['scheme', 'split'])) and d.groupby(['scheme', 'split']).ngroups == 4
        rep.check(f'[G2] {m} rows (legacy, 4 settings x {k} seeds)', k > 0 and len(d) == 4 * k and cells_ok,
                  f'{len(d)} rows (expected 4 x {k} = {4 * k})')
    for m in ['lgbm_ecfp', 'lgbm_desc', 'lgbm_size', 'lgbm_f25', 'lgbm_f50', 'lgbm_f75']:
        n = len(df[(df.model == m) & (df.dataset == 'legacy')])
        rep.check(f'[G2] {m} rows (legacy, 4 settings x {ka} seeds)', n == 4 * ka, f'{n} rows (expected {4 * ka})')
    tr = df[df.model.isin(['lgbm_tr', 'rf_tr', 'svm_tr']) & (df.dataset == 'legacy')]
    rep.check(f'[G2] train-only baseline rows (legacy, 3 models x 4 settings x {ka} seeds)', len(tr) == 12 * ka, f'{len(tr)} rows (expected {12 * ka})')
    g = df.groupby(['dataset', 'scheme', 'split', 'model']).seed.agg(['count', 'nunique'])
    req = g[g.index.get_level_values('model').isin(ORIGINAL + GATGCN)]
    want = req.index.get_level_values('dataset').map(K).to_numpy()
    bad = req[(req['count'].to_numpy() != want) | (req['nunique'].to_numpy() != want)]
    rep.check('[G2] distinct seeds per (dataset, scheme, split, model): Set A / Set B as above', bad.empty,
              f'{len(req)} cells, {len(bad)} off-spec')
    missing = [(s, m) for s in ALL_SETTINGS for m in ORIGINAL + GATGCN if not complete(df, s, m)]
    legacy_missing = [x for x in missing if x[0][0] == 'legacy']
    rep.check('no required cell missing (legacy, all models; rebuilt, original models)',
              not legacy_missing and all(m in GATGCN for _, m in missing), f'{len(legacy_missing)} legacy gaps')
    for s, m in missing:
        rep.note(f'[NOTE] missing cell, printed as "--": {m} {s}')
    rep.check('dataset labels', set(df.dataset) == {'legacy', 'rebuilt'}, str(sorted(set(df.dataset))))
    has_gate = df[['gate_gnn', 'gate_bert']].notna().all(axis=1)
    is_gated = df.model.isin(GATED)
    rep.check('gate columns present exactly on gated rows',
              bool((has_gate == is_gated).all()), f'{int(is_gated.sum())} gated rows')
    rep.note(f'[NOTE] {len(df)} rows in total; raw-feature gatgcn rows '
             f'({int(df.model.isin(["gatgcn_only", "gatgcn_concat", "gatgcn_gated"]).sum())}) are not tabulated')
    return rep.failed == 0


# ---- formatting --------------------------------------------------------------------------

def pm(m, s, nd=3):
    return f'{m:.{nd}f}$\\pm${s:.{nd}f}'


def signed(x, nd=3):
    return f'${0.0:.{nd}f}$' if round(x, nd) == 0 else f'${x:+.{nd}f}$'


def pval(p):
    return '$<$0.001' if p < 0.0005 else f'{p:.3f}'


def n_test(df, setting):
    d, sc, sp = setting
    n = df[(df.dataset == d) & (df.scheme == sc) & (df.split == sp)].n
    lo, hi = int(n.min()), int(n.max())
    f = lambda k: f'{k:,}'.replace(',', '{,}')
    return f'${f(lo)}$' if lo == hi else f'${f(lo)}$--${f(hi)}$'


def float_env(label, caption, tabular, wide=False):
    """Column-width float with \\resizebox{\\columnwidth}; wide=True gives a full-width table*
    (shrunk only if wider than \\textwidth), for tables that would drop below ~5.5 pt in a column."""
    env, box = ('table*', '\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi') if wide \
        else ('table', '\\columnwidth')
    pos = 't' if wide else 'tbp'        # wide floats only at page tops, so text can fill below them
    return (f'\\begin{{{env}}}[{pos}]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}\n'
            f'\\caption{{{caption}}}\\label{{{label}}}\n'
            f'\\resizebox{{{box}}}{{!}}{{%\n{tabular}}}\n\\end{{{env}}}\n')


# v5 caption wording (`--v5-captions`); the default keeps the v4 wording byte for byte, which the G1 regression against revised_v4 requires.
GNN_NOTE = ('GNN rows use the GAT-GCN encoder on one-hot atom features; GINE gated is the same fusion model '
            + ('with a GINE encoder that uses bond features.' if '--v5-captions' in sys.argv else 'with an earlier GINE encoder.'))


# ---- tables ------------------------------------------------------------------------------

def perf_table(df, setting, label, caption_head, note=''):
    d, sc, sp = setting
    k = df[(df.dataset == d) & (df.scheme == sc) & (df.split == sp)].seed.nunique()
    blocks = []
    for grp in PERF_GROUPS:
        rows = []
        for m in grp:
            cells = [pm(*mean_sd(seed_values(df, *setting, m, key))) for key, _ in METRICS]
            cells.append(pm(*mean_sd(margin(df, setting, m))))
            rows.append(f'{NAMES[m]} & ' + ' & '.join(cells) + ' \\\\')
        blocks.append('\n'.join(rows))
    head = 'Model & ' + ' & '.join(h for _, h in METRICS) + ' & $\\Delta$ vs majority \\\\'
    body = ('\\begin{tabular}{lccccc}\n\\toprule\n' + head + '\n\\midrule\n'
            + '\n\\midrule\n'.join(blocks) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = (f'{caption_head} Set A (7,459 compounds), test $n$ = {n_test(df, setting)}. Mean $\\pm$ s.d. over {k} seeds; '
           'deep models selected on a validation split. ROC-AUC is computed from predicted probabilities. '
           '$\\Delta$ vs majority is accuracy minus majority-class accuracy, paired by seed. ' + note)
    return float_env(label, cap, body)


def holm(ps):
    """Holm step-down adjusted p-values (same order as input)."""
    n = len(ps); order = sorted(range(n), key=lambda i: ps[i]); adj = [0.0] * n; run = 0.0
    for r, i in enumerate(order):
        run = max(run, (n - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


ABL_METRICS = (('accuracy', 'Acc.'), ('bal_acc', 'Bal.\\ acc.'), ('roc_auc', 'ROC-AUC'))


def ablation_table(df, settings, label):
    k = K['legacy']
    nm = len(ABL_METRICS)
    cols = ' & '.join('$\\Delta$ & $p$' for _ in range(nm * len(settings)))
    rows, allp = [], []
    for a, b in ABLATION:
        cells = []
        for setting in settings:
            for key, _ in ABL_METRICS:
                dm, p = paired(seed_values(df, *setting, a, key), seed_values(df, *setting, b, key))
                cells += [signed(dm), pval(p)]
                allp.append(p)
        rows.append(f'{NAMES[a]} $-$ {NAMES[b]} & ' + ' & '.join(cells) + ' \\\\')
    adj = holm(allp)
    n_unadj, n_holm = sum(p < 0.05 for p in allp), sum(p < 0.05 for p in adj)
    span = 2 * nm
    mets = ' & '.join(f'\\multicolumn{{2}}{{c}}{{{h}}}' for _ in settings for _, h in ABL_METRICS)
    head = ('\\toprule\n & \\multicolumn{%d}{c}{Random split, fold} '
            '& \\multicolumn{%d}{c}{Scaffold split, drop} \\\\\n' % (span, span)
            + f'\\cmidrule(lr){{2-{1 + span}}}\\cmidrule(lr){{{2 + span}-{1 + 2 * span}}}\n'
            + ' & ' + mets + ' \\\\\n'
            + ''.join(f'\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}' for j in range(nm * len(settings))) + '\n'
            + 'Comparison & ' + cols + ' \\\\\n\\midrule\n')
    body = ('\\begin{tabular}{l' + 'c' * (2 * nm * len(settings)) + '}\n' + head + '\n'.join(rows)
            + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Ablation and baseline comparisons, Set A. $\\Delta$ is the mean paired difference '
           '(first minus second); $p$ is a two-sided paired $t$-test across the '
           f'{k} seeds, unadjusted. Of the {len(allp)} tests, {n_unadj} have $p<0.05$ unadjusted and '
           f'{n_holm} after Holm correction over all {len(allp)}.')
    return float_env(label, cap, body, wide=True)


SENS_GROUPS = [['lgbm', 'svm', 'chemprop'], ['chemberta_only'] + GATGCN, ['gated_fusion']]


def sensitivity_table(df, label):
    cfg = [('legacy', DROP), ('legacy', FOLD), ('rebuilt', DROP), ('rebuilt', FOLD)]
    panels = []
    for key, title in (('bal_acc', 'Balanced accuracy'), ('roc_auc', 'ROC-AUC')):
        rows = [f'\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\']
        for gi, grp in enumerate(SENS_GROUPS):
            if gi:
                rows.append('\\cmidrule{1-9}')
            for m in grp:
                ms = [mean_sd(seed_values(df, d, sc, 'scaffold', m, key))
                      if complete(df, (d, sc, 'scaffold'), m) else None for d, sc in cfg]
                mu = [x[0] if x else None for x in ms]
                pairs = [(1, 0), (3, 2), (2, 0), (3, 1)]    # fold-drop legacy/rebuilt; rebuilt-legacy drop/fold
                deltas = [signed(mu[i] - mu[j]) if mu[i] is not None and mu[j] is not None else '--'
                          for i, j in pairs]
                rows.append(f'{NAMES[m]} & ' + ' & '.join(pm(*x) if x else '--' for x in ms) + ' & '
                            + ' & '.join(deltas) + ' \\\\')
        panels.append('\n'.join(rows))
    head = ('\\toprule\n & \\multicolumn{2}{c}{Set A} & \\multicolumn{2}{c}{Set B}'
            ' & \\multicolumn{2}{c}{$\\Delta$ fold $-$ drop} & \\multicolumn{2}{c}{$\\Delta$ B $-$ A} \\\\\n'
            '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n'
            'Model & drop & fold & drop & fold & A & B & drop & fold \\\\\n\\midrule\n')
    body = ('\\begin{tabular}{lcccccccc}\n' + head + '\n\\midrule\n'.join(panels)
            + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Label-scheme and dataset sensitivity, scaffold split. drop: intermediate compounds removed; '
           f'fold: intermediates relabelled inactive. Mean $\\pm$ s.d. over {seeds_txt()}. '
           '$\\Delta$ columns are differences of the seed means.')
    return float_env(label, cap, body, wide=True)


def gate_stats(df, setting, model):
    g = {key: seed_values(df, *setting, model, key) for key in ('gate_gnn', 'gate_bert')}
    return g['gate_gnn'], g['gate_bert']


def gate_table(df, label):
    rows = []
    for setting in GATE_SETTINGS:
        d, sc, sp = setting
        cells = []
        for m in ('gatgcn_oh_gated', 'gated_fusion'):
            if not complete(df, setting, m):
                cells += ['--'] * 3
                continue
            gg, gb = gate_stats(df, setting, m)
            mg, mb = float(gg.mean()), float(gb.mean())
            cells += [pm(*mean_sd(gg)), pm(*mean_sd(gb)), f'{mb / mg:.2f}']
        rows.append(f"{'Set A' if d == 'legacy' else 'Set B'}, {SCHEME_TAG[sc]}, {sp} & " + ' & '.join(cells) + ' \\\\')
    head = ('\\toprule\n & \\multicolumn{3}{c}{GAT-GCN gated} & \\multicolumn{3}{c}{GINE gated} \\\\\n'
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n'
            'Setting & $\\bar g_{\\mathrm{GNN}}$ & $\\bar g_{\\mathrm{BERT}}$ & BERT/GNN'
            ' & $\\bar g_{\\mathrm{GNN}}$ & $\\bar g_{\\mathrm{BERT}}$ & BERT/GNN \\\\\n\\midrule\n')
    body = ('\\begin{tabular}{lcccccc}\n' + head + '\n'.join(rows[:4]) + '\n\\midrule\n'
            + '\n'.join(rows[4:]) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Mean learned gate of the gated fusion models: $\\bar g_{\\mathrm{GNN}}$ over the 64 graph dimensions, '
           '$\\bar g_{\\mathrm{BERT}}$ over the 768 ChemBERTa dimensions (mean $\\pm$ s.d. over '
           f'{seeds_txt()}). BERT/GNN = ratio of the two per-dimension means.')
    return float_env(label, cap, body)


def grid_table(df, label):
    """Set A, all four split x label-scheme cells (supplementary; not \\input in the paper)."""
    cfg = [(sp, sc) for sp in ('random', 'scaffold') for sc in (DROP, FOLD)]
    rows = []
    for key, title in (('bal_acc', 'Balanced accuracy'), ('roc_auc', 'ROC-AUC'), ('mcc', 'MCC'), ('pr_auc', 'PR-AUC (active class)')):
        rows.append(f'\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\')
        for gi, grp in enumerate(SENS_GROUPS):
            if gi:
                rows.append('\\cmidrule{1-5}')
            for m in grp:
                cells = [pm(*mean_sd(seed_values(df, 'legacy', sc, sp, m, key))) for sp, sc in cfg]
                rows.append(f'{NAMES[m]} & ' + ' & '.join(cells) + ' \\\\')
        rows.append('\\midrule' if key != 'pr_auc' else '')
    body = ('\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Random split} & '
            '\\multicolumn{2}{c}{Scaffold split} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n'
            'Model & drop & fold & drop & fold \\\\\n\\midrule\n' + '\n'.join(rows)
            + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Set A, all four split and label-scheme combinations (drop: intermediates removed; fold: relabelled '
           f'inactive). Mean $\\pm$ s.d. over {K["legacy"]} seeds.')
    return float_env(label, cap, body)


SET_A_CELLS = [(FOLD, 'random'), (FOLD, 'scaffold'), (DROP, 'random'), (DROP, 'scaffold')]
CELL_HEAD = ('\\toprule\n & \\multicolumn{{{n}}}{{c}}{{Random split, fold}} & \\multicolumn{{{n}}}{{c}}{{Scaffold split, fold}}'
             ' & \\multicolumn{{{n}}}{{c}}{{Random split, drop}} & \\multicolumn{{{n}}}{{c}}{{Scaffold split, drop}} \\\\\n')


def branch_table(df, label):
    """Branch ablation of the retrained gated model (rows gatgcn_oh_gated_ablate), Set A."""
    ab = df[(df.model == 'gatgcn_oh_gated_ablate') & (df.dataset == 'legacy')]
    mx = max(float((ab[f'abl_{m}_gnn_roc_auc'] - ab.roc_auc).abs().max()) for m in ('zero', 'mean'))
    pub = df[(df.model == 'gatgcn_oh_gated') & (df.dataset == 'legacy')]
    mg = ab.merge(pub, on=['scheme', 'split', 'seed'], suffixes=('', '_pub'))
    dmax, dmean = float((mg.roc_auc - mg.roc_auc_pub).abs().max()), float((mg.roc_auc - mg.roc_auc_pub).abs().mean())
    rows = []
    for key, title in (('roc_auc', 'ROC-AUC'), ('bal_acc', 'Balanced accuracy')):
        rows.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\')
        for sc, sp in SET_A_CELLS:
            g = ab[(ab.scheme == sc) & (ab.split == sp)]
            cols = [key] + [f'abl_{m}_{b}_{key}' for b, m in (('gnn', 'zero'), ('gnn', 'mean'), ('bert', 'zero'), ('bert', 'mean'))]
            co = pm(*mean_sd(seed_values(df, 'legacy', sc, sp, 'chemberta_only', key, seeds=g.seed)))
            rows.append(f'{sp.capitalize()}, {SCHEME_TAG[sc]} & ' + ' & '.join(pm(*mean_sd(g[c])) for c in cols) + f' & {co} \\\\')
    body = ('\\begin{tabular}{lcccccc}\n\\toprule\n & Full & $-$graph (zero) & $-$graph (mean) '
            '& $-$ChemBERTa (zero) & $-$ChemBERTa (mean) & ChemBERTa only \\\\\n\\midrule\n' + '\n\\midrule\n'.join(
                ['\n'.join(rows[:5]), '\n'.join(rows[5:])]) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = (f'Branch ablation of the gated GAT-GCN model on Set A (test set; mean $\\pm$ s.d. over {part_k(df, ["gatgcn_oh_gated_ablate"])} seeds). The model is '
           'retrained under the same protocol and re-scored at the selected checkpoint with the graph vector or the '
           'ChemBERTa vector replaced, before the gate, by zeros or by its mean over the validation set. Removing the '
           f'graph vector changes ROC-AUC by at most {mx:.4f} in any run. ChemBERTa only is the separately trained model of the main tables. '
           f'Full-model scores differ slightly from the main tables because this is a separate training run (GPU kernels are not '
           f'bit-deterministic): per-seed ROC-AUC differs by {dmean:.4f} on average and at most {dmax:.3f}.')
    return float_env(label, cap, body, wide=True)


def diag_table(df, label):
    """Graph-branch diagnostic (rows gatgcn_oh_gated_diag and gatgcn_oh_gated_norm), Set A."""
    rows = []
    for sc, sp in SET_A_CELLS:
        for m, name in (('gatgcn_oh_gated_diag', 'ReLU readout'), ('gatgcn_oh_gated_norm', 'LayerNorm')):
            g = df[(df.model == m) & (df.dataset == 'legacy') & (df.scheme == sc) & (df.split == sp)]
            dz = g.abl_zero_gnn_roc_auc - g.roc_auc
            share = 100 * (g.diag_contrib_gnn / g.diag_contrib_bert)
            first = f'{sp.capitalize()}, {SCHEME_TAG[sc]}' if m.endswith('diag') else ''
            rows.append(f'{first} & {name} & {pm(*mean_sd(g.roc_auc))} & {g.diag_gnn_zero_frac.mean():.2f} & '
                        f'{g.diag_gnn_dead_units.mean():.2f} & {g.diag_gnn_norm.mean():.2f} & {g.diag_bert_norm.mean():.1f} & '
                        f'{share.mean():.1f}\\% & {(dz.mean() if abs(dz.mean()) >= 5e-5 else 0.0):+.4f} \\\\')
    body = ('\\begin{tabular}{llccccccc}\n\\toprule\nSetting & Graph readout & ROC-AUC & Zero frac. & Dead units & '
            '$\\lVert$graph$\\rVert$ & $\\lVert$ChemBERTa$\\rVert$ & Input share & $\\Delta$AUC, graph zeroed \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join('\n'.join(rows[i:i + 2]) for i in range(0, len(rows), 2)) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = (f'Graph-branch diagnostic of the gated GAT-GCN model on Set A (test set, selected checkpoint; mean over {part_k(df, ["gatgcn_oh_gated_diag", "gatgcn_oh_gated_norm"])} seeds). '
           'ReLU readout is the model of the main tables; LayerNorm applies layer normalisation to each branch vector and '
           'removes the terminal ReLU of the graph projection. Zero frac. is the share of graph-vector entries that are exactly '
           'zero and dead units the share of the 64 graph units that are zero for every test molecule; the norms are mean '
           'L2 norms of the branch vectors; input share is the norm of the graph branch\'s contribution to the first '
           'classifier layer as a percentage of the ChemBERTa branch\'s; $\\Delta$AUC is the change in test ROC-AUC when the graph '
           'vector is replaced by zeros. Each variant is a separate training run.')
    return float_env(label, cap, body, wide=True)


def checks_table(df, label):
    """Feature-family ablation and learning curve of the LightGBM baseline (rows lgbm_*), Set A, test ROC-AUC."""
    def row(name, m):
        return f'{name} & ' + ' & '.join(pm(*mean_sd(seed_values(df, 'legacy', sc, sp, m, 'roc_auc')))
                                         for sc, sp in SET_A_CELLS) + ' \\\\'
    fam = [('ECFP4 bits only', 'lgbm_ecfp'), ('RDKit descriptors only', 'lgbm_desc'), ('Ten bulk properties only', 'lgbm_size'),
           ('ECFP4 + descriptors (LightGBM of the main tables)', 'lgbm'), ('Gated fusion', 'gatgcn_oh_gated')]
    lc = [('25\\%', 'lgbm_f25'), ('50\\%', 'lgbm_f50'), ('75\\%', 'lgbm_f75'), ('100\\% (main tables)', 'lgbm')]
    body = ('\\begin{tabular}{lcccc}\n' + CELL_HEAD.format(n=1) + '\\midrule\n\\multicolumn{5}{l}{\\emph{Feature families (LightGBM)}} \\\\\n'
            + '\n'.join(row(n, m) for n, m in fam) + '\n\\midrule\n'
            '\\multicolumn{5}{l}{\\emph{Share of the fit set used (LightGBM)}} \\\\\n'
            + '\n'.join(row(n, m) for n, m in lc) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = (f'Feature families and learning curve of the LightGBM baseline on Set A (test ROC-AUC; mean $\\pm$ s.d. over {K["legacy"]} seeds). '
           'Same settings as the main LightGBM (600 trees). The ten bulk properties are molecular weight, heavy-atom count, '
           'Crippen logP, topological polar surface area, hydrogen-bond donors and acceptors, rotatable bonds, ring count, '
           'aromatic rings and the fraction of sp$^3$ carbons. In the learning curve a random fraction of the 80\\% '
           'fit set (training plus validation) is used and the test set is unchanged. Gated fusion is shown for reference.')
    return float_env(label, cap, body, wide=True)


def remedy_table(df, label):
    """Graph-branch remedies (rows gatgcn_oh_gated_{norm,aux,mdrop,auxmd}), Set A."""
    rows = []
    for sc, sp in SET_A_CELLS:
        for m, name in (('gatgcn_oh_gated_norm', 'LayerNorm only'), ('gatgcn_oh_gated_aux', '+ auxiliary graph loss'),
                        ('gatgcn_oh_gated_mdrop', '+ ChemBERTa dropout'), ('gatgcn_oh_gated_auxmd', '+ both')):
            g = df[(df.model == m) & (df.dataset == 'legacy') & (df.scheme == sc) & (df.split == sp)]
            dz, pz = paired(seed_values(df, 'legacy', sc, sp, m, 'abl_zero_gnn_roc_auc'), seed_values(df, 'legacy', sc, sp, m, 'roc_auc'))
            dc, pc = paired(seed_values(df, 'legacy', sc, sp, m, 'roc_auc'), seed_values(df, 'legacy', sc, sp, 'chemberta_only', 'roc_auc', seeds=g.seed))
            share = 100 * (g.diag_contrib_gnn / g.diag_contrib_bert)
            head = f'{g.aux_gnn_roc_auc.mean():.3f}' if g.get('aux_gnn_roc_auc') is not None and g.aux_gnn_roc_auc.notna().any() else '--'
            first = f'{sp.capitalize()}, {SCHEME_TAG[sc]}' if m.endswith('norm') else ''
            rows.append(f'{first} & {name} & {pm(*mean_sd(g.roc_auc))} & {(dz if abs(dz) >= 5e-5 else 0.0):+.4f} ({pval(pz)}) & '
                        f'{(dc if abs(dc) >= 5e-5 else 0.0):+.4f} ({pval(pc)}) & {share.mean():.1f}\\% & {head} \\\\')
    body = ('\\begin{tabular}{llccccc}\n\\toprule\nSetting & Variant & ROC-AUC & $\\Delta$AUC, graph zeroed ($p$) & '
            '$\\Delta$AUC vs ChemBERTa only ($p$) & Input share & Graph-head AUC \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join('\n'.join(rows[i:i + 4]) for i in range(0, len(rows), 4)) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = (f'Graph-branch remedies on Set A (test set, selected checkpoint; mean over {part_k(df, ["gatgcn_oh_gated_norm", "gatgcn_oh_gated_aux", "gatgcn_oh_gated_mdrop", "gatgcn_oh_gated_auxmd"])} seeds; each variant is a separate training run). '
           'All variants use layer normalisation of both branch vectors and no terminal ReLU in the graph projection (LayerNorm only is the '
           'second run of Appendix Table~\\ref{tab:p1-diag}). The auxiliary loss adds 0.5 times the cross-entropy of a linear classifier '
           'on the graph vector alone; ChemBERTa dropout zeroes the ChemBERTa vector of a training molecule with probability 0.3. '
           '$\\Delta$AUC is the change in test ROC-AUC when the graph vector is replaced by zeros, or against the separately trained '
           'ChemBERTa-only model; $p$ is from a paired $t$-test over seeds, unadjusted. Input share is as in Table~\\ref{tab:p1-diag}. '
           'Graph-head AUC is the test ROC-AUC of the auxiliary classifier alone.')
    return float_env(label, cap, body, wide=True)


def trainonly_table(df, label):
    """Descriptor baselines fitted on 80% (train+val, as in the main tables) vs the 70% train split only."""
    rows = []
    for key, title in (('roc_auc', 'ROC-AUC'), ('bal_acc', 'Balanced accuracy')):
        rows.append(f'\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\')
        for m, name in (('lgbm', 'LightGBM'), ('rf', 'RF'), ('svm', 'SVM')):
            cells = []
            for sc, sp in SET_A_CELLS:
                cells += [pm(*mean_sd(seed_values(df, 'legacy', sc, sp, m, key))),
                          pm(*mean_sd(seed_values(df, 'legacy', sc, sp, m + '_tr', key)))]
            rows.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
        cells = []
        for sc, sp in SET_A_CELLS:
            cells += ['--', pm(*mean_sd(seed_values(df, 'legacy', sc, sp, 'gatgcn_oh_gated', key)))]
        rows.append('Gated fusion (70\\%) & ' + ' & '.join(cells) + ' \\\\')
    head = (CELL_HEAD.format(n=2) + '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n'
            ' & 80\\% & 70\\% & 80\\% & 70\\% & 80\\% & 70\\% & 80\\% & 70\\% \\\\\n\\midrule\n')
    body = ('\\begin{tabular}{lcccccccc}\n' + head + '\n'.join(rows[:5]) + '\n\\midrule\n' + '\n'.join(rows[5:])
            + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Descriptor baselines fitted on 80\\% of the compounds (training plus validation, as in the main tables) '
           f'and on the 70\\% training split only, as the deep models, on Set A (mean $\\pm$ s.d. over {K["legacy"]} seeds).')
    return float_env(label, cap, body, wide=True)


# ---- v5 J0 tables: tuned ablation and diagnostic, Stage D, post hoc, search spaces ----------------
# Emitted only by main_j0 (--j0). Every number goes through seed_values / mean_sd / paired / holm / signed / pval above; nothing is typed by hand.

STAGE_D_MODELS = ['chemberta_desc', 'chemberta_ecfp', 'chemberta_only_f25', 'chemberta_only_f50', 'chemberta_only_f75',
                  'gatgcn_oh_gated_f25', 'gatgcn_oh_gated_f50', 'gatgcn_oh_gated_f75',
                  'chemberta_only_ck_mlm77', 'chemberta_only_ck_mtr77', 'chemberta_only_ck_pubchem10m']
POSTHOC_MODELS = ['post_ecfp_mlp', 'post_ecfp_mlp_long']
DRAFT = ROOT.parent / 'bace1_earlier_draft'       # cited inputs (V5_*.txt, V5_TUNING_RESULTS.md) are read from, and V5_J0_STOP.md is written to, this folder
TUNED_GATED = 'gatgcn_oh_gated_tuned'
SEEDS5, SEEDS10 = range(5), range(10)
T4_DELTA, T4_ALPHA, T4_MIN_SETTINGS = 0.005, 0.05, 2      # rule T4 (PAPER1_V5_PLAN.md section 3)
SETTING_LABEL = lambda sc, sp: f'{sp.capitalize()}, {SCHEME_TAG[sc]}'
TUNED_ABL = [('zero', 'gnn'), ('mean', 'gnn'), ('zero', 'bert'), ('mean', 'bert')]
DIAG_VARIANTS = ['gatgcn_oh_gated', 'gatgcn_oh_gated_norm', 'gatgcn_oh_gated_auxmd']
SEEDS_D = '5 seeds, unadjusted paired $t$-tests, default configuration, Set A'     # caption sentence required for the Stage D tables
VARIANT_TXT = {'gatgcn_oh_gated': 'ReLU readout (default)', 'gatgcn_oh_gated_norm': 'LayerNorm',
               'gatgcn_oh_gated_auxmd': 'LayerNorm with auxiliary graph loss and ChemBERTa dropout'}


def t4_meets(dz, pz):
    """Rule T4 for one setting: zeroing the graph vector lowers test ROC-AUC by at least 0.005 with p < 0.05.
    The one predicate behind the T4 count of both src/tune_analysis.py and the paper1_tunedabl table."""
    return dz <= -T4_DELTA and pz < T4_ALPHA


def t4_rule_line(hit, nseeds):
    return (f'RULE T4: zeroing the graph vector lowers ROC-AUC by >= {T4_DELTA} with p < {T4_ALPHA} in >= {T4_MIN_SETTINGS} of 4 settings ({hit}/4) -> '
            f'{"graph branch matters: yes" if hit >= T4_MIN_SETTINGS else "graph branch matters: no"}  [seeds used: {nseeds}]')


def vals(df, model, sc, sp, key='roc_auc', seeds=SEEDS5):
    """Per-seed vector of a Set A cell; the seeds must be exactly `seeds` (a missing seed is an error, never a shorter vector)."""
    s = seed_values(df, 'legacy', sc, sp, model, key, seeds=seeds)
    assert s.index.tolist() == list(seeds), (model, sc, sp, key, s.index.tolist())
    return s


def t4_rows(df):
    """[(setting, mean change when the graph vector is zeroed, p, meets T4)] for the tuned gated runs at ten seeds."""
    out = []
    for sc, sp in SET_A_CELLS:
        full = vals(df, TUNED_GATED, sc, sp, 'roc_auc', SEEDS10)
        dz, pz = paired(vals(df, TUNED_GATED, sc, sp, 'abl_zero_gnn_roc_auc', SEEDS10), full)
        out.append(((sc, sp), dz, pz, t4_meets(dz, pz)))
    return out


def tunedabl_table(df, label, cells):
    t4 = {s: m for s, _, _, m in t4_rows(df)}
    rows = []
    for sc, sp in SET_A_CELLS:
        full = vals(df, TUNED_GATED, sc, sp, 'roc_auc', SEEDS10)
        cs = [pm(*mean_sd(full))]
        for mode, br in TUNED_ABL:
            dm, p = paired(vals(df, TUNED_GATED, sc, sp, f'abl_{mode}_{br}_roc_auc', SEEDS10), full)
            cs.append(f'{signed(dm, 4)} ({pval(p)})'); cells[('tunedabl', sc, sp, mode, br)] = (dm, p, 'pair')
        cs.append('yes' if t4[(sc, sp)] else 'no')
        rows.append(f'{SETTING_LABEL(sc, sp)} & ' + ' & '.join(cs) + ' \\\\')
    n = sum(t4.values())
    body = ('\\begin{tabular}{lcccccc}\n\\toprule\n & Full & \\multicolumn{2}{c}{Graph vector} & \\multicolumn{2}{c}{ChemBERTa vector} & Rule T4 \\\\\n'
            '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nSetting & ROC-AUC & zeroed & mean & zeroed & mean & met \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Branch ablation of the validation-selected tuned gated configurations on Set A (test set; ten seeds, 0--9). Full is the mean $\\pm$ s.d. '
           'test ROC-AUC. The other cells are the change in test ROC-AUC (ablated minus full; negative means lower) when the graph or the ChemBERTa vector '
           'is replaced, before the gate, by zeros or by its mean over the validation set, with the two-sided paired $t$-test $p$ over the seeds in '
           'parentheses, unadjusted. Each run is one validation-selected configuration; the tuned model chooses among three gated variants. '
           f'Rule T4 (zeroing the graph vector lowers ROC-AUC by at least {T4_DELTA} with $p<{T4_ALPHA}$; the rule requires at least {T4_MIN_SETTINGS} of the four settings) '
           f'is met in {n} of 4 settings.')
    return float_env(label, cap, body, wide=True), n


def selected_variant_counts(df):
    """{(scheme, split): {variant: count}} of the validation-selected tuned gated configurations, read from the tuning logs
    (results/frozen/tune_logs_v5.tgz, selection by tune.select_best); cross-checked against the cfg column of the tuned rows."""
    import io, json, tarfile
    import tune
    cnt = {s: {} for s in SET_A_CELLS}
    with tarfile.open(ROOT / 'results' / 'frozen' / 'tune_logs_v5.tgz') as tf:
        for mem in tf.getmembers():
            name = Path(mem.name).name
            if not name.endswith('.jsonl') or name.split('_drop_')[0].split('_intermediate_as')[0] != 'gatgcn_oh_gated':
                continue
            sc = FOLD if '_intermediate_as_inactive_' in name else DROP
            sp = 'random' if '_random_' in name else 'scaffold'
            ok = {}
            for line in io.TextIOWrapper(tf.extractfile(mem)):
                if line.strip():
                    r = json.loads(line)
                    if r.get('status', 'ok') == 'ok':
                        ok[r['cfg_id']] = r
            v = json.loads(ok[tune.select_best(list(ok.values()))]['cfg'])['variant']
            cnt[(sc, sp)][v] = cnt[(sc, sp)].get(v, 0) + 1
    from_rows = {}
    t = df[df.model == TUNED_GATED]
    for sc, sp in SET_A_CELLS:
        c = t[(t.dataset == 'legacy') & (t.scheme == sc) & (t.split == sp)].cfg.map(lambda s: json.loads(s)['variant']).value_counts()
        from_rows[(sc, sp)] = {k: int(x) for k, x in c.items()}
    return cnt, from_rows


def tuned_diag_table(df, label, counts):
    rows = []
    for sc, sp in SET_A_CELLS:
        g = lambda key: vals(df, TUNED_GATED, sc, sp, key, SEEDS10)
        share = g('diag_contrib_gnn') / g('diag_contrib_bert')
        c = counts[(sc, sp)]
        cs = [str(len(share)), f'{share.mean():.3f}', f'{g("diag_gnn_zero_frac").mean():.3f}', f'{g("diag_gnn_dead_units").mean():.3f}',
              f'{g("diag_gnn_norm").mean():.3f}', f'{g("diag_bert_norm").mean():.3f}', ' / '.join(str(c.get(v, 0)) for v in DIAG_VARIANTS)]
        rows.append(f'{SETTING_LABEL(sc, sp)} & ' + ' & '.join(cs) + ' \\\\')
    body = ('\\begin{tabular}{lccccccc}\n\\toprule\nSetting & $n$ & Input share & Zero frac. & Dead units & $\\lVert$graph$\\rVert$ & $\\lVert$ChemBERTa$\\rVert$ '
            '& Selected variants \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Graph-branch diagnostic of the validation-selected tuned gated configurations on Set A (test set, selected checkpoint; mean over ten seeds, 0--9; '
           '$n$ runs per setting). Columns are those of Table~\\ref{tab:p1-diag}: input share is the ratio (not a percentage) of the graph branch\'s contribution to the '
           'first classifier layer to the ChemBERTa branch\'s; zero frac. is the share of graph-vector entries that are exactly zero; dead units the share of graph units '
           'that are zero for every test molecule; the norms are mean L2 norms of the branch vectors. The diagnostic of Table~\\ref{tab:p1-diag} (v4) used the default '
           'ReLU readout, whereas the tuned configurations mix variants: the last column counts, per setting and from the tuning logs, the selected configurations that use '
           + ' / '.join(VARIANT_TXT[v] for v in DIAG_VARIANTS) + ' (in this order).')
    return float_env(label, cap, body, wide=True)


def _dv(df, m, sc, sp, key='roc_auc'):
    return vals(df, m, sc, sp, key, SEEDS5)


def d1_table(df, label, cells):
    rows = []
    for m in ('chemberta_only', 'gatgcn_oh_gated'):
        blk = []
        for sc, sp in SET_A_CELLS:
            curve = [_dv(df, f'{m}_f{f}', sc, sp) for f in (25, 50, 75)] + [_dv(df, m, sc, sp)]
            lg = [_dv(df, f'lgbm_f{f}', sc, sp) for f in (25, 50, 75)] + [_dv(df, 'lgbm', sc, sp)]
            gain, p = paired(curve[3], curve[1]); cells[('d1', m, sc, sp)] = (gain, p, 'pair')
            blk.append(f'{NAMES[m]} & {SETTING_LABEL(sc, sp)} & ' + ' & '.join(f'{c.mean():.3f}' for c in curve) + f' & {signed(gain, 4)} ({pval(p)}) & '
                       + ' & '.join(f'{c.mean():.3f}' for c in lg) + ' \\\\')
        rows.append('\n'.join(blk))
    body = ('\\begin{tabular}{llccccccccc}\n\\toprule\n & & \\multicolumn{4}{c}{Share of the training split} & & \\multicolumn{4}{c}{LightGBM, 80\\% fit set, qualitative} \\\\\n'
            '\\cmidrule(lr){3-6}\\cmidrule(lr){8-11}\nModel & Setting & 25\\% & 50\\% & 75\\% & 100\\% & Gain, 100$-$50\\% ($p$) & 25\\% & 50\\% & 75\\% & 100\\% \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Deep learning curve (D1), Set A: test ROC-AUC, mean over seeds 0--4, when the deep model is trained on 25, 50 and 75\\% of the training split (validation and test '
           'splits unchanged; 100\\% is the default model of the main tables, same seeds). Gain is the mean paired difference 100\\% minus 50\\%, with the two-sided paired '
           '$t$-test $p$ in parentheses. The LightGBM columns subsample the 80\\% fit set (training plus validation) and are compared with the deep curves qualitatively only, never '
           'by a test. The epoch cap and the patience are not rescaled with the fraction. ' + SEEDS_D + '.')
    return float_env(label, cap, body, wide=True)


D2_CKPTS = ['mlm77', 'mtr77', 'pubchem10m']
D4_VARIANTS = ['chemberta_desc', 'chemberta_ecfp']


def d2_table(df, label, cells):
    recs = []
    for ck in D2_CKPTS:
        for sc, sp in SET_A_CELLS:
            a, b = _dv(df, f'chemberta_only_ck_{ck}', sc, sp), _dv(df, 'chemberta_only', sc, sp)
            dm, p = paired(a, b); cells[('d2', ck, sc, sp)] = (dm, p, 'pair')
            recs.append((ck, sc, sp, float(a.mean()), float(b.mean()), dm, p))
    adj = holm([r[6] for r in recs])
    rows = [f'\\texttt{{{ck}}} & {SETTING_LABEL(sc, sp)} & {ma:.3f} & {mb:.3f} & {signed(dm, 4)} & {pval(p)} & {pval(q)} \\\\'
            for (ck, sc, sp, ma, mb, dm, p), q in zip(recs, adj)]
    body = ('\\begin{tabular}{llccccc}\n\\toprule\nCheckpoint & Setting & Checkpoint & Default & Difference & $p$ & Holm(12), post hoc \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join('\n'.join(rows[i:i + 4]) for i in range(0, len(rows), 4)) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Checkpoint swap (D2), Set A: test ROC-AUC of ChemBERTa only with the checkpoint named in the first column against the default checkpoint (mean over seeds 0--4), '
           'difference = checkpoint minus default (mean paired difference), $p$ from the two-sided paired $t$-test, unadjusted, as the pre-declared rule applies it over the 12 checkpoint '
           '$\\times$ setting comparisons. The Holm(12) column is POST HOC (a Holm adjustment over the same 12 comparisons; not pre-declared). The checkpoints differ in more than '
           'pretraining (size, tokenizer and vocabulary); their pretraining corpora are not stated. The MoLFormer candidate was not run. ' + SEEDS_D + '.')
    return float_env(label, cap, body, wide=True), adj


def d4_table(df, label, cells):
    recs = []
    for v in D4_VARIANTS:
        for sc, sp in SET_A_CELLS:
            a, b, lg = _dv(df, v, sc, sp), _dv(df, 'chemberta_only', sc, sp), _dv(df, 'lgbm', sc, sp)
            dm, p = paired(a, b); dl, _ = paired(a, lg)
            cells[('d4', v, sc, sp)] = (dm, p, 'pair'); cells[('d4lgbm', v, sc, sp)] = (dl, None, 'diff')
            recs.append((v, sc, sp, float(a.mean()), float(b.mean()), dm, p, dl))
    adj = holm([r[6] for r in recs])
    rows = [f'\\texttt{{{v.replace("_", chr(92) + "_")}}} & {SETTING_LABEL(sc, sp)} & {ma:.3f} & {mb:.3f} & {signed(dm, 4)} & {pval(p)} & {signed(dl, 4)} & {pval(q)} \\\\'
            for (v, sc, sp, ma, mb, dm, p, dl), q in zip(recs, adj)]
    body = ('\\begin{tabular}{llccccccc}\n\\toprule\nVariant & Setting & Variant & ChemBERTa only & Diff. to ChemBERTa only & $p$ & Diff. to LightGBM & Holm(8), post hoc \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join('\n'.join(rows[i:i + 4]) for i in range(0, len(rows), 4)) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Descriptor access (D4), Set A: test ROC-AUC of ChemBERTa with the RDKit descriptors (chemberta\\_desc) or the ECFP4 bits (chemberta\\_ecfp) added to the head, against '
           'ChemBERTa only (mean over seeds 0--4). Differences are variant minus ChemBERTa only, and variant minus LightGBM (default), as mean paired differences; $p$ is the two-sided '
           'paired $t$-test against ChemBERTa only, unadjusted, as the pre-declared rule applies it. The Holm(8) column is POST HOC (a Holm adjustment over the eight variant '
           '$\\times$ setting comparisons; not pre-declared). ' + SEEDS_D + '.')
    return float_env(label, cap, body, wide=True), adj


POSTHOC_COMPARATORS = ['chemberta_ecfp', 'chemberta_only', 'lgbm_ecfp', 'lgbm']
POSTHOC_NAMES = {'post_ecfp_mlp': 'Primary protocol (post\\_ecfp\\_mlp)', 'post_ecfp_mlp_long': 'Long-schedule sensitivity (post\\_ecfp\\_mlp\\_long)'}


def posthoc_table(df, label, cells):
    blocks = []
    for m in POSTHOC_MODELS:
        rows = []
        for sc, sp in SET_A_CELLS:
            a = _dv(df, m, sc, sp)
            cs = [f'{a.mean():.4f}']
            for c in POSTHOC_COMPARATORS:
                dm, p = paired(a, _dv(df, c, sc, sp)); cells[('ph', m, sc, sp, c)] = (dm, p, 'pair')
                cs.append(f'{signed(dm, 4)} ({pval(p)})')
            rows.append(f'{SETTING_LABEL(sc, sp)} & ' + ' & '.join(cs) + ' \\\\')
        blocks.append(f'\\multicolumn{{6}}{{l}}{{\\emph{{{POSTHOC_NAMES[m]}}}}} \\\\\n' + '\n'.join(rows))
    body = ('\\begin{tabular}{lccccc}\n\\toprule\n & ECFP-only MLP & \\multicolumn{4}{c}{MLP minus comparator ($p$)} \\\\\n\\cmidrule(lr){3-6}\n'
            'Setting & ROC-AUC & chemberta\\_ecfp & chemberta\\_only & lgbm\\_ecfp & lgbm \\\\\n\\midrule\n' + '\n\\midrule\n'.join(blocks) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('POST HOC. A plain ECFP4-only MLP without ChemBERTa (rows post\\_ecfp\\_mlp and post\\_ecfp\\_mlp\\_long, the two stopping protocols of the post hoc script, reported side by side), '
           'Set A, test ROC-AUC, mean over seeds 0--4. Each comparison cell is the mean paired difference (MLP minus comparator) with the two-sided paired $t$-test $p$ in parentheses, '
           'unadjusted; the comparators are the default rows of the Stage D comparison (chemberta\\_ecfp, chemberta\\_only) and of LightGBM on ECFP4 bits only (lgbm\\_ecfp) and on ECFP4 bits plus '
           'descriptors (lgbm). This analysis was not pre-declared and is descriptive: no rule or verdict applies.')
    return float_env(label, cap, body, wide=True)


def _tex(s):
    return s.replace('_', '\\_')


def _num(x, none='none'):
    if x is None:
        return none
    if isinstance(x, str):
        return f'\\texttt{{{_tex(x)}}}'
    s = f'{x:g}'
    if 'e' in s:
        mant, ex = s.split('e')
        return f'${mant}\\times10^{{{int(ex)}}}$'
    return s


def _space(kind, spec, none='none'):
    if kind == 'choice':
        return '\\{' + ', '.join(_num(x, none) for x in spec) + '\\}'
    return f'log-uniform on [{_num(spec[0])}, {_num(spec[1])}]'


def spaces_table(label):
    """T1 search spaces and budgets, read from src/tune.py (the space definitions and config 0 are imported, not retyped)."""
    import tune
    rows = []

    def block(m, items):
        first = f'{NAMES[m]} ({tune.BUDGET[m]} configurations)'
        out = []
        for i, (name, search, default) in enumerate(items):
            out.append(f'{first if i == 0 else ""} & \\texttt{{{_tex(name)}}} & {search} & {default} \\\\')
        rows.append('\n'.join(out))

    d = tune._default_cfg('lgbm')
    items = [(n, _space(k, s), _num(d[n])) for n, k, s in tune.LGBM_SPACE]
    items.append(('subsample_freq', f'{_num(tune.configs_for("lgbm")[1]["subsample_freq"])} in every drawn configuration', _num(d['subsample_freq'])))
    block('lgbm', items)
    d = tune._default_cfg('rf')
    block('rf', [(n, _space(k, s), _num(d[n])) for n, k, s in tune.RF_SPACE])
    d = tune._default_cfg('svm')
    block('svm', [('C', _space('choice', sorted({c for c, _ in tune.SVM_GRID})) + ' (full grid)', _num(d['C'])),
                  ('gamma_mult', _space('choice', sorted({g for _, g in tune.SVM_GRID})) + ' times \\texttt{scale} (full grid)', _num(d['gamma_mult']))])
    for m in tune.DEEP_MODELS:
        d = tune._default_cfg(m)
        items = []
        for n, k, s in tune.DEEP_SPACE:
            search = _space(k, s)
            if n == 'dropout':
                search += ', applied to every dropout layer, ChemBERTa\'s own included'
            items.append((n, search, _num(d[n], 'native (each layer keeps its own)')))
        if m == 'gatgcn_oh_gated':
            items.append(('variant', '\\{' + ', '.join(VARIANT_TXT[v] for v in tune.GATED_VARIANTS) + '\\}', VARIANT_TXT[d['variant']]))
        block(m, items)
    body = ('\\begin{tabular}{llp{0.45\\textwidth}l}\n\\toprule\nModel & Parameter & Search space & Config 0 (default) \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Search spaces and budgets of the validation-only random search (rule T1) on Set A, one search per setting and seed, seeds 0--9 (ten seeds). '
           f'The configuration list is fixed (random seed {tune.RNG_SEED}) and identical across seeds and settings; configuration 0 is the default and counts toward the budget, and the other configurations are '
           'distinct draws from the spaces below. The number of trees of the random forest is fixed at the benchmark default. The two deep models share one space; the dropout value is '
           'applied to every dropout layer, ChemBERTa\'s own included, and configuration 0 leaves every layer at its native dropout. The configuration with the best validation ROC-AUC is reported; the test split '
           'is not used for selection.')
    return float_env(label, cap, body, wide=True)


def main_j0():
    import hashlib, random, re
    df = load()
    set_k(df)
    rep = Report()
    cells = {}
    frozen = RESULTS.parent
    rep.note(f'J0 tables. results file: {RESULTS}; extra rows: {EXTRA}; output: {OUT}')
    # -- Task 0: frozen files against MANIFEST.txt (sha256, row counts)
    man = (frozen / 'MANIFEST.txt').read_text()
    files = [RESULTS] + ([EXTRA] if EXTRA else []) + [frozen / 'results_v5_10seed.jsonl', frozen / 'tune_logs_v5.tgz']
    for f in files:
        mm = re.search(rf'^{re.escape(f.name)}\s+sha256 ([0-9a-f]{{64}})(?:\s+rows (\d+))?', man, re.M)
        if not mm:
            rep.check(f'[T0] MANIFEST entry for {f.name}', False, 'not found'); continue
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        rep.check(f'[T0] sha256 of {f.name} equals MANIFEST.txt', sha == mm.group(1), sha)
        if mm.group(2):
            n = sum(1 for _ in open(f))
            rep.check(f'[T0] row count of {f.name} equals MANIFEST.txt', n == int(mm.group(2)), f'{n} rows (MANIFEST {mm.group(2)})')
    new = STAGE_D_MODELS + POSTHOC_MODELS
    d_rows = ALL_ROWS[ALL_ROWS.model.isin(STAGE_D_MODELS) & (ALL_ROWS.dataset == 'legacy')]
    cnt = d_rows.groupby('model').size()
    seeds_ok = all(sorted(g_.seed) == list(range(5)) for _, g_ in d_rows.groupby(['model', 'scheme', 'split'])) and d_rows.groupby(['model', 'scheme', 'split']).ngroups == 4 * len(STAGE_D_MODELS)
    rep.check('[T0] 20 rows per Stage D model name (Set A; seeds 0-4 x 4 settings, no duplicate)', len(cnt) == len(STAGE_D_MODELS) and bool((cnt == 20).all()) and seeds_ok, str(cnt.to_dict()))
    p_rows = ALL_ROWS[ALL_ROWS.model.isin(POSTHOC_MODELS)]
    rep.check('[T0] 40 post hoc rows (2 models x 4 settings x 5 seeds)', len(p_rows) == 40 and bool((p_rows.groupby('model').size() == 20).all()), f'{len(p_rows)} rows')
    rep.check('[T0] Stage D / post hoc rows are Set A only', bool((ALL_ROWS[ALL_ROWS.model.isin(new)].dataset == 'legacy').all()), 'dataset == legacy')
    # -- the main-table gates, on the rows they were written for (the v5 ten-seed rows); the Stage D and post hoc model names are new.
    #    Run unchanged on all rows, the "gate columns present exactly on gated rows" gate would fail only because the three gatgcn_oh_gated_f* names carry
    #    gate columns and are not in GATED; the gate is not edited, the new rows get their own check below.
    base = df[~df.model.isin(new)]
    rep.note(f'[NOTE] main-table gates (preflight, G3) run on the {len(base)} rows that are not Stage D / post hoc model names ({len(df) - len(base)} rows set aside, listed in the [T0] checks)')
    preflight(base, rep)
    sanity(base, rep)
    gates(base, rep)
    gated_new = ALL_ROWS[ALL_ROWS.model.isin(new)]
    has_gate = gated_new[['gate_gnn', 'gate_bert']].notna().all(axis=1)
    want = gated_new.model.str.startswith('gatgcn_oh_gated_f')
    rep.check('[T0] gate columns present exactly on the gatgcn_oh_gated_f* Stage D rows (and on no other Stage D / post hoc row)', bool((has_gate == want).all()), f'{int(want.sum())} rows')
    if rep.failed:
        return finish_j0(rep, {})
    dfa = ALL_ROWS
    tex = {}
    t1, n_t4 = tunedabl_table(dfa, 'tab:p1-tunedabl', cells)
    tex['paper1_tunedabl.tex'] = t1
    counts, from_rows = selected_variant_counts(dfa)
    rep.check('[J0] selected-variant counts from the tuning logs equal the counts from the cfg column of the tuned rows', counts == from_rows, str({f'{SCHEME_TAG[s[0]]}/{s[1]}': v for s, v in counts.items()}))
    tex['paper1_tuned_diag.tex'] = tuned_diag_table(dfa, 'tab:p1-tuned-diag', counts)
    d2t, adj2 = d2_table(dfa, 'tab:p1-d2', cells)
    d4t, adj4 = d4_table(dfa, 'tab:p1-d4', cells)
    tex['paper1_stageD.tex'] = '\n'.join([d1_table(dfa, 'tab:p1-d1', cells), d2t, d4t])
    tex['paper1_posthoc.tex'] = posthoc_table(dfa, 'tab:p1-posthoc', cells)
    tex['paper1_spaces.tex'] = spaces_table('tab:p1-spaces')
    rep.check('no NaN in the five emitted tables', all('nan' not in t.lower() for t in tex.values()), f'{sum(len(t) for t in tex.values())} characters of LaTeX')
    # -- captions state seed set and Set A; wording required by the task
    for name, t in tex.items():
        rep.check(f'[J0] caption of {name} states "Set A" and its seeds', 'Set A' in t and ('seeds' in t), name)
    rep.check('[J0] Stage D captions carry "' + SEEDS_D + '" (three tables)', tex['paper1_stageD.tex'].count(SEEDS_D) == 3, 'D1, D2, D4')
    rep.check('[J0] post hoc caption has POST HOC and "no rule or verdict applies"', 'POST HOC' in tex['paper1_posthoc.tex'] and 'no rule or verdict applies' in tex['paper1_posthoc.tex'], '')
    rep.check('[J0] D2 / D4 Holm columns labelled post hoc', 'Holm(12), post hoc' in d2t and 'Holm(8), post hoc' in d4t, '')
    rep.check('[J0] LightGBM curve columns labelled "80\\% fit set, qualitative"', '80\\% fit set, qualitative' in tex['paper1_stageD.tex'], '')
    rep.check('[J0] dropout scope sentence in the spaces table', "applied to every dropout layer, ChemBERTa's own included" in tex['paper1_spaces.tex'], '')
    # -- T4 count: the printed count equals the one in V5_TUNING_RESULTS.md (tune_analysis.py) and comes from the same predicate
    tr = (DRAFT / 'V5_TUNING_RESULTS.md').read_text()
    mt = re.search(r'RULE T4:.*?\((\d)/4\)', tr)
    rep.check('[J0] T4 count of Table 1 equals the T4 count of V5_TUNING_RESULTS.md (src/tune_analysis.py, same t4_meets)', bool(mt) and int(mt.group(1)) == n_t4, f'{n_t4}/4 here; tuning results: {mt.group(1) if mt else "?"}/4')
    rep.note('[NOTE] ' + t4_rule_line(n_t4, 10))
    # -- cross-checks against the cited output files
    post = (DRAFT / 'V5_POSTHOC_OUTPUT.txt').read_text()
    rev = (DRAFT / 'V5_STAGE_D_REVIEW_OUTPUT.txt').read_text()
    h12 = re.findall(r'D2 (\w+)\s+(fold|drop)/(random|scaffold)\s+diff ([+-][\d.]+)\s+p ([\d.]+)\s+Holm\(12\) ([\d.]+)', post)
    h8 = re.findall(r'D4 (\w+)\s+(fold|drop)/(random|scaffold)\s+diff vs chemberta_only ([+-][\d.]+)\s+p ([\d.]+)\s+Holm\(8\) ([\d.]+)', post)
    got12 = [f'{q:.3f}' for q in adj2]; got8 = [f'{q:.3f}' for q in adj4]
    rep.check('[J0] Holm(12) column equals V5_POSTHOC_OUTPUT.txt P1 (12 cells, order ck x setting)', len(h12) == 12 and got12 == [x[5] for x in h12], f'{got12}')
    rep.check('[J0] Holm(8) column equals V5_POSTHOC_OUTPUT.txt P1 (8 cells)', len(h8) == 8 and got8 == [x[5] for x in h8], f'{got8}')
    p5d = {}
    scheme_now = None
    for line in post.split('== P5.')[1].split('\n'):
        mm = re.match(r'^(drop_intermediate|intermediate_as_inactive)?\s+(random|scaffold)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', line)
        if mm:
            scheme_now = mm.group(1) or scheme_now
            p5d[(scheme_now, mm.group(2))] = mm.groups()[2:]
    ok5 = len(p5d) == 4
    for sc, sp in SET_A_CELLS:
        g = lambda key: vals(dfa, TUNED_GATED, sc, sp, key, SEEDS10)
        share = g('diag_contrib_gnn') / g('diag_contrib_bert')
        mine = (str(len(share)), f'{share.mean():.3f}', f'{g("diag_gnn_zero_frac").mean():.3f}', f'{g("diag_gnn_dead_units").mean():.3f}', f'{g("diag_gnn_norm").mean():.3f}', f'{g("diag_bert_norm").mean():.3f}')
        ok5 &= p5d.get((sc, sp)) == mine
    rep.check('[J0] Table 2 (tuned diagnostic) equals posthoc_audit.py section P5 as printed in V5_POSTHOC_OUTPUT.txt (4 settings x 6 columns)', ok5, '')
    # -- independent recomputation: two cells of Table 1, two of Table 3 (Stage D), two of Table 4 (post hoc); raw pandas, not the accessors above
    raw = pd.concat([pd.read_json(RESULTS, lines=True)] + ([pd.read_json(EXTRA, lines=True)] if EXTRA else []), ignore_index=True)
    raw['dataset'] = raw['dataset'].fillna('legacy').replace({'': 'legacy'})
    S = lambda m, sc, sp, k: raw[(raw.dataset == 'legacy') & (raw.model == m) & (raw.scheme == sc) & (raw.split == sp) & (raw.seed < k)].sort_values('seed')
    PT = "(lambda a, b: ((a.roc_auc.to_numpy() - b.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.roc_auc, b.roc_auc).pvalue))"

    def expr_for(key):
        kind = key[0]
        if kind == 'tunedabl':
            _, sc, sp, mode, br = key; c = f'abl_{mode}_{br}_roc_auc'
            return f"(lambda a: ((a.{c}.to_numpy() - a.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.{c}, a.roc_auc).pvalue))(S('{TUNED_GATED}', sc, sp, 10))", sc, sp
        if kind == 'd1':
            _, m, sc, sp = key; return f"{PT}(S('{m}', sc, sp, 5), S('{m}_f50', sc, sp, 5))", sc, sp
        if kind == 'd2':
            _, ck, sc, sp = key; return f"{PT}(S('chemberta_only_ck_{ck}', sc, sp, 5), S('chemberta_only', sc, sp, 5))", sc, sp
        if kind in ('d4', 'd4lgbm'):
            _, v, sc, sp = key; return f"{PT}(S('{v}', sc, sp, 5), S('{'chemberta_only' if kind == 'd4' else 'lgbm'}', sc, sp, 5))", sc, sp
        _, m, sc, sp, c = key; return f"{PT}(S('{m}', sc, sp, 5), S('{c}', sc, sp, 5))", sc, sp

    pools = {'Table 1 (tuned ablation)': [k for k in cells if k[0] == 'tunedabl'],
             'Table 3 (Stage D)': [k for k in cells if k[0] in ('d1', 'd2', 'd4', 'd4lgbm')],
             'Table 4 (post hoc)': [k for k in cells if k[0] == 'ph']}
    for title, pool in pools.items():
        for key in random.sample(pool, 2):
            expr, sc, sp = expr_for(key)
            ind = eval(expr, {'S': S, 'stats': stats, 'sc': sc, 'sp': sp})
            dm, p, kind = cells[key]
            printed = signed(dm, 4) + (f' ({pval(p)})' if kind == 'pair' else '')
            indp = signed(float(ind[0]), 4) + (f' ({pval(float(ind[1]))})' if kind == 'pair' else '')
            same = printed == indp and abs(float(ind[0]) - dm) < 1e-9 and (kind != 'pair' or abs(float(ind[1]) - p) < 1e-9)
            rep.note(f'{title} cell {key}\n  one-liner : {expr}   [sc={sc}, sp={sp}]\n  independent: diff {float(ind[0]):+.6f}  p={float(ind[1]):.6f}  -> printed as {indp}\n  script     : diff {dm:+.6f}  p={(p if p is not None else float("nan")):.6f}  -> printed as {printed}')
            rep.check(f'[J0] independent recomputation, {title}: {key}', same, 'MATCH' if same else 'MISMATCH')
    # -- numerals of the Stage D and post hoc tables against the two cited output files
    out_tok = set(re.findall(r'\d+(?:\.\d+)?', rev + post))
    derived, stray = [], []
    for name in ('paper1_stageD.tex', 'paper1_posthoc.tex'):
        for tab in tex[name].split('\\begin{table*}')[1:]:
            cap_txt = tab.split('\\caption{')[1].split('}\\label')[0].replace(SEEDS_D, '')    # the 5-seed sentence is the caption wording the task prescribes
            for tok in re.findall(r'\d+(?:\.\d+)?', re.sub(r'\\(?:ref|label)\{[^}]*\}', '', cap_txt)):
                if tok not in out_tok: stray.append((name, 'caption', tok))
            lines = [ln for ln in tab.split('\\begin{tabular}')[1].split('\n') if ln.rstrip().endswith('\\\\') and not ln.startswith(('\\toprule', '\\cmidrule'))]
            for ln in lines[1:]:
                cs = ln.rstrip(' \\').split('&')
                for ci, c in enumerate(cs):
                    for tok in re.findall(r'\d+(?:\.\d+)?', re.sub(r'\\multicolumn\{\d+\}\{\w+\}', '', c)):
                        if tok not in out_tok:
                            (derived if (name == 'paper1_stageD.tex' and 'Diff. to LightGBM' in tab and ci == 6 and 'chemberta' in cs[0]) else stray).append((name, cs[0].strip() + ' | ' + cs[1].strip(), ci, tok))
    d4l = [(v, sc, sp) for v in D4_VARIANTS for sc, sp in SET_A_CELLS]
    chk = True
    for v, sc, sp in d4l:
        dl = cells[('d4lgbm', v, sc, sp)][0]
        ma = float(_dv(dfa, v, sc, sp).mean()); ml = float(_dv(dfa, 'lgbm', sc, sp).mean())
        chk &= abs(dl - (round(ma, 3) - round(ml, 3))) <= 0.0015
    rep.check('[J0] D4 "Diff. to LightGBM" cells are the script-derived variant minus LightGBM means (agree with the printed 3-decimal means to 0.0015)', chk, '8 derived cells')
    rep.check('[J0] every numeral of the Stage D and post hoc tables (cells and captions) appears in V5_STAGE_D_REVIEW_OUTPUT.txt / V5_POSTHOC_OUTPUT.txt or is a listed derived value', not stray, f'{len(stray)} unmatched: {stray}')
    rep.note('[NOTE] derived (computed by the script from rows the cited outputs cite; all 8 cells of the D4 "Diff. to LightGBM" column, whether or not a value happens to equal a printed token): '
             + ', '.join(f'{v} {SETTING_LABEL(sc, sp)} -> {signed(cells[("d4lgbm", v, sc, sp)][0], 4)}' for v, sc, sp in d4l) + '. "<0.001" is the pval() rendering of the printed p=0.000 (p < 0.0005). '
             'Means and paired differences elsewhere in the two tables are printed in the cited outputs (checked by the numeral gate above).')
    return finish_j0(rep, tex)


E_VARIANTS = [('gatgcn_oh_gated_ablate', 'ablate', 'Gated, default design'), ('gatgcn_oh_gated_auxmd', 'auxmd', 'Gated, LayerNorm, aux.\\ loss, dropout')]
E_CKPTS = ['mtr77', 'pubchem10m']
E_P_NA = 'n/a'


def _pe(p):
    """p-value of a Stage E cell; a t-test on paired differences that are all exactly zero has no p (nan) and is printed as n/a."""
    return E_P_NA if p != p else pval(p)


def stage_e_cells(df):
    """{(variant, ckpt, sc, sp): dict} with every number of paper1_stageE.tex, derived through vals()/paired()."""
    out = {}
    for v, short, _ in E_VARIANTS:
        for ck in E_CKPTS:
            for sc, sp in SET_A_CELLS:
                a, b, l = vals(df, f'{v}_ck_{ck}', sc, sp), vals(df, f'chemberta_only_ck_{ck}', sc, sp), vals(df, 'lgbm', sc, sp)
                z = vals(df, f'{v}_ck_{ck}', sc, sp, 'abl_zero_gnn_roc_auc')
                d2, p2 = paired(a, b); d1, p1 = paired(z, a)
                out[(v, ck, sc, sp)] = dict(fused=float(a.mean()), enc=float(b.mean()), lgbm=float(l.mean()), d2=d2, p2=p2, d1=d1, p1=p1,
                                            near=float(a.mean()) >= float(l.mean()) - 0.01)
    return out


def stage_e_table(cells, label):
    blocks = []
    for v, short, vname in E_VARIANTS:
        for ck in E_CKPTS:
            rows = []
            for i, (sc, sp) in enumerate(SET_A_CELLS):
                c = cells[(v, ck, sc, sp)]
                lead = f'{vname} & \\texttt{{{ck}}} & ' if i == 0 else ' & & '
                rows.append(lead + f'{SETTING_LABEL(sc, sp)} & {c["fused"]:.3f} & {c["enc"]:.3f} & {signed(c["d2"], 4)} ({_pe(c["p2"])}) & '
                            f'{signed(c["d1"], 4)} ({_pe(c["p1"])}) & {"yes" if c["near"] else "no"} \\\\')
            blocks.append('\n'.join(rows))
    body = ('\\begin{tabular}{lllccccc}\n\\toprule\nFused model & Checkpoint & Setting & Fused & Encoder alone & Fused $-$ encoder alone ($p$) & Zero-graph change ($p$) & Within 0.01 of LightGBM \\\\\n\\midrule\n'
            + '\n\\midrule\n'.join(blocks) + '\n\\bottomrule\n\\end{tabular}\n')
    cap = ('Stage E, Set A: does the graph-branch conclusion hold with a stronger sequence encoder? Test ROC-AUC, mean over seeds 0--4, of the fused model with the checkpoint named in the '
           'second column (\\texttt{mtr77}: DeepChem/ChemBERTa-77M-MTR, hidden size 384; \\texttt{pubchem10m}: seyonec/PubChem10M\\_SMILES\\_BPE\\_450k, hidden size 768) and of ChemBERTa only with the same checkpoint. '
           '``Fused $-$ encoder alone\'\' (rule E2) is the mean paired difference; ``Zero-graph change\'\' (rule E1) is the mean paired change in test ROC-AUC when the graph vector is replaced by zeros at '
           'the selected epoch, relative to the same run intact. $p$ is the two-sided paired $t$-test, unadjusted; 16 comparisons per rule (4 cells $\\times$ 4 settings); n/a marks a test undefined because all five paired differences are '
           'exactly zero. ``Within 0.01 of LightGBM\'\' (descriptive, no rule): the mean is at least that of the default LightGBM minus 0.01. The checkpoints differ in size, vocabulary and tokenizer '
           'as well as in pretraining, and their pretraining corpora are not stated. ' + SEEDS_D + '.')
    return float_env(label, cap, body, wide=True)


def main_stage_e():
    import hashlib, re, random
    df = load()
    rep = Report()
    stop = DRAFT / 'V5_STAGE_E_STOP.md'
    frozen = RESULTS.parent
    rep.note(f'Stage E table. results file: {RESULTS}; output: {OUT}')
    man = (frozen / 'MANIFEST.txt').read_text()
    mm = re.search(rf'^{re.escape(RESULTS.name)}\s+sha256 ([0-9a-f]{{64}})(?:\s+rows (\d+))?', man, re.M)
    rep.check(f'[E0] MANIFEST entry for {RESULTS.name}', bool(mm), 'found' if mm else 'not found')
    if mm:
        sha = hashlib.sha256(RESULTS.read_bytes()).hexdigest()
        rep.check(f'[E0] sha256 of {RESULTS.name} equals MANIFEST.txt', sha == mm.group(1), sha)
        n = sum(1 for _ in open(RESULTS))
        rep.check(f'[E0] row count of {RESULTS.name} equals MANIFEST.txt', mm.group(2) is not None and n == int(mm.group(2)), f'{n} rows (MANIFEST {mm.group(2)})')
    names = [f'{v}_ck_{ck}' for v, _, _ in E_VARIANTS for ck in E_CKPTS]
    e = ALL_ROWS[ALL_ROWS.model.isin(names)]
    cnt = e.groupby('model').size()
    ok20 = len(cnt) == 4 and bool((cnt == 20).all()) and e.groupby(['model', 'scheme', 'split']).ngroups == 16 and all(sorted(g_.seed) == list(range(5)) for _, g_ in e.groupby(['model', 'scheme', 'split']))
    rep.check('[E0] 20 rows per Stage E model name (4 names; seeds 0-4 x 4 settings)', ok20, str(cnt.to_dict()))
    keys = ['dataset', 'scheme', 'split', 'model', 'seed']
    rep.check('[E0] no duplicate (dataset, scheme, split, model, seed) in the whole file', not ALL_ROWS.duplicated(keys).any(), f'{len(ALL_ROWS)} rows')
    rep.check('[E0] Stage E rows are Set A only', bool((e.dataset == 'legacy').all()), 'dataset == legacy')
    abl = [f'abl_{m}_{b}_{k}' for m in ('zero', 'mean') for b in ('gnn', 'bert') for k in ('roc_auc', 'bal_acc', 'mcc', 'accuracy')]
    num = e[['roc_auc', 'val_auc', 'bal_acc', 'mcc', 'accuracy'] + abl]
    rep.check('[E0] all test, validation and ablation metrics of the Stage E rows are finite', bool(np.isfinite(num.to_numpy(dtype=float)).all()), f'{num.shape[1]} fields x {len(e)} rows')
    want = {f'{v}_ck_{ck}': {'mtr77': 'DeepChem/ChemBERTa-77M-MTR', 'pubchem10m': 'seyonec/PubChem10M_SMILES_BPE_450k'}[ck] for v, _, _ in E_VARIANTS for ck in E_CKPTS}
    rep.check('[E0] `ckpt` recorded and equal to the hub name of the row\'s checkpoint on all 80 rows', bool((e.ckpt == e.model.map(want)).all()), 'ckpt matches')
    rep.check('[E0] graph-head AUC present on the 40 _auxmd rows', bool(e[e.model.str.contains('auxmd')].aux_gnn_roc_auc.notna().all()), '')
    old = pd.read_json(frozen / 'results_v5_stageD.jsonl', lines=True)
    old['dataset'] = old['dataset'].fillna('legacy') if 'dataset' in old else 'legacy'
    k_old = old.set_index(keys).sort_index(); k_new = ALL_ROWS[~ALL_ROWS.model.isin(names)].set_index(keys).sort_index()
    rep.check('[E0] the 1,641 non-Stage-E rows equal the Stage D snapshot rows (same keys, same ROC-AUC)', k_old.index.equals(k_new.index) and bool(np.allclose(k_old.roc_auc.to_numpy(), k_new.roc_auc.to_numpy())), f'{len(k_old)} vs {len(k_new)}')
    if rep.failed:
        return finish_e(rep, None)
    cells = stage_e_cells(ALL_ROWS)
    tex = stage_e_table(cells, 'tab:p1-stageE')
    rep.check('no NaN in the emitted table', 'nan' not in tex.lower(), f'{len(tex)} characters of LaTeX')
    rep.check('[E1] caption states "Set A" and its seeds', 'Set A' in tex and SEEDS_D in tex, SEEDS_D)
    rep.check('[E1] caption states 16 comparisons per rule, size/vocabulary confound and corpora not stated', '16 comparisons per rule' in tex and 'size, vocabulary and tokenizer' in tex and 'corpora are not stated' in tex, '')
    # -- the 16 cells against the printed review_round output
    rev = (DRAFT / 'V5_STAGE_E_REVIEW_OUTPUT.txt').read_text()
    pat = re.compile(r'^\s+(intermediate_as_inactive|drop_intermediate)\s+(random|scaffold)\s+(ablate|auxmd)\s+([\d.]+)\s+cb_only_(\w+?)\s+([\d.]+) \| E2 diff ([+-][\d.]+) \(p=([\d.na]+)\) \| E1 zero-graph ([+-][\d.]+) \(p=([\d.na]+)\) \| lgbm ([\d.]+)', re.M)
    printed = {(sh, ck, sc, sp): m for m in pat.finditer(rev) for sc, sp, sh, ck in [(m.group(1), m.group(2), m.group(3), m.group(5))]}
    rep.check('[E1] review output has all 16 per-cell lines', len(printed) == 16, f'{len(printed)} found')
    bad = []
    for v, short, _ in E_VARIANTS:
        for ck in E_CKPTS:
            for sc, sp in SET_A_CELLS:
                m, c = printed.get((short, ck, sc, sp)), cells[(v, ck, sc, sp)]
                if m is None: bad.append((short, ck, sc, sp, 'missing')); continue
                mine = (f'{c["fused"]:.3f}', f'{c["enc"]:.3f}', f'{c["d2"]:+.4f}', f'{c["p2"]:.3f}', f'{c["d1"]:+.4f}', f'{c["p1"]:.3f}', f'{c["lgbm"]:.3f}')
                if (m.group(4), m.group(6), m.group(7), m.group(8), m.group(9), m.group(10), m.group(11)) != mine: bad.append((short, ck, sc, sp, mine))
    rep.check('[E1] every table cell (fused, encoder alone, E2 diff and p, E1 change and p, LightGBM) equals the printed review_round.py --only E line (16 cells x 7 numbers)', not bad, str(bad))
    verdicts = re.findall(r'RULE (E1|E2) (\S+): (does not matter|does not improve|the graph branch matters|fusion improves)', rev)
    e1n = sum(c['d1'] <= -.005 and c['p1'] < .05 for c in cells.values()); e2n = sum(c['d2'] >= .005 and c['p2'] < .05 for c in cells.values())
    rep.check('[E1] the table gives 0 settings meeting E1 and 0 meeting E2, as the 8 printed RULE lines say ("does not matter" / "does not improve" in all)', len(verdicts) == 8 and all(w in ('does not matter', 'does not improve') for _, _, w in verdicts) and e1n == 0 and e2n == 0, f'{len(verdicts)} RULE lines; settings meeting E1 {e1n}, E2 {e2n}')
    rep.check('[E1] the printed overall line is "RULE E: E1 and E2 are both \\"no\\" for every (v, c)."', 'RULE E: E1 and E2 are both "no" for every (v, c).' in rev, '')
    # -- independent recomputation of two cells, raw pandas
    raw = pd.read_json(RESULTS, lines=True)
    raw['dataset'] = raw['dataset'].fillna('legacy').replace({'': 'legacy'}) if 'dataset' in raw else 'legacy'
    S = lambda m, sc, sp: raw[(raw.dataset == 'legacy') & (raw.model == m) & (raw.scheme == sc) & (raw.split == sp) & (raw.seed < 5)].sort_values('seed')
    random.seed(0)
    for key in random.sample(sorted(cells), 2):
        v, ck, sc, sp = key
        a, b = S(f'{v}_ck_{ck}', sc, sp), S(f'chemberta_only_ck_{ck}', sc, sp)
        expr = f"(a.roc_auc.to_numpy() - b.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.roc_auc, b.roc_auc).pvalue; zero-graph: (a.abl_zero_gnn_roc_auc.to_numpy() - a.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.abl_zero_gnn_roc_auc, a.roc_auc).pvalue"
        ind2 = ((a.roc_auc.to_numpy() - b.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.roc_auc, b.roc_auc).pvalue)
        ind1 = ((a.abl_zero_gnn_roc_auc.to_numpy() - a.roc_auc.to_numpy()).mean(), stats.ttest_rel(a.abl_zero_gnn_roc_auc, a.roc_auc).pvalue)
        c = cells[key]
        same = abs(ind2[0] - c['d2']) < 1e-9 and abs(ind1[0] - c['d1']) < 1e-9 and (abs(ind2[1] - c['p2']) < 1e-9) and (abs(ind1[1] - c['p1']) < 1e-9 or (ind1[1] != ind1[1] and c['p1'] != c['p1']))
        rep.note(f'raw-pandas recomputation, cell {key}\n  one-liner : {expr}\n  independent: E2 diff {ind2[0]:+.6f} p={ind2[1]:.6f} | E1 change {ind1[0]:+.6f} p={ind1[1]:.6f}\n  script     : E2 diff {c["d2"]:+.6f} p={c["p2"]:.6f} | E1 change {c["d1"]:+.6f} p={c["p1"]:.6f}')
        rep.check(f'[E1] independent recomputation: {key}', same, 'MATCH' if same else 'MISMATCH')
    return finish_e(rep, tex)


def finish_e(rep, tex):
    out = rep.text()
    print(out)
    (OUT / 'PAPER1_STAGE_E_CHECK.txt').write_text(out)
    stop = DRAFT / 'V5_STAGE_E_STOP.md'
    if rep.failed or not tex:
        stop.write_text('# V5 Stage E STOP\n\nAt least one pre-flight or outcome gate failed. No gate was adjusted and no .tex was written.\n\n```\n' + out + '```\n')
        sys.exit(1)
    if stop.exists():
        stop.unlink()
    (OUT / 'paper1_stageE.tex').write_text(tex)
    print('wrote paper1_stageE.tex')


def main_within():
    """Rule F's "within 0.01 of LightGBM" (mean ROC-AUC of the variant >= mean ROC-AUC of `lgbm` - 0.01, same seeds 0-4, default LightGBM of the main tables)
    for every Stage D and post hoc variant: the counts quoted in the v5 abstract and the Stage D paragraphs. Prints and writes DRAFT/V5_WITHIN_COUNTS.txt."""
    load()
    df = ALL_ROWS
    names = ['chemberta_ecfp', 'chemberta_desc', 'chemberta_only_ck_mlm77', 'chemberta_only_ck_mtr77', 'chemberta_only_ck_pubchem10m',
             'post_ecfp_mlp', 'post_ecfp_mlp_long', 'lgbm_ecfp', 'lgbm_desc']
    lines = ['# Rule F definition: variant is "within 0.01 of LightGBM" in a setting iff mean ROC-AUC(variant) >= mean ROC-AUC(lgbm) - 0.01 (Set A, seeds 0-4 on both sides, lgbm = the default LightGBM of the main tables).',
             f'# results: {RESULTS.name}; extra: {EXTRA.name if EXTRA else None}; computed by paper1_tables.py --within']
    for m in names:
        ds, n = [], 0
        for sc, sp in SET_A_CELLS:
            a, b = float(vals(df, m, sc, sp).mean()), float(vals(df, 'lgbm', sc, sp).mean())
            ok = a >= b - 0.01
            n += ok; ds.append(f'{SCHEME_TAG[sc]}/{sp} {a - b:+.4f} {"in" if ok else "out"}')
        lines.append(f'WITHIN {m}: {n} of 4 settings within 0.01 of LightGBM  [{"; ".join(ds)}]')
    out = '\n'.join(lines) + '\n'
    print(out)
    (DRAFT / 'V5_WITHIN_COUNTS.txt').write_text(out)


def finish_j0(rep, tex):
    out = rep.text()
    print(out)
    (OUT / 'PAPER1_J0_CHECK.txt').write_text(out)
    stop = DRAFT / 'V5_J0_STOP.md'
    if rep.failed or not tex:
        stop.write_text('# V5 J0 STOP\n\nAt least one pre-flight or outcome gate failed. No gate was adjusted and no .tex was written.\n\n```\n' + out + '```\n')
        sys.exit(1)
    if stop.exists():
        stop.unlink()
    for name, t in tex.items():
        (OUT / name).write_text(t)
    print('wrote ' + ', '.join(tex))


# ---- outcome gates (fixed in advance; never edited to pass) -------------------------------

def gates(df, rep):
    if K['legacy'] != 5:
        rep.note('[NOTE] numeric range gates T-A, T-B, T-E (GINE and GAT-GCN) DROPPED at %d seeds: they are ranges around the five-seed means (seeds 0-4) '
                 'and cannot hold for a different seed set; no replacement ranges are derived from these results. G1 (byte-for-byte regression at --max-seed 4) '
                 'replaces them as the proof that the right columns are read.' % K['legacy'])
        return
    A = ('legacy', FOLD, 'random')
    B = ('legacy', DROP, 'scaffold')
    tol = 0.002

    # GINE regression checks: the original Prompt A gates, unchanged.
    for m, target in (('gated_fusion', 0.821), ('lgbm', 0.845)):
        mu, _ = mean_sd(seed_values(df, *A, m, 'accuracy'))
        rep.in_range(f'T-A GINE {m} accuracy = {target}', mu, round(target - tol, 3), round(target + tol, 3))
    dm, p = paired(seed_values(df, *A, 'gated_fusion', 'accuracy'), seed_values(df, *A, 'lgbm', 'accuracy'))
    rep.in_range('T-A GINE paired gated-lgbm accuracy diff = -0.024', dm, -0.026, -0.022)
    rep.in_range('T-A GINE paired gated-lgbm accuracy p', p, 0.002, 0.004)
    for m, target in (('gated_fusion', 0.805), ('lgbm', 0.833), ('svm', 0.838)):
        mu, _ = mean_sd(seed_values(df, *B, m, 'bal_acc'))
        rep.in_range(f'T-B GINE {m} balanced accuracy = {target}', mu, round(target - tol, 3), round(target + tol, 3))
    _, p = paired(seed_values(df, *B, 'gated_fusion', 'bal_acc'), seed_values(df, *B, 'lgbm', 'bal_acc'))
    rep.in_range('T-B GINE p(gated vs lgbm), balanced accuracy', p, 0.010, 0.014)
    for setting in LEGACY_SETTINGS:
        gg, gb = gate_stats(df, setting, 'gated_fusion')
        tag = ', '.join((setting[0], SCHEME_TAG[setting[1]], setting[2]))
        rep.in_range(f'T-E GINE gate_gnn [{tag}]', float(gg.mean()), 0.40, 0.53)
        rep.in_range(f'T-E GINE gate_bert [{tag}]', float(gb.mean()), 0.32, 0.38)

    # GAT-GCN gates, agreed 2026-10-28 (GATGCN_RESULTS.md section 5.3).
    g = 'gatgcn_oh_gated'
    mu, _ = mean_sd(seed_values(df, *A, g, 'accuracy'))
    rep.in_range('T-A GAT-GCN gated accuracy = 0.827', mu, 0.825, 0.829)
    mu, _ = mean_sd(seed_values(df, *A, 'lgbm', 'accuracy'))
    rep.in_range('T-A lgbm accuracy = 0.845', mu, 0.843, 0.847)
    dm, p = paired(seed_values(df, *A, g, 'accuracy'), seed_values(df, *A, 'lgbm', 'accuracy'))
    rep.in_range('T-A GAT-GCN paired gated-lgbm accuracy diff = -0.018', dm, -0.020, -0.016)
    rep.check('T-A GAT-GCN paired gated-lgbm accuracy p < 0.001', p < 0.001, f'{p:.5f}')
    for m, target in ((g, 0.805), ('lgbm', 0.833), ('svm', 0.838)):
        mu, _ = mean_sd(seed_values(df, *B, m, 'bal_acc'))
        rep.in_range(f'T-B {m} balanced accuracy = {target}', mu, round(target - tol, 3), round(target + tol, 3))
    _, p = paired(seed_values(df, *B, g, 'bal_acc'), seed_values(df, *B, 'lgbm', 'bal_acc'))
    rep.in_range('T-B GAT-GCN p(gated vs lgbm), balanced accuracy', p, 0.060, 0.068)
    for setting in LEGACY_SETTINGS:
        gg, gb = gate_stats(df, setting, g)
        tag = ', '.join((setting[0], SCHEME_TAG[setting[1]], setting[2]))
        rep.in_range(f'T-E GAT-GCN gate_gnn [{tag}]', float(gg.mean()), 0.29, 0.32)
        rep.in_range(f'T-E GAT-GCN gate_bert [{tag}]', float(gb.mean()), 0.34, 0.39)


def sanity(df, rep):
    """Same test set behind every pair we compare: n must match across models per seed."""
    ok = True
    for setting in ALL_SETTINGS:
        ref = seed_values(df, *setting, 'majority', 'n')
        for m in MODELS[1:]:
            if complete(df, setting, m):
                ok &= ref.equals(seed_values(df, *setting, m, 'n'))
    rep.check('[G3] identical test-set n per seed across models (all 8 settings)', ok, 'paired comparisons share test sets')


PART_NAMES = ['protocol', 'scaffold', 'ablation', 'sensitivity', 'gates', 'grid', 'branch', 'diag', 'remedy', 'checks', 'trainonly']


def main():
    if J0:
        return main_j0()
    if WITHIN:
        return main_within()
    if STAGE_E:
        return main_stage_e()
    df = load()
    set_k(df)
    rep = Report()
    if preflight(df, rep):
        sanity(df, rep)
        gates(df, rep)
        A = ('legacy', FOLD, 'random')
        B = ('legacy', DROP, 'scaffold')
        parts = [
            perf_table(df, A, 'tab:p1-protocol',
                       "Random split, intermediates folded into the inactive class.", GNN_NOTE),
            perf_table(df, B, 'tab:p1-scaffold',
                       'Scaffold split, intermediates dropped.'),
            ablation_table(df, [A, B], 'tab:p1-ablation'),
            sensitivity_table(df, 'tab:p1-sensitivity'),
            gate_table(df, 'tab:p1-gates'),
            grid_table(df, 'tab:p1-grid'),
            branch_table(df, 'tab:p1-branch'),
            diag_table(df, 'tab:p1-diag'),
            remedy_table(df, 'tab:p1-remedy'),
            checks_table(df, 'tab:p1-checks'),
            trainonly_table(df, 'tab:p1-trainonly'),
        ]
        tex = ('% Generated by bace1-benchmark/src/paper1_tables.py from results/results.jsonl. '
               'Do not edit.\n\n' + '\n'.join(parts))
        rep.check('no NaN in emitted tables', 'nan' not in tex.lower(), f'{len(tex)} characters of LaTeX')
        if REGRESS is not None:
            same = REGRESS.read_text() == tex
            rep.check(f'[G1] regression: paired tables.tex equals {REGRESS} byte for byte', same, f'{len(tex)} vs {len(REGRESS.read_text())} characters')
            if not same: (OUT / 'paper1_tables.candidate.tex').write_text(tex)
        if not rep.failed:
            TEX.write_text(tex)
            rep.note(f'wrote {TEX}')
            for name, part in zip(PART_NAMES, parts):      # one file per table, for \\input
                (TEX.parent / f'paper1_{name}.tex').write_text(part)
            rep.note('wrote ' + ', '.join(f'paper1_{n}.tex' for n in PART_NAMES))
    out = rep.text()
    print(out)
    CHECK.write_text(out)
    if rep.failed:
        STOP.write_text('# PAPER1_TABLES STOP\n\nAt least one pre-flight or outcome gate failed. '
                        'No gate was adjusted and no .tex was written.\n\n```\n' + out + '```\n')
        sys.exit(1)
    if STOP.exists():
        STOP.unlink()


if __name__ == '__main__':
    main()
