#!/usr/bin/env python
"""Machine-readable summaries of the frozen results, for reuse.

Reads results/frozen/results_v5_stageE.jsonl (every v5 run: one row per dataset, label scheme, split, model and seed) and writes, to results/:
  per_run_results.csv     one row per run: accuracy, balanced accuracy, ROC-AUC, PR-AUC, MCC, F1 and the test-set size
  summary_by_model.csv    mean, s.d. (ddof 1) and number of seeds per (dataset, label scheme, split, model) for accuracy, balanced accuracy, ROC-AUC and MCC
Dataset names: Set A (internal name `legacy`), Set B (`rebuilt`); label schemes: fold (`intermediate_as_inactive`) and drop (`drop_intermediate`).
Rows whose model name ends in `_tuned` are the validation-selected configuration of that model family; the other rows use default settings.
Usage (from bace1-benchmark/):  python src/summarise_results.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_json(ROOT / 'results' / 'frozen' / 'results_v5_stageE.jsonl', lines=True)
d['dataset'] = d['dataset'].fillna('legacy').replace({'': 'legacy', 'legacy': 'Set A', 'rebuilt': 'Set B'})
d['label_scheme'] = d['scheme'].replace({'intermediate_as_inactive': 'fold', 'drop_intermediate': 'drop'})
d = d.rename(columns={'bal_acc': 'balanced_accuracy', 'n': 'n_test'})
per = d[['dataset', 'label_scheme', 'split', 'model', 'seed', 'accuracy', 'balanced_accuracy', 'roc_auc', 'pr_auc', 'mcc', 'f1', 'n_test']]
per = per.sort_values(['dataset', 'label_scheme', 'split', 'model', 'seed']).round(6)
per.to_csv(ROOT / 'results' / 'per_run_results.csv', index=False)
g = per.groupby(['dataset', 'label_scheme', 'split', 'model'])
rows = g.size().rename('n_seeds').to_frame()
for m in ('accuracy', 'balanced_accuracy', 'roc_auc', 'mcc'):
    rows[m + '_mean'] = g[m].mean(); rows[m + '_sd'] = g[m].std(ddof=1)
rows.round(6).reset_index().to_csv(ROOT / 'results' / 'summary_by_model.csv', index=False)
print(f'wrote {len(per)} runs and {len(rows)} model summaries to {ROOT / "results"}')
