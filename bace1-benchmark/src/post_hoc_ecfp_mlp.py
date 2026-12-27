#!/usr/bin/env python
"""POST HOC control for v5 Stage D (D4): a plain fingerprint network with NO ChemBERTa.

Status: post hoc.  This is NOT one of the pre-declared Stage D rules (PAPER1_V5_STAGE_D_RULES.md section 0 forbids adding variants after
a Stage D result was seen) and carries no rule or verdict; it is reported, if at all, under a "post hoc" label.  It was motivated by the
Stage D result that `chemberta_ecfp` closes most of the gap to LightGBM: how much of that is the fingerprint alone?  An earlier exploratory
run (scikit-learn early stopping on an internal 12% split, up to 200 iterations; scratch code, not kept) gave the same picture; this script
fixes protocol parity with the Stage D variants before the numbers it writes were looked at.

Model: MLP on the ECFP4 bits, preprocessed EXACTLY as in D4 (`bench.feature_block(..., 'ecfp')`: training-split statistics, zero-variance
columns dropped, standardised, clipped to +-5), layers n_feat -> 64 -> 128 -> 2 with ReLU (the D4 variant's ECFP branch and head, without the
768-d ChemBERTa vector), Adam lr 1e-3, batch 64, scikit-learn defaults otherwise (L2 alpha 1e-4, no dropout, no LR scheduler: differences from
the torch runs).  One epoch = one `partial_fit` pass over the 70% training split; the epoch with the best VALIDATION ROC-AUC is kept
(the test split is read once, at that epoch).
  primary      `post_ecfp_mlp`        at most 20 epochs, patience 5   (the D protocol)
  sensitivity  `post_ecfp_mlp_long`   at most 100 epochs, patience 10 (reported alongside, not chosen between)
Set A, four settings, seeds 0-4 (the Stage D comparators exist for these seeds).  Rows are written to a NEW file
(default results/frozen/results_v5_posthoc.jsonl; refuses to overwrite without --force).  CPU only.

Usage (from bace1-benchmark/):  python src/post_hoc_ecfp_mlp.py            then it prints paired comparisons (no verdicts)
"""
import argparse, json, time, copy, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
import bench

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ['intermediate_as_inactive', 'drop_intermediate']
SPLITS = ['random', 'scaffold']
PROTOCOLS = {'post_ecfp_mlp': (20, 5), 'post_ecfp_mlp_long': (100, 10)}


def fit_select(Z, y, tr, va, seed, max_epochs, patience):
    m = MLPClassifier(hidden_layer_sizes=(64, 128), activation='relu', solver='adam', learning_rate_init=1e-3,
                      batch_size=64, random_state=seed)
    best, best_ep, bad, snap = -1.0, -1, 0, None
    for ep in range(max_epochs):
        m.partial_fit(Z[tr], y[tr], classes=[0, 1])
        auc = roc_auc_score(y[va], m.predict_proba(Z[va])[:, 1])
        if auc > best:
            best, best_ep, bad = auc, ep + 1, 0
            snap = (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_))
        else:
            bad += 1
            if bad >= patience: break
    m.coefs_, m.intercepts_ = snap
    return m, best, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'frozen' / 'results_v5_posthoc.jsonl'))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--stage-d', default=str(ROOT / 'results' / 'frozen' / 'results_v5_stageE.jsonl'))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        sys.exit(f'{out} exists; refusing to overwrite (use --force)')
    seeds = [int(s) for s in a.seeds.split(',')]
    rows = []
    t0 = time.time()
    for sc in SCHEMES:
        df = bench.load(sc); smiles = df['canonical_smiles'].tolist(); y = df['y'].values
        X = bench.featurize(smiles)
        for sp in SPLITS:
            for sd in seeds:
                tr, va, te = bench.split(smiles, y, sp, sd)
                Z = bench.feature_block(X, tr, 'ecfp')
                for name, (E, P) in PROTOCOLS.items():
                    m, vauc, bep = fit_select(Z, y, tr, va, sd, E, P)
                    r = bench.metrics(y[te], m.predict_proba(Z[te])[:, 1])
                    r.update(model=name, scheme=sc, split=sp, seed=sd, dataset='legacy', val_auc=float(vauc), best_epoch=int(bep),
                             n_feat=int(Z.shape[1]), secs=round(time.time() - t0, 1))
                    rows.append(r)
            print(f'  done {sc} {sp} ({time.time() - t0:.0f}s)', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    print(f'wrote {len(rows)} rows to {out}')
    compare(pd.DataFrame(rows), a.stage_d, seeds)


def compare(P, stage_d, seeds):
    R = pd.read_json(stage_d, lines=True)
    R['dataset'] = R.dataset.fillna('legacy').replace({'': 'legacy'}); R = R[(R.dataset == 'legacy') & (R.seed.isin(seeds))]
    ref = lambda m, sc, sp: R[(R.model == m) & (R.scheme == sc) & (R.split == sp)].sort_values('seed').roc_auc.to_numpy()
    print('\nPOST HOC, descriptive only (test ROC-AUC, Set A, seeds %s; paired two-sided t-tests, unadjusted; no rule, no verdict)' % seeds)
    for name in PROTOCOLS:
        print(f'\n  {name}')
        for sc in SCHEMES:
            for sp in SPLITS:
                a = P[(P.model == name) & (P.scheme == sc) & (P.split == sp)].sort_values('seed').roc_auc.to_numpy()
                s = f'    {sc[:4]}/{sp:8s} {a.mean():.4f}'
                for m in ('chemberta_ecfp', 'chemberta_only', 'lgbm_ecfp', 'lgbm'):
                    b = ref(m, sc, sp)
                    s += f' | vs {m} {a.mean() - b.mean():+.4f} (p={stats.ttest_rel(a, b).pvalue:.3f})'
                print(s)
    print('\n  reference means: ' + '; '.join(
        f'{sc[:4]}/{sp}: ' + ' '.join(f'{m}={ref(m, sc, sp).mean():.4f}' for m in ('chemberta_ecfp', 'chemberta_only', 'lgbm_ecfp', 'lgbm'))
        for sc in SCHEMES for sp in SPLITS))


if __name__ == '__main__':
    main()
