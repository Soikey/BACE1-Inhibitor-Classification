#!/usr/bin/env python
"""Write the train/validation/test partition of every compound for every split the paper used.

Output: results/frozen/splits_v5.csv, one row per
(dataset, scheme, split, seed, molecule_chembl_id, partition), partition in {train, val, test}.
  dataset: 'legacy' = Set A (seeds 0-9), 'rebuilt' = Set B (seeds 0-4)
  scheme : intermediate_as_inactive (fold) | drop_intermediate (drop)
  split  : random (stratified) | scaffold (per-seed shuffled Bemis-Murcko groups)
The partitions come from bench.load and bench.split, called exactly as src/bench.py calls them (CPU, RDKit only).
After writing, the test-set size of every (dataset, scheme, split, seed) cell is compared with the `n` column of the
frozen results (majority rows; every model shares the test set), three random cells are printed, and the script
exits 1 if any cell disagrees.

Usage (repo or package root):  python src/export_splits.py [--results results/frozen/results_v5_stageE.jsonl] [--out results/frozen/splits_v5.csv]
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bench

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=str(ROOT / 'results/frozen/results_v5_stageE.jsonl'))
ap.add_argument('--out', default=str(ROOT / 'results/frozen/splits_v5.csv'))
a = ap.parse_args()

DATASETS = {'legacy': (ROOT / 'data/bace1_bioactivity_data_curated.csv', range(10)),
            'rebuilt': (ROOT / 'data/curated.csv', range(5))}
SCHEMES = ['intermediate_as_inactive', 'drop_intermediate']
KINDS = ['random', 'scaffold']
PART = np.array(['train', 'val', 'test'])

frames, sizes = [], {}
for tag, (csv, seeds) in DATASETS.items():
    bench.CSV = str(csv)                       # bench.load reads this module global (bench.py sets it from BACE_DATA)
    for scheme in SCHEMES:
        df = bench.load(scheme)
        ids = df['molecule_chembl_id'].tolist()
        assert len(set(ids)) == len(ids), f'duplicate compound identifiers in {tag}/{scheme}'
        smiles, y = df['canonical_smiles'].tolist(), df['y'].values
        for kind in KINDS:
            for seed in seeds:
                tr, va, te = bench.split(smiles, y, kind, seed)
                lab = np.full(len(ids), -1)
                lab[tr], lab[va], lab[te] = 0, 1, 2
                assert (lab >= 0).all() and len(tr) + len(va) + len(te) == len(ids), 'partition is not exhaustive'
                frames.append(pd.DataFrame(dict(dataset=tag, scheme=scheme, split=kind, seed=seed,
                                                molecule_chembl_id=ids, partition=PART[lab])))
                sizes[(tag, scheme, kind, seed)] = len(te)
        print(f'[{tag}] {scheme}: {len(ids)} compounds', flush=True)
out = pd.concat(frames, ignore_index=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
print(f'wrote {a.out}: {len(out)} rows, {len(sizes)} cells')

# spot check against the frozen results: test n per cell
res = pd.DataFrame(map(json.loads, open(a.results)))
res['dataset'] = res['dataset'].fillna('legacy').replace({'': 'legacy'}) if 'dataset' in res else 'legacy'
nn = res[res.model == 'majority'].groupby(['dataset', 'scheme', 'split', 'seed'])['n'].agg(['min', 'max'])
assert (nn['min'] == nn['max']).all(), 'majority rows disagree on n within a cell'
frozen_n = nn['min'].to_dict()
bad = []
for k, v in sizes.items():
    if k in frozen_n and frozen_n[k] != v: bad.append((k, v, frozen_n[k]))
missing = [k for k in sizes if k not in frozen_n]
print('\nspot check, test-set size per seed (splits_v5.csv vs `n` of the frozen results):')
random.seed(0)
for k in random.sample(sorted(sizes), 3):
    print(f'  {k}: exported {sizes[k]}  frozen n {frozen_n.get(k)}  {"MATCH" if frozen_n.get(k) == sizes[k] else "MISMATCH"}')
print(f'all cells: {len(sizes) - len(missing) - len(bad)} match, {len(bad)} mismatch, {len(missing)} without a frozen majority row')
for b in bad: print('  MISMATCH', b)
for m in missing: print('  no frozen row for', m)
sys.exit(1 if bad or missing else 0)
