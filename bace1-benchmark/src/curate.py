#!/usr/bin/env python
"""Rebuild the BACE1 bioactivity benchmark from ChEMBL as a scripted, auditable pipeline.

Every step logs how many compounds it removed.  Emits curated.csv, provenance.json,
folds.csv (fixed scaffold folds so other groups reproduce our exact splits) and
dataset_stats.md.
"""
import argparse, json, os, sys, time, urllib.request, urllib.parse, hashlib
from collections import defaultdict, Counter
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

TARGET = 'CHEMBL4822'          # human beta-secretase 1 (BACE1)
BASE = 'https://www.ebi.ac.uk/chembl/api/data'
LOG = []

def step(name, before, after, note=''):
    LOG.append(dict(step=name, before=before, after=after, removed=before-after, note=note))
    print(f"[{name:28s}] {before:6d} -> {after:6d}  (-{before-after}) {note}", flush=True)

def fetch(limit=None):
    """Page through ChEMBL IC50 activities for the target."""
    rows, offset, page = [], 0, 1000
    while True:
        q = urllib.parse.urlencode(dict(target_chembl_id=TARGET, standard_type='IC50',
                                        limit=page, offset=offset, format='json'))
        url = f'{BASE}/activity?{q}'
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    d = json.load(r); break
            except Exception as e:
                if attempt == 4: raise
                time.sleep(3 * (attempt + 1))
        acts = d.get('activities', [])
        rows += acts
        print(f"  fetched {len(rows)}", flush=True)
        if len(acts) < page or (limit and len(rows) >= limit): break
        offset += page
    return pd.DataFrame(rows)

def chembl_version():
    try:
        with urllib.request.urlopen(f'{BASE}/status?format=json', timeout=60) as r:
            return json.load(r)
    except Exception:
        return {}

_norm = rdMolStandardize.Normalizer()
_lfc  = rdMolStandardize.LargestFragmentChooser()
_unch = rdMolStandardize.Uncharger()
def standardize(smi):
    """Salt strip -> normalize -> neutralize -> canonical SMILES + InChIKey."""
    m = Chem.MolFromSmiles(smi)
    if m is None: return None, None
    try:
        m = _lfc.choose(_norm.normalize(m))       # strip salts/solvents, normalize groups
        m = _unch.uncharge(m)                     # neutralize
        Chem.SanitizeMol(m)
    except Exception:
        return None, None
    return Chem.MolToSmiles(m), Chem.MolToInchiKey(m)

def scaffold_folds(smiles, k=5, seed=0):
    g = defaultdict(list)
    for i, s in enumerate(smiles):
        try: key = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
        except Exception: key = ''
        g[key].append(i)
    groups = sorted(g.values(), key=lambda x: -len(x))
    rng = np.random.RandomState(seed); rng.shuffle(groups)
    sizes = [0]*k; fold = np.full(len(smiles), -1)
    for grp in groups:                           # greedy: smallest fold first
        j = int(np.argmin(sizes))
        for i in grp: fold[i] = j
        sizes[j] += len(grp)
    return fold, g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--active-cut', type=float, default=6.0)
    ap.add_argument('--inactive-cut', type=float, default=5.0)
    ap.add_argument('--cache', default='chembl_raw.csv')
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()

    if os.path.exists(a.cache):
        raw = pd.read_csv(a.cache, low_memory=False); print(f"[cache] {len(raw)} rows")
    else:
        raw = fetch(a.limit); raw.to_csv(a.cache, index=False)
    n0 = len(raw); step('fetched IC50 activities', n0, n0, f'target={TARGET}')

    d = raw[raw['standard_units'] == 'nM']
    step('units == nM', n0, len(d))
    # Censored measurements carry real information for a CLASSIFICATION task:
    # "IC50 > 10000 nM" is strong evidence of inactivity.  Discarding them throws away
    # exactly the inactives this target is short of, so keep the informative ones.
    n = len(d)
    val = pd.to_numeric(d['standard_value'], errors='coerce')
    rel = d['standard_relation'].fillna('=')
    inact_nM = 10 ** (9 - a.inactive_cut)      # pIC50 <= inactive_cut
    act_nM = 10 ** (9 - a.active_cut)
    keep = (rel == '=') | ((rel.isin(['>', '>='])) & (val >= inact_nM)) \
                        | ((rel.isin(['<', '<='])) & (val <= act_nM))
    d = d[keep].copy(); d['censored'] = rel[keep] != '='
    step('usable relation', n, len(d),
         f'kept {int(d.censored.sum())} censored records that are informative')
    n = len(d); d = d[pd.to_numeric(d['standard_value'], errors='coerce').notna()]
    d = d[pd.to_numeric(d['standard_value']) > 0]
    step('valid positive value', n, len(d))
    n = len(d); d = d[d['canonical_smiles'].notna()]
    step('has SMILES', n, len(d))

    std = [standardize(s) for s in d['canonical_smiles']]
    d = d.assign(std_smiles=[x[0] for x in std], inchikey=[x[1] for x in std])
    n = len(d); d = d[d['std_smiles'].notna()]
    step('standardized OK', n, len(d), 'salt strip, normalize, neutralize')

    d['pIC50'] = 9 - np.log10(pd.to_numeric(d['standard_value']))

    # aggregate replicates by median; flag disagreement
    g = d.groupby('inchikey')
    agg = g.agg(pIC50=('pIC50', 'median'), n_meas=('pIC50', 'size'),
                n_censored=('censored', 'sum'),
                spread=('pIC50', lambda x: float(x.max()-x.min())),
                std_smiles=('std_smiles', 'first'),
                molecule_chembl_id=('molecule_chembl_id', 'first')).reset_index()
    step('dedup by InChIKey', len(d), len(agg), 'replicates -> median pIC50')
    noisy = int((agg['spread'] > 1.0).sum())
    print(f"  flagged {noisy} compounds whose replicates disagree by >1 log unit")

    agg['class'] = np.where(agg.pIC50 >= a.active_cut, 'active',
                    np.where(agg.pIC50 <= a.inactive_cut, 'inactive', 'intermediate'))
    agg['replicate_disagreement'] = agg['spread'] > 1.0

    fold, groups = scaffold_folds(agg['std_smiles'].tolist(), k=5, seed=0)
    agg['scaffold_fold'] = fold
    agg.to_csv('curated.csv', index=False)
    pd.DataFrame(dict(molecule_chembl_id=agg.molecule_chembl_id,
                      inchikey=agg.inchikey, fold=fold)).to_csv('folds.csv', index=False)

    ver = chembl_version()
    json.dump(dict(target=TARGET, chembl_status=ver, retrieved=time.strftime('%Y-%m-%d'),
                   active_cut=a.active_cut, inactive_cut=a.inactive_cut, steps=LOG,
                   n_final=len(agg), sha256_curated=hashlib.sha256(
                       open('curated.csv','rb').read()).hexdigest()),
              open('provenance.json','w'), indent=2)

    cls = agg['class'].value_counts().to_dict()
    gs = sorted((len(v) for v in groups.values()), reverse=True)
    singles = sum(1 for s in gs if s == 1)
    with open('dataset_stats.md', 'w') as f:
        f.write(f"# BACE1 benchmark ({TARGET})\n\n")
        f.write(f"- compounds: **{len(agg)}**\n")
        f.write(f"- class balance: {cls}\n")
        f.write(f"- distinct Bemis-Murcko scaffolds: **{len(groups)}**\n")
        f.write(f"- largest scaffold group: **{gs[0]}** ({gs[0]/len(agg):.1%} of set)\n")
        f.write(f"- singleton scaffolds: **{singles}** ({singles/len(agg):.1%} of compounds)\n")
        f.write(f"- replicate disagreement >1 log unit: **{noisy}**\n")
        f.write(f"- compounds with any censored measurement: **{int((agg.n_censored>0).sum())}**\n\n")
        f.write("## Curation log\n\n| step | before | after | removed |\n|---|---|---|---|\n")
        for s in LOG: f.write(f"| {s['step']} | {s['before']} | {s['after']} | {s['removed']} |\n")
    print(open('dataset_stats.md').read())

if __name__ == '__main__':
    main()
