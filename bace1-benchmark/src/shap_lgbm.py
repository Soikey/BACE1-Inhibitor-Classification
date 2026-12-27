#!/usr/bin/env python
"""Exact TreeSHAP attribution of the LightGBM baseline (ECFP4-2048 + RDKit descriptors, same settings and 80% fit set as `lgbm`).

No `shap` package needed: LightGBM computes TreeSHAP itself (`predict(..., pred_contrib=True)`), in log-odds of 'active'.
Per setting (scheme x split) and seed it writes, to results/shap/<scheme>_<split>/ :
  global_features.csv  mean |SHAP| per feature (mean over seeds), family, direction, and for ECFP bits an example fragment
  global_top.png       bar chart of the top features
  molecules.csv + mol_*.svg   test compounds (confident actives/inactives and the worst errors) with atoms of the
                       substructures that push towards active (green) or inactive (red), seed 0 only
  smarts.csv           exploratory SMARTS groups: how many compounds, active rate, mean predicted P(active) on test
  summary.json         family shares, additivity check, rank stability across seeds (Spearman, top-k overlap)
Descriptive only; no pre-declared gate. ECFP bits are hashed, so one bit can stand for several fragments (the example shown is the
first one found), and attributions explain this model, not the chemistry. Usage:
  python src/shap_lgbm.py --scheme intermediate_as_inactive --split random --seeds 0,1,2
"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
import bench

ROOT = Path(__file__).resolve().parents[1]
SMARTS = {   # exploratory groups; a medicinal chemist should check them before any statement is made
    'amidine/guanidine-like (N-C=N, not amide-N)': '[#7;!$([#7]C=O)]-[#6;X3](=[#7;X2])',
    'amino on C=N / aromatic N (NH2-C=N)': '[NX3;H2]-[#6;X3]=,:[#7]',
    'aryl halide': 'c[F,Cl,Br,I]',
    'sulfonamide': 'S(=O)(=O)N',
    'carboxamide': '[CX3](=O)[NX3]',
}


def fit_contribs(X, y, tr, va, te, seed):
    mdl = bench._LGB(seed)
    mdl.set_params(n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', -1)))   # n_jobs=-1 oversubscribes a shared node; results unchanged
    mdl.fit(X[np.concatenate([tr, va])], y[np.concatenate([tr, va])])
    C = mdl.booster_.predict(X[te], pred_contrib=True)               # (n, F+1); last column = expected value
    raw = mdl.predict(X[te], raw_score=True)
    return mdl, C[:, :-1], C[:, -1], float(np.abs(C.sum(1) - raw).max()), mdl.predict_proba(X[te])[:, 1]


def fragment(m, atom, radius):
    env = Chem.FindAtomEnvironmentOfRadiusN(m, radius, atom) if radius > 0 else ()
    atoms = {atom} | {a for b in env for a in (m.GetBondWithIdx(b).GetBeginAtomIdx(), m.GetBondWithIdx(b).GetEndAtomIdx())}
    kw = dict(atomsToUse=sorted(atoms), bondsToUse=list(env) or None, canonical=True)
    try:
        return atoms, Chem.MolFragmentToSmiles(m, rootedAtAtom=atom, **kw)
    except RuntimeError:        # RDKit 2026.03 refuses a rooted atom when the atom set is not one connected fragment
        return atoms, Chem.MolFragmentToSmiles(m, **kw)


def bit_info(m):
    info = {}
    AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048, bitInfo=info)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scheme', default='intermediate_as_inactive', choices=['drop_intermediate', 'intermediate_as_inactive'])
    ap.add_argument('--split', default='random', choices=['random', 'scaffold'])
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--topk', type=int, default=20)
    a = ap.parse_args()
    out = ROOT / 'results' / 'shap' / f'{a.scheme}_{a.split}'; out.mkdir(parents=True, exist_ok=True)
    df = bench.load(a.scheme); smiles, y = df['canonical_smiles'].tolist(), df['y'].values
    X = bench.featurize(smiles)
    names = [f'ecfp_{i}' for i in range(2048)] + [d[0] for d in Descriptors._descList]
    seeds = [int(s) for s in a.seeds.split(',')]
    mean_abs, add_err, first = [], 0.0, None
    for sd in seeds:
        tr, va, te = bench.split(smiles, y, a.split, sd)
        mdl, S, base, err, p = fit_contribs(X, y, tr, va, te, sd)
        mean_abs.append(np.abs(S).mean(0)); add_err = max(add_err, err)
        print(f'[seed {sd}] n_test={len(te)} additivity error {err:.2e} test acc {(((p >= .5) == y[te]).mean()):.3f}', flush=True)
        if first is None: first = (te, S, float(base[0]), p)
    te, S, base, p = first; M = np.mean(mean_abs, 0)
    # global table (direction from the first seed's test set)
    ecfp_on = X[te, :2048] > 0
    rows = []
    for j in np.argsort(-M)[:200]:
        if j < 2048:
            n = int(ecfp_on[:, j].sum()); d = float(S[ecfp_on[:, j], j].mean()) if n >= 5 else np.nan
        else:
            n = len(te); d = float(stats.spearmanr(X[te, j], S[:, j]).correlation)
        rows.append(dict(feature=names[j], family='ECFP bit' if j < 2048 else 'descriptor', mean_abs_shap=M[j],
                         n_test_with_bit=n if j < 2048 else np.nan,
                         direction=d))   # ECFP: mean SHAP when the bit is set (+ = towards active); descriptor: Spearman(value, SHAP)
    G = pd.DataFrame(rows)
    # example fragment for the top ECFP bits: first molecule (any split) that contains the bit
    want = {int(f[5:]) for f in G[G.family == 'ECFP bit'].feature.head(args_k(a)).tolist()}
    frag = {}
    for i, s in enumerate(smiles):
        if not want - set(frag): break
        m = Chem.MolFromSmiles(s)
        for b, v in bit_info(m).items():
            if b in want and b not in frag:
                frag[b] = fragment(m, *v[0])[1] + f'  (r={v[0][1]}, {df.molecule_chembl_id.iloc[i]})'
    G['example_fragment'] = [frag.get(int(f[5:]), '') if f.startswith('ecfp_') else '' for f in G.feature]
    G.to_csv(out / 'global_features.csv', index=False)
    fam = {'ECFP bits': float(M[:2048].sum() / M.sum()), 'descriptors': float(M[2048:].sum() / M.sum())}
    # stability across seeds
    stab = {}
    if len(seeds) > 1:
        rho = [stats.spearmanr(mean_abs[i], mean_abs[j]).correlation for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
        tops = [set(np.argsort(-m)[:a.topk]) for m in mean_abs]
        ov = [len(tops[i] & tops[j]) / a.topk for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
        stab = dict(spearman_mean_abs_shap=float(np.mean(rho)), topk_overlap=float(np.mean(ov)), k=a.topk)
    json.dump(dict(scheme=a.scheme, split=a.split, seeds=seeds, share_of_total_abs_shap=fam, additivity_max_abs_error=add_err,
                   stability=stab, expected_value_logodds_seed0=base), open(out / 'summary.json', 'w'), indent=2)
    print(json.dumps(dict(share=fam, stability=stab, additivity=add_err)), flush=True)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        T = G.head(a.topk)[::-1]
        plt.figure(figsize=(6, 0.28 * len(T) + 1))
        plt.barh(T.feature, T.mean_abs_shap, color=['#c0504d' if f == 'ECFP bit' else '#4f81bd' for f in T.family])
        plt.xlabel('mean |SHAP| (log-odds of active)'); plt.title(f'LightGBM, {a.scheme}, {a.split} split'); plt.tight_layout()
        plt.savefig(out / 'global_top.png', dpi=200); plt.close()
    except Exception as e:                                          # plotting is optional
        print('plot skipped:', e)
    # local: confident actives / inactives and the worst errors
    yt = y[te]; order = np.argsort(p)
    pick = {'active_confident': [i for i in order[::-1] if yt[i] == 1][:3], 'inactive_confident': [i for i in order if yt[i] == 0][:3],
            'missed_active': [i for i in order if yt[i] == 1][:2], 'false_alarm': [i for i in order[::-1] if yt[i] == 0][:2]}
    recs = []
    for kind, idxs in pick.items():
        for i in idxs:
            gi = te[i]; m = Chem.MolFromSmiles(smiles[gi]); score = {}
            for b, v in bit_info(m).items():
                for atom, rad in v:
                    atoms, _ = fragment(m, atom, rad)
                    for at in atoms: score[at] = score.get(at, 0.0) + S[i, b] / len(atoms)
            top = max((abs(v) for v in score.values()), default=1.0) or 1.0
            hl = [at for at, v in score.items() if abs(v) >= 0.25 * top]
            col = {at: ((0.4, 0.8, 0.4) if score[at] > 0 else (0.95, 0.5, 0.5)) for at in hl}
            dr = rdMolDraw2D.MolDraw2DSVG(480, 360)
            dr.DrawMolecule(m, highlightAtoms=hl, highlightAtomColors=col, highlightBonds=[],
                            legend=f'{df.molecule_chembl_id.iloc[gi]}  {kind}  y={yt[i]}  P(active)={p[i]:.2f}')
            dr.FinishDrawing(); (out / f'mol_{kind}_{df.molecule_chembl_id.iloc[gi]}.svg').write_text(dr.GetDrawingText())
            o = np.argsort(S[i])
            f = lambda js: '; '.join(f'{names[j]}={S[i, j]:+.3f}' for j in js)
            recs.append(dict(kind=kind, molecule_chembl_id=df.molecule_chembl_id.iloc[gi], smiles=smiles[gi], y=int(yt[i]),
                             p_active=float(p[i]), top_towards_active=f(o[::-1][:5]), top_towards_inactive=f(o[:5])))
    pd.DataFrame(recs).to_csv(out / 'molecules.csv', index=False)
    # exploratory SMARTS groups
    rows = []
    for name, sm in SMARTS.items():
        q = Chem.MolFromSmarts(sm); hit = np.array([Chem.MolFromSmiles(s).HasSubstructMatch(q) for s in smiles])
        ht = hit[te]
        rows.append(dict(group=name, smarts=sm, n_all=int(hit.sum()), active_rate_all=float(y[hit].mean()) if hit.any() else np.nan,
                         n_test=int(ht.sum()), mean_p_active_test=float(p[ht].mean()) if ht.any() else np.nan))
    pd.DataFrame(rows).to_csv(out / 'smarts.csv', index=False)
    print(f'wrote {out}', flush=True)


def args_k(a):
    return 60          # examples are looked up for the 60 top-ranked ECFP bits


if __name__ == '__main__':
    main()
