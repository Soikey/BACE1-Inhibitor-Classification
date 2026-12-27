#!/usr/bin/env python
"""Nested validation-only random search for the tuned baselines (PAPER1_V5_PLAN.md, rule T1).

Per (model, scheme, split, seed): configurations come from a fixed random search (numpy RandomState(12345),
identical across seeds and settings; config 0 is always the model's current default, draws 1..budget-1 come from
the spaces below, duplicates are redrawn).  Every configuration is trained on the TRAIN split and scored on the
VALIDATION split; the configuration with the best validation ROC-AUC (ties: lower config id) is the one reported.
The test split is never used for selection: `select_best` reads `cfg_id` and `val_roc_auc` only (see --selftest).

  --kind cpu   lgbm (40 configs), rf (40), svm (9 = the whole C x gamma grid).  The chosen config is refitted on
               train+validation (the 80% fit set the default baselines use) and scored on test.  Row model: <m>_tuned.
  --kind deep  chemberta_only (12), gatgcn_oh_gated (12).  Every config is trained with the existing deep.py loop
               (validation early stopping, best-validation checkpoint).  Test metrics and the abl_*/diag_* fields
               are recorded for every config, but the REPORTED row is the config with the best validation ROC-AUC.

Resume: one line per finished config in results/tune/<model>_<scheme>_<split>_<seed>.jsonl (or $BACE_TUNE_DIR);
a restart skips configs already present.  A config that raises is logged with status 'failed' and skipped, never
replaced.  The reported row is appended to $BACE_RESULTS (the per-task shard, results/shard_tune_<kind>_<task>.jsonl).

Task index (--task N): see scripts/run_tune_cpu.slurm and scripts/run_tune_deep.slurm.
"""
import argparse, os, sys, json, time, traceback, tempfile
import numpy as np
import bench

RNG_SEED = 12345
BUDGET = {'lgbm': 40, 'rf': 40, 'svm': 9, 'chemberta_only': 12, 'gatgcn_oh_gated': 12}
CPU_MODELS = ['lgbm', 'rf', 'svm']
DEEP_MODELS = ['chemberta_only', 'gatgcn_oh_gated']
SETTINGS = [(sc, sp) for sc in bench.SCHEMES for sp in bench.SPLITS]       # scheme-major, split-minor (as baseline_tasks)

# ---------------------------------------------------------------- search spaces (authoritative: the T1 task text)
LGBM_SPACE = [('n_estimators', 'choice', [300, 600, 1000]),
              ('learning_rate', 'loguniform', (0.01, 0.2)),
              ('num_leaves', 'choice', [15, 31, 63, 127]),
              ('min_child_samples', 'choice', [5, 10, 20, 40]),
              ('subsample', 'choice', [0.6, 0.8, 1.0]),                   # drawn configs also set subsample_freq=1
              ('colsample_bytree', 'choice', [0.3, 0.5, 0.8, 1.0]),
              ('reg_lambda', 'loguniform', (1e-3, 10.0))]
RF_SPACE = [('max_features', 'choice', ['sqrt', 0.1, 0.3, 0.5]),
            ('min_samples_leaf', 'choice', [1, 2, 3, 5]),
            ('max_depth', 'choice', [None, 20, 40])]                      # n_estimators fixed at the bench default (500)
SVM_GRID = [(C, g) for C in (1, 10, 100) for g in (0.3, 1, 3)]            # gamma = g * 'scale'; whole grid, fixed order
DEEP_SPACE = [('lr_bert', 'choice', [2e-5, 5e-5, 1e-4]),
              ('lr_rest', 'choice', [3e-4, 1e-3, 3e-3]),
              ('dropout', 'choice', [0.1, 0.2, 0.3]),                     # p on EVERY dropout layer, ChemBERTa's own included
              ('weight_decay', 'choice', [0.0, 0.01, 0.05]),
              ('batch_size', 'choice', [32, 64])]
GATED_VARIANTS = ['gatgcn_oh_gated', 'gatgcn_oh_gated_norm', 'gatgcn_oh_gated_auxmd']
# deep.make_runner / torch.optim.AdamW defaults; checked against the source in --selftest (AST) and at run time
DEEP_DEFAULT = {'lr_bert': 2e-5, 'lr_rest': 1e-3, 'dropout': None, 'weight_decay': 0.01, 'batch_size': 64}

def _default_cfg(model):
    """Config 0 = the model's current default, read from the code that defines it (not retyped)."""
    if model == 'lgbm':
        p = bench._LGB(0).get_params()
        return {k: p[k] for k, _, _ in LGBM_SPACE} | {'subsample_freq': p['subsample_freq']}
    if model == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        p = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0).get_params()   # bench.REGISTRY['rf']
        return {k: p[k] for k, _, _ in RF_SPACE}
    if model == 'svm':
        return {'C': 1, 'gamma_mult': 1}
    if model in DEEP_MODELS:
        return dict(DEEP_DEFAULT, variant=model)
    raise ValueError(model)

def _draw(rng, kind, spec):
    if kind == 'choice': return spec[int(rng.randint(len(spec)))]
    lo, hi = spec
    return float(f'{float(np.exp(rng.uniform(np.log(lo), np.log(hi)))):.4g}')

def configs_for(model, budget=None, seed=None):
    """The config list for `model`.  `seed` is accepted only so callers can assert the list does not depend on it."""
    budget = BUDGET[model] if budget is None else budget
    cfg0 = _default_cfg(model)
    if model == 'svm':
        assert budget <= len(SVM_GRID), f'svm budget {budget} > grid {len(SVM_GRID)}'
        cells = [(1, 1)] + [c for c in SVM_GRID if c != (1, 1)]
        return [{'C': C, 'gamma_mult': g} for C, g in cells][:budget]
    space = {'lgbm': LGBM_SPACE, 'rf': RF_SPACE}.get(model, DEEP_SPACE)
    rng = np.random.RandomState(RNG_SEED)
    out, seen = [cfg0], {json.dumps(cfg0, sort_keys=True)}
    tries = 0
    while len(out) < budget:
        tries += 1
        assert tries < 100000, f'{model}: space exhausted before {budget} distinct configs'
        cfg = {name: _draw(rng, kind, spec) for name, kind, spec in space}
        if model == 'lgbm': cfg['subsample_freq'] = 1
        if model == 'gatgcn_oh_gated': cfg['variant'] = GATED_VARIANTS[int(rng.randint(len(GATED_VARIANTS)))]
        if model == 'chemberta_only': cfg['variant'] = model
        k = json.dumps(cfg, sort_keys=True)
        if k in seen: continue                                             # redraw duplicates
        seen.add(k); out.append(cfg)
    return out

# ---------------------------------------------------------------- selection (validation columns only) and resume
SELECT_KEYS = ('cfg_id', 'val_roc_auc')

def select_best(records):
    """Best validation ROC-AUC, ties -> lower cfg_id.  Reads SELECT_KEYS and nothing else (asserted in --selftest)."""
    view = [{k: r[k] for k in SELECT_KEYS} for r in records]
    view = [v for v in view if v['val_roc_auc'] == v['val_roc_auc']]       # drop NaN
    assert view, 'no config with a validation ROC-AUC'
    return min(view, key=lambda v: (-v['val_roc_auc'], v['cfg_id']))['cfg_id']

def tune_dir():
    return os.environ.get('BACE_TUNE_DIR') or os.path.join(os.path.dirname(bench.RESULTS), 'tune')

def log_path(model, scheme, split, seed):
    pre = '' if bench.DATASET == 'legacy' else bench.DATASET + '_'
    return os.path.join(tune_dir(), f'{pre}{model}_{scheme}_{split}_{seed}.jsonl')

def read_log(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                r = json.loads(line)
                old = done.get(r['cfg_id'])
                if old is None or (old['status'] != 'ok' and r['status'] == 'ok'): done[r['cfg_id']] = r   # an ok retry supersedes a failed line
    return done

def append_line(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(json.dumps(rec) + '\n'); fh.flush(); os.fsync(fh.fileno())

def run_with_resume(path, cfgs, producer, retry_failed=False):
    """producer(pending_ids) yields one record per config as it finishes.  Returns {cfg_id: record} for all configs.
    A logged failure counts as done (never silently replaced) unless retry_failed: then it is run again and an ok
    result supersedes it in read_log (the failed line stays in the file)."""
    done = read_log(path)
    if retry_failed: done = {i: r for i, r in done.items() if r['status'] == 'ok'}
    for i, r in done.items():
        if i < len(cfgs): assert json.loads(r['cfg']) == cfgs[i], f'{path}: logged cfg {i} differs from the sampler'
    pending = [i for i in range(len(cfgs)) if i not in done]
    print(f'  [resume] {len(done)} configs already in {os.path.basename(path)}, {len(pending)} to run', flush=True)
    for rec in producer(pending):
        append_line(path, rec); done[rec['cfg_id']] = rec
    return {i: done[i] for i in range(len(cfgs)) if i in done}

def row_exists(shard, key, n_configs):
    if not os.path.exists(shard): return False
    for line in open(shard):
        try: r = json.loads(line)
        except ValueError: continue
        if (r.get('dataset', 'legacy'), r.get('scheme'), r.get('split'), r.get('model'), r.get('seed')) == key \
                and r.get('n_configs') == n_configs: return True
    return False

def write_row(row):
    os.makedirs(os.path.dirname(bench.RESULTS), exist_ok=True)
    with open(bench.RESULTS, 'a') as fh: fh.write(json.dumps(row) + '\n')

# ---------------------------------------------------------------- cpu path
RETRY_FAILED = False

def _threads():
    t = os.environ.get('SLURM_CPUS_PER_TASK')
    return int(t) if t else None

def fit_predict_cpu(model, cfg_id, cfg, X, y, fit, pred, seed, threads=None):
    """cfg_id 0 builds the unmodified bench default; other ids override only the searched parameters."""
    if model == 'svm':
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        sc = StandardScaler().fit(X[fit]); Xs = sc.transform(X[fit])
        gamma = 'scale' if cfg['gamma_mult'] == 1 else \
            cfg['gamma_mult'] / (Xs.shape[1] * np.asarray(Xs, dtype=np.float64).var())   # = g * SVC's gamma='scale'
        m = SVC(C=cfg['C'], gamma=gamma, probability=True, random_state=seed).fit(Xs, y[fit])
        return m.predict_proba(sc.transform(X[pred]))[:, 1]
    if model == 'lgbm':
        m = bench._LGB(seed)
        if threads: m.set_params(n_jobs=threads)
        if cfg_id: m.set_params(**cfg)
    else:
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=500, n_jobs=threads or -1, random_state=seed, **(cfg if cfg_id else {}))
    m.fit(X[fit], y[fit])
    return m.predict_proba(X[pred])[:, 1]

_W = {}
def _init_worker(X, y, tr, va, seed):
    _W.update(X=X, y=y, tr=tr, va=va, seed=seed)

def _val_task(model, cfg_id, cfg):
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    try:
        p = fit_predict_cpu(model, cfg_id, cfg, _W['X'], _W['y'], _W['tr'], _W['va'], _W['seed'])
        return dict(cfg_id=cfg_id, cfg=json.dumps(cfg, sort_keys=True), status='ok',
                    val_roc_auc=float(roc_auc_score(_W['y'][_W['va']], p)), secs=round(time.time() - t0, 1))
    except Exception:
        return dict(cfg_id=cfg_id, cfg=json.dumps(cfg, sort_keys=True), status='failed',
                    error=traceback.format_exc()[-1500:], secs=round(time.time() - t0, 1))

def _check_split(smiles, y, tr, va, te, kind):
    assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va)), 'split overlap'
    if kind.startswith('scaffold'):
        from rdkit.Chem.Scaffolds import MurckoScaffold
        sc = {i: MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles[i], includeChirality=False)
              for i in list(tr) + list(va) + list(te)}
        for a, b, nm in ((tr, te, 'train/test'), (va, te, 'val/test')):
            assert not (set(sc[i] for i in a) & set(sc[i] for i in b)), f'scaffold leakage {nm}'

def run_cpu_one(model, scheme, split, seed, budget, jobs, df, X):
    smiles, y = df['canonical_smiles'].tolist(), df['y'].values
    tr, va, te = bench.split(smiles, y, split, seed)
    _check_split(smiles, y, tr, va, te, split)
    cfgs = configs_for(model, budget)
    path = log_path(model, scheme, split, seed)
    key = (bench.DATASET, scheme, split, f'{model}_tuned', seed)
    if row_exists(bench.RESULTS, key, budget):
        print(f'  skip {model}_tuned seed={seed} (row with n_configs={budget} already in shard)'); return
    print(f'[tune] {model} {scheme} {split} seed={seed} budget={budget} tr={len(tr)} va={len(va)} te={len(te)}', flush=True)

    def producer(pending):
        if model == 'svm' and jobs > 1 and len(pending) > 1:               # SVC is single-threaded: one config per worker
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(min(jobs, len(pending)), initializer=_init_worker,
                                     initargs=(X, y, tr, va, seed)) as ex:
                for f in as_completed([ex.submit(_val_task, model, i, cfgs[i]) for i in pending]):
                    yield f.result()
        else:
            _init_worker(X, y, tr, va, seed)
            for i in pending: yield _val_task(model, i, cfgs[i])

    recs = run_with_resume(path, cfgs, producer, RETRY_FAILED)
    for i in sorted(recs):
        r = recs[i]
        print(f'    cfg {i:2d} {r["status"]:6s} val_auc=' + (f'{r["val_roc_auc"]:.4f}' if r['status'] == 'ok' else 'n/a')
              + f' ({r["secs"]}s) {r["cfg"]}', flush=True)
    ok = [recs[i] for i in sorted(recs) if recs[i]['status'] == 'ok']
    n_failed = len(cfgs) - len(ok)
    if n_failed: print(f'  WARNING: {n_failed} config(s) failed and were skipped (see {path})', flush=True)
    if not ok:
        sys.exit(f'[tune] all {len(cfgs)} configs failed for {model} {scheme} {split} seed={seed}: no row written (RETRY_FAILED=1 to rerun).')
    best = select_best(ok)
    t0 = time.time()
    fit = np.concatenate([tr, va])                                         # the 80% fit set, as the default baselines
    p = fit_predict_cpu(model, best, cfgs[best], X, y, fit, te, seed, _threads())
    r = bench.metrics(y[te], p)
    r.update(model=f'{model}_tuned', scheme=scheme, split=split, seed=seed, dataset=bench.DATASET,
             secs=round(sum(x['secs'] for x in recs.values()) + time.time() - t0, 1),
             cfg_id=best, cfg=json.dumps(cfgs[best], sort_keys=True), val_roc_auc=recs[best]['val_roc_auc'],
             n_configs=budget, n_failed=n_failed)
    write_row(r)
    print(f'  {model}_tuned seed={seed} cfg={best} val_AUC={r["val_roc_auc"]:.4f} test_AUC={r["roc_auc"]:.4f} '
          f'bacc={r["bal_acc"]:.4f}', flush=True)

def run_cpu(a):
    df = bench.load(a.scheme)
    print(f"[data] scheme={a.scheme} n={len(df)} active={df['y'].mean():.3f} dataset={bench.DATASET}", flush=True)
    X = bench.featurize(df['canonical_smiles'].tolist())
    jobs = a.jobs or _threads() or 1
    for seed in a.seed_list:
        run_cpu_one(a.model, a.scheme, a.split, seed, a.budget, jobs, df, X)

# ---------------------------------------------------------------- deep path
def run_deep(a):
    import inspect
    import deep, torch
    sig = inspect.signature(deep.make_runner).parameters
    assert (sig['lr_bert'].default, sig['lr_rest'].default, sig['bs'].default) == \
        (DEEP_DEFAULT['lr_bert'], DEEP_DEFAULT['lr_rest'], DEEP_DEFAULT['batch_size']), 'deep.py defaults moved'
    assert torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]).defaults['weight_decay'] == DEEP_DEFAULT['weight_decay']
    print('[dev] cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '(cpu)', flush=True)
    if torch.cuda.is_available():            # fail fast on a GPU this torch build has no kernels for (e.g. Blackwell sm_120 vs torch 2.4.1):
        try:                                  # nothing is logged, so a resubmission on another node starts clean
            (torch.zeros(8, device='cuda') + 1).sum().item()
        except RuntimeError as e:
            sys.exit(f'[preflight] CUDA unusable on this node ({torch.cuda.get_device_name(0)}, capability '
                     f'{torch.cuda.get_device_capability(0)}, torch {torch.__version__}, built for {torch.cuda.get_arch_list()}): {e}\n'
                     f'No config was run or logged; resubmit on another node (sbatch --exclude=<node>).')
    df = bench.load(a.scheme)
    smiles, y = df['canonical_smiles'].tolist(), df['y'].values
    cfgs = configs_for(a.model, a.budget)
    for seed in a.seed_list:
        tr, va, te = bench.split(smiles, y, a.split, seed)
        _check_split(smiles, y, tr, va, te, a.split)
        path = log_path(a.model, a.scheme, a.split, seed)
        key = (bench.DATASET, a.scheme, a.split, f'{a.model}_tuned', seed)
        if row_exists(bench.RESULTS, key, a.budget):
            print(f'  skip {a.model}_tuned seed={seed} (row with n_configs={a.budget} already in shard)'); continue
        print(f'[tune] {a.model} {a.scheme} {a.split} seed={seed} budget={a.budget} tr={len(tr)} va={len(va)} te={len(te)}', flush=True)

        def producer(pending):
            for i in pending:
                cfg, t0 = cfgs[i], time.time()
                base = dict(model=a.model, scheme=a.scheme, split=a.split, seed=seed, dataset=bench.DATASET,
                            cfg_id=i, cfg=json.dumps(cfg, sort_keys=True), lr_ratio=cfg['lr_bert'] / cfg['lr_rest'])
                try:
                    kw = dict(bs=cfg['batch_size'], lr_bert=cfg['lr_bert'], lr_rest=cfg['lr_rest'],
                              weight_decay=None if i == 0 else cfg['weight_decay'],
                              dropout=cfg['dropout'], force_ablate=a.model == 'gatgcn_oh_gated')
                    r = deep.make_runner(cfg['variant'], **kw)(df, tr, va, te, seed)
                    rec = dict(r, **base, status='ok', val_roc_auc=float(r['val_auc']), secs=round(time.time() - t0, 1))
                except Exception:
                    rec = dict(base, status='failed', error=traceback.format_exc()[-1500:], secs=round(time.time() - t0, 1))
                    print(f'    cfg {i} FAILED (logged, skipped):\n{rec["error"]}', flush=True)
                yield rec

        recs = run_with_resume(path, cfgs, producer, RETRY_FAILED)
        for i in sorted(recs):
            r = recs[i]
            print(f'    cfg {i:2d} {r["status"]:6s} val_auc=' + (f'{r["val_roc_auc"]:.4f} test_auc={r["roc_auc"]:.4f}' if r['status'] == 'ok' else 'n/a')
                  + f' ({r["secs"]}s) {r["cfg"]}', flush=True)
        ok = [recs[i] for i in sorted(recs) if recs[i]['status'] == 'ok']
        n_failed = len(cfgs) - len(ok)
        if n_failed: print(f'  WARNING: {n_failed} config(s) failed and were skipped (see {path})', flush=True)
        if not ok:
            sys.exit(f'[tune] all {len(cfgs)} configs failed for {a.model} {a.scheme} {a.split} seed={seed}: no row written. '
                     f'Fix the cause, then resubmit with RETRY_FAILED=1 (--retry-failed) to run them again.')
        best = select_best(ok)
        row = {k: v for k, v in recs[best].items() if k not in ('status', 'error')}
        row.update(model=f'{a.model}_tuned', n_configs=a.budget, n_failed=n_failed,
                   secs=round(sum(x['secs'] for x in recs.values()), 1))
        write_row(row)
        print(f'  {a.model}_tuned seed={seed} cfg={best} val_AUC={row["val_roc_auc"]:.4f} test_AUC={row["roc_auc"]:.4f}', flush=True)

# ---------------------------------------------------------------- tasks, dry run, self-test
def resolve_task(kind, i):
    """cpu : 12 tasks, i = model_index*4 + setting_index  (models lgbm, rf, svm; settings scheme-major, split-minor);
             seeds are looped inside (--seeds / $SEEDS).
       deep: 80 tasks, i = seed*8 + model_index*4 + setting_index  (models chemberta_only, gatgcn_oh_gated);
             seeds 0-4 are tasks 0-39, seeds 5-9 are tasks 40-79."""
    s = i % 4
    if kind == 'cpu':
        assert 0 <= i < 12, i
        return CPU_MODELS[i // 4], SETTINGS[s], None
    assert 0 <= i < 80, i
    return DEEP_MODELS[(i % 8) // 4], SETTINGS[s], i // 8

def dry_run(models, budget):
    for m in models:
        b = budget or BUDGET[m]
        c1, c2 = configs_for(m, b, seed=0), configs_for(m, b, seed=7)
        assert c1 == c2, f'{m}: config list depends on the seed'
        assert len(c1) == b and len({json.dumps(c, sort_keys=True) for c in c1}) == b, f'{m}: wrong count or duplicates'
        assert c1 == configs_for(m, BUDGET[m])[:b], f'{m}: list is not prefix-stable in the budget'
        print(f'== {m}: {len(c1)} configs (identical for seeds 0 and 7: asserted)')
        for i, c in enumerate(c1):
            extra = f'  lr_ratio={c["lr_bert"] / c["lr_rest"]:.3g}' if 'lr_bert' in c else ''
            print(f'  {i:2d} {json.dumps(c, sort_keys=True)}{extra}')

class _Guarded(dict):
    """A record that raises on any access to a column other than the validation ones; remembers what was read."""
    def __init__(self, d, allowed, log):
        super().__init__(d); self._allowed, self._log = allowed, log
    def __getitem__(self, k):
        self._log.add(k)
        if k not in self._allowed: raise AssertionError(f'selection read non-validation column {k!r}')
        return super().__getitem__(k)
    def _deny(self, *a, **k): raise AssertionError('selection iterated a record')
    get = items = keys = values = __iter__ = _deny

def selftest():
    import ast, inspect
    # 1. selection reads validation columns only, and its choice cannot depend on test columns
    nan = float('nan')
    base = [dict(cfg_id=i, val_roc_auc=v, roc_auc=t, pr_auc=t, bal_acc=t, mcc=t)
            for i, (v, t) in enumerate([(0.80, 0.99), (0.90, 0.50), (0.90, 0.95), (0.85, 0.99), (nan, 0.99)])]
    seen = set()
    assert select_best([_Guarded(r, SELECT_KEYS, seen) for r in base]) == 1          # tie 1 vs 2 -> lower id
    assert seen == set(SELECT_KEYS), seen
    flipped = [dict(r, roc_auc=1 - r['roc_auc'], pr_auc=0.0, bal_acc=0.0, mcc=-1.0) for r in base]
    assert select_best(flipped) == select_best(base) == 1
    try: select_best([_Guarded(dict(base[0]), ('cfg_id',), set())]); raise SystemExit('guard did not fire')
    except AssertionError: pass
    print('selftest 1 ok: select_best reads', sorted(seen), 'only; invariant to test columns; ties -> lower id')
    # 2. sampler: counts, config 0 = default, seed-invariance, prefix-stability, uniqueness
    for m, n in BUDGET.items():
        c = configs_for(m)
        assert len(c) == n and c == configs_for(m, n, seed=3) == configs_for(m, n, seed=9), m
        assert c[:2] == configs_for(m, 2) and c[0] == _default_cfg(m)
        assert len({json.dumps(x, sort_keys=True) for x in c}) == n, m
    assert [(c['C'], c['gamma_mult']) for c in configs_for('svm')] == [(1, 1)] + [x for x in SVM_GRID if x != (1, 1)]
    print('selftest 2 ok: budgets', {m: len(configs_for(m)) for m in BUDGET}, '; config 0 = default; seed-invariant; prefix-stable')
    # 3. config-0 defaults are cells of the grids (and equal the estimators' own defaults)
    from sklearn.svm import SVC
    p = SVC().get_params()
    assert (p['C'], p['gamma']) == (1.0, 'scale') and (1, 1) in SVM_GRID
    d = _default_cfg('lgbm')
    assert d['n_estimators'] in LGBM_SPACE[0][2] and d['num_leaves'] in LGBM_SPACE[2][2] and d['min_child_samples'] in LGBM_SPACE[3][2]
    assert LGBM_SPACE[1][2][0] <= d['learning_rate'] <= LGBM_SPACE[1][2][1] and d['subsample'] in LGBM_SPACE[4][2] and d['colsample_bytree'] in LGBM_SPACE[5][2]
    r0 = _default_cfg('rf'); assert all(r0[k] in s for k, _, s in RF_SPACE), r0
    src = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'deep.py')).read())
    fn = next(n for n in ast.walk(src) if isinstance(n, ast.FunctionDef) and n.name == 'make_runner')
    dflt = {a.arg: ast.literal_eval(v) for a, v in zip(fn.args.args[-len(fn.args.defaults):], fn.args.defaults)}
    assert (dflt['lr_bert'], dflt['lr_rest'], dflt['bs']) == (2e-5, 1e-3, 64) and dflt['weight_decay'] is None and dflt['dropout'] is None
    assert 2e-5 in DEEP_SPACE[0][2] and 1e-3 in DEEP_SPACE[1][2] and 64 in DEEP_SPACE[4][2]
    print('selftest 3 ok: config-0 defaults are grid cells; deep.make_runner defaults', dflt)
    # 4. resume: a second pass over the same log evaluates nothing; a failed record is kept, not retried
    with tempfile.TemporaryDirectory() as td:
        path, calls = os.path.join(td, 'x.jsonl'), []
        cfgs = [{'a': i} for i in range(5)]
        def prod(pending):
            for i in pending:
                calls.append(i); yield dict(cfg_id=i, cfg=json.dumps(cfgs[i], sort_keys=True), status='failed' if i == 3 else 'ok',
                                            val_roc_auc=0.5 + i / 10, secs=0.0)
        run_with_resume(path, cfgs[:3], prod); assert calls == [0, 1, 2]
        run_with_resume(path, cfgs, prod);      assert calls == [0, 1, 2, 3, 4], calls
        r = run_with_resume(path, cfgs, prod);  assert calls == [0, 1, 2, 3, 4] and len(r) == 5 and r[3]['status'] == 'failed'
        # failed line kept by default; --retry-failed reruns it and the ok result supersedes the failed line
        calls.clear(); path2 = os.path.join(td, 'y.jsonl')
        def prod2(pending):
            for i in pending:
                calls.append(i); yield dict(cfg_id=i, cfg=json.dumps(cfgs[i], sort_keys=True), status='failed' if (i == 1 and len(calls) == 2) else 'ok',
                                            val_roc_auc=0.6, secs=0.0)
        r = run_with_resume(path2, cfgs[:3], prod2);                      assert r[1]['status'] == 'failed'
        r = run_with_resume(path2, cfgs[:3], prod2);                      assert calls == [0, 1, 2]
        r = run_with_resume(path2, cfgs[:3], prod2, retry_failed=True);   assert calls == [0, 1, 2, 1] and r[1]['status'] == 'ok'
        assert read_log(path2)[1]['status'] == 'ok' and run_with_resume(path2, cfgs[:3], prod2)[1]['status'] == 'ok' and calls == [0, 1, 2, 1]
    print('selftest 4 ok: resume skips finished configs (prefix budgets reuse the log; failures are not replaced)')
    # 5. task index maps
    assert [resolve_task('cpu', i)[0] for i in (0, 4, 8)] == CPU_MODELS and resolve_task('cpu', 5)[1] == SETTINGS[1]
    assert len({resolve_task('deep', i)[0:1] + (resolve_task('deep', i)[1], resolve_task('deep', i)[2]) for i in range(80)}) == 80
    assert resolve_task('deep', 39)[2] == 4 and resolve_task('deep', 40)[2] == 5
    print('selftest 5 ok: task maps are bijections')
    print('SELFTEST PASSED')

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kind', choices=['cpu', 'deep'])
    ap.add_argument('--model', help='lgbm|rf|svm (cpu), chemberta_only|gatgcn_oh_gated (deep); dry-run also takes "all"')
    ap.add_argument('--scheme', choices=bench.SCHEMES)
    ap.add_argument('--split', choices=['scaffold', 'random'])
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
    ap.add_argument('--budget', type=int, default=None, help='configs incl. config 0 (default: 40/40/9/12/12)')
    ap.add_argument('--task', type=int, default=None, help='SLURM array index (cpu 0-11, deep 0-79), see resolve_task')
    ap.add_argument('--jobs', type=int, default=None, help='parallel configs for svm (default: SLURM_CPUS_PER_TASK)')
    ap.add_argument('--retry-failed', action='store_true', help='run configs logged as failed again (explicit; default keeps them failed)')
    ap.add_argument('--dry-run', action='store_true', help='print the config list(s), assert seed-invariance, run nothing')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    if a.dry_run:
        models = (CPU_MODELS if a.kind == 'cpu' else DEEP_MODELS if a.kind == 'deep' else list(BUDGET)) \
            if a.model in (None, 'all') else [a.model]
        return dry_run(models, a.budget)
    assert a.kind, '--kind is required'
    a.seed_list = [int(s) for s in a.seeds.split(',')]
    global RETRY_FAILED; RETRY_FAILED = a.retry_failed
    if a.task is not None:
        a.model, (a.scheme, a.split), tseed = resolve_task(a.kind, a.task)
        if tseed is not None: a.seed_list = [tseed]
        print(f'[task] {a.task} -> kind={a.kind} model={a.model} scheme={a.scheme} split={a.split} seeds={a.seed_list} '
              f'dataset={bench.DATASET}', flush=True)
    assert a.model in (CPU_MODELS if a.kind == 'cpu' else DEEP_MODELS), f'--model {a.model} invalid for --kind {a.kind}'
    assert a.scheme and a.split, '--scheme and --split (or --task) are required'
    a.budget = a.budget or BUDGET[a.model]
    {'cpu': run_cpu, 'deep': run_deep}[a.kind](a)

if __name__ == '__main__':
    main()
