"""Chemprop (D-MPNN) as the standard graph-neural reference -- P7: the architecture
comparison should not rest only on the thesis's own from-scratch GNN.

Invoked as a subprocess (the `chemprop_train` / `chemprop_predict` CLI entry points),
not chemprop's Python API: the API has churned across chemprop versions while the v1.x
CLI contract is stable, and subprocess isolation means it never shares a process with
lightgbm/sklearn (relevant if it were ever run as a --task-kind baseline) or with the
ChemBERTa/GNN torch stack in deep.py -- same reasoning as keeping those two apart.

Pinned to chemprop==1.6.1 (requirements-pip.txt). chemprop 2.x renamed this CLI entirely
(`chemprop train` / `chemprop predict` subcommands, different flag names) -- if the grid
env ever moves to 2.x, this file needs rewriting, not just a version bump.

UNVERIFIED end-to-end: written against the documented v1.6.1 CLI, never run against a
live chemprop install (none available in this dev environment). Smoke-test ONE seed
before committing to the full array, the same way check_gpu.slurm gates run_deep.slurm --
e.g. `python src/bench.py --task 0 --task-kind chemprop --seeds 0` and read the log
before submitting `--array=0-3`.
"""
import os, subprocess, tempfile, shutil
import pandas as pd
import torch
import bench

def _write_split_csv(path, df, idx):
    df.iloc[idx][['canonical_smiles', 'y']].rename(
        columns={'canonical_smiles': 'smiles', 'y': 'target'}).to_csv(path, index=False)

def run(df, tr, va, te, seed, preds_path=None, epochs=30):
    tmp = tempfile.mkdtemp(prefix='chemprop_')
    try:
        train_csv, val_csv, test_csv = (os.path.join(tmp, f) for f in
                                         ('train.csv', 'val.csv', 'test.csv'))
        _write_split_csv(train_csv, df, tr)
        _write_split_csv(val_csv, df, va)
        _write_split_csv(test_csv, df, te)
        save_dir = os.path.join(tmp, 'ckpt')

        train_cmd = ['chemprop_train',
            '--data_path', train_csv, '--separate_val_path', val_csv,
            '--separate_test_path', test_csv, '--dataset_type', 'classification',
            '--smiles_columns', 'smiles', '--target_columns', 'target',
            '--save_dir', save_dir, '--epochs', str(epochs),
            '--seed', str(seed), '--pytorch_seed', str(seed),
            '--num_workers', '0', '--quiet']
        if torch.cuda.is_available():
            train_cmd += ['--gpu', '0']
        subprocess.run(train_cmd, check=True)

        preds_csv = os.path.join(tmp, 'preds.csv')
        subprocess.run(['chemprop_predict',
            '--test_path', test_csv, '--smiles_columns', 'smiles',
            '--checkpoint_dir', save_dir, '--preds_path', preds_csv,
            '--num_workers', '0'], check=True)

        pred = pd.read_csv(preds_csv)
        p = pred['target'].values.astype(float)          # P(active), classification head
        y = df['y'].values[te]
        assert len(p) == len(y), f"chemprop returned {len(p)} preds for {len(y)} test rows"
        if preds_path:
            bench.save_predictions(preds_path, df, te, y, p)
        return bench.metrics(y, p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

RUNNERS = {'chemprop': run}
bench.REGISTRY.update(RUNNERS)      # when bench is imported as a module
