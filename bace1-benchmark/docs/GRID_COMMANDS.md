# GRID_COMMANDS — running the BACE1 benchmark on the WSU Grid

_Three lanes, same convention as `Obscured_AGN_ERDF_evolution/docs/HPC_EXECUTION_GUIDE.md`:_

- **[LOCAL/CC]** — Claude Code on your Mac: prepare, commit, push, interpret.
- **[GRID-LOGIN]** — you paste into the login node. Internet, light work only.
- **[GRID-SLURM]** — `sbatch` to compute nodes. All training.

**The binding constraint for this project:** compute nodes have **no runtime internet**, and
this benchmark fine-tunes a HuggingFace model. If ChemBERTa is not pre-fetched on the login
node, **every deep task dies at `from_pretrained`**. §2 handles this; do not skip it.

---

## 0. Why a new env, and what not to touch

| existing env | why it cannot run this |
|---|---|
| `obscured` | no torch, no rdkit — it is the sfdmap2/astropy env that shells out to GRAHSP |
| `.venv_grahsp` | numpy≥2 + ultranest, deliberately isolated. **Do not add torch here** — it would risk the numpy pin the whole R3 campaign depends on |
| `cigale`, `base` | no |

**One new env, `bace`.** It does not modify any of the above.

---

## 1. [LOCAL/CC] Push known-good code

```bash
cd ~/<repo>/bace1-benchmark
git status && git push origin main
```

The repo is self-contained: the 7,459-compound curated CSV and the rebuilt 8,739-compound
benchmark are both committed (2.4 MB total), so the Grid only ever *pulls*. No rsync needed
for this project — unlike the AGN repos, there are no large gitignored data files.

---

## 2. [GRID-LOGIN] One-off setup, in `screen`

```bash
ssh <grid-user>@grid.wayne.edu
git clone <your-remote> bace1-benchmark
cd bace1-benchmark
screen -S bace_env
bash scripts/grid_env_setup.sh
```

Detach `Ctrl-A D`, reattach `screen -r bace_env`. Expect ~15–25 min.

### Why the login node, and why that is allowed
This script does **only** the things that require internet — a conda solve and the ChemBERTa
download. It runs no training, so it cannot go under `salloc`/`sbatch` (compute nodes would
fail at the first DNS lookup). Same reasoning as `GATE_V2_GRID_COMMANDS.md` §1.

### Traps this script already handles
1. **conda solver OOM on a busy login node** → solves with `mamba` in a throwaway
   `mamba_solver` env, inside `screen`, never `-n base` (WSU's base is root-owned and shared).
2. **rdkit and lightgbm from conda-forge, never pip.** Both are binary packages; the Grid's
   GCC 7.3 cannot build them.
3. **Every pip line carries `--only-binary=:all:`** so pip *refuses* to build an sdist — one
   clear "no wheel available" line instead of a 300-line compiler traceback.
4. **numpy is re-pinned `<2` after pip**, and the verify step **asserts on it**. torch 2.4.1
   and transformers 4.44.2 both expect numpy 1.x.
5. **ChemBERTa is pre-fetched and the offline reload is verified** before any job depends on it.

It ends by printing versions, `cuda True/False`, and
`ChemBERTa loads OFFLINE: 44.1M params`.

---

## 3. [GRID-SLURM] Run

Partition/QOS is the pair confirmed for this account: **`-p prip -q primary`**. Without it the
job is rejected or silently preempted.

```bash
cd ~/bace1-benchmark

# 0. GPU preflight -- ONE minute, run it before committing to the 16-task array.
#    The login node has no GPU, so this is the only place CUDA can be checked.
sbatch -p gmsap -q gpu --gres=gpu:1 scripts/check_gpu.slurm
#    then: cat logs/gpucheck_*.out   -> must end "GPU CHECK PASSED"

# 1. Descriptor baselines: 4 tasks, minutes each, CPU is fine.  Run these FIRST --
#    they are the bar the deep models have to clear, and they cost almost nothing.
sbatch -p prip -q primary --array=0-3 scripts/run_baselines.slurm

# 2. Deep models: 16 tasks = (2 label schemes) x (2 splits) x (4 variants), 5 seeds each.
#    GPU (preferred):
sbatch -p gmsap -q gpu --gres=gpu:1 --array=0-15 scripts/run_deep.slurm
#    CPU fallback:
# sbatch -p prip -q primary --array=0-15 scripts/run_deep.slurm
```

`--gres` is passed on the **submit line**, not baked into the script: command-line sbatch
flags override script directives, so one script serves both partitions with no editing.
`pick_device()` prefers CUDA for every variant, so nothing in the code changes either.
Each deep task logs `[dev] cuda True <device name>` as its first line — if that says
`False` on the GPU partition, cancel the array rather than letting 16 tasks crawl on CPU.

Watch: `squeue -u $USER`. Logs: `logs/deep_<jobid>_<task>.out`, which print one line per
epoch with `s/step` and `val_auc`, so a stalled task is visible immediately.

### Sizing — MEASURED locally, not guessed

| where | s/step | one 5-seed task (20 ep, 66 steps/ep) |
|---|---|---|
| Apple M2, MPS | 1.31 (degrades to ~4 thermally throttled) | ~3–9 h — measured, 36 min/seed |
| CPU (8 core) | 2.80 | ~5 h |
| datacentre GPU | expect <0.2 | **~20 min** — `check_gpu.slurm` prints the real figure |

`check_gpu.slurm` measures s/step on the actual node and projects per-seed and per-task
wall-clock, so you can size the array before submitting rather than after.

`gnn_only` tasks (0, 4, 8, 12) are trivial — seconds per seed.

**Use a GPU if the site has one.** Uncomment `#SBATCH --gres=gpu:1` in
`scripts/run_deep.slurm` and submit to the GPU partition; `pick_device()` picks CUDA up with
no code change and prefers it for every variant. The 8 h walltime is sized for the CPU case.

### Scale the array to the walltime, not the other way round
If CPU-only and tasks approach 8 h, split seeds instead of raising walltime:
```bash
sbatch -p prip -q primary --array=0-15 --export=ALL,SEEDS=0,1,2 scripts/run_deep.slurm
sbatch -p prip -q primary --array=0-15 --export=ALL,SEEDS=3,4   scripts/run_deep.slurm
```
(then add `--seeds "${SEEDS:-0,1,2,3,4}"` in the slurm script's python line).

---

## 3a. [GRID-SLURM] P6/P7: predictions, Chemprop reference, rebuilt-set campaign

The legacy 160-run campaign (§3) is done and the gate is settled — see the README. These
three additions are separate, later submissions; none of them touch that result.

**Per-compound predictions (P6 prerequisite).** `run_baselines.slurm` and `run_deep.slurm`
now always pass `--save-preds`, writing `results/preds_<dataset>_<scheme>_<split>_<model>_
<seed>.csv` per run. This has no effect on already-completed (scheme, split, model, seed)
combos — `already_done()` skips them before predictions would ever be written — so
resubmitting §3 as-is on the legacy set does **not** backfill predictions for the runs
you already have. Predictions only get written for combos run *after* this change, i.e.
the rebuilt-set campaign below.

**Chemprop (D-MPNN) reference — its own task-kind, its own array, 4 tasks (2 schemes x 2
splits), 5 seeds each:**
```bash
# Smoke-test ONE seed first -- chemprop_runner.py shells out to the chemprop_train /
# chemprop_predict CLI and has never been run end-to-end (no chemprop install available
# in this dev environment). Read the log before trusting the full array.
sbatch -p gmsap -q gpu --gres=gpu:1 --array=0 --export=ALL,SEEDS=0 scripts/run_chemprop.slurm
cat logs/chemprop_*_0.out

# Full array, once the smoke test looks right:
sbatch -p gmsap -q gpu --gres=gpu:1 --array=0-3 scripts/run_chemprop.slurm
#   CPU fallback: sbatch -p prip -q primary --array=0-3 scripts/run_chemprop.slurm
```

**Rebuilt-set campaign (P6's actual dependency — `src/cliffs.py` reads predictions from
THIS run, not the legacy one, because only `data/curated.csv` has real pIC50 values).**
Point the existing scripts at the rebuilt 8,739-compound set via `--export`, no script
edits needed — `BACE_DATA`/`BACE_DATASET_TAG` are read directly from the environment:
```bash
sbatch -p prip -q primary --array=0-3 \
  --export=ALL,BACE_DATA=$PWD/data/curated.csv,BACE_DATASET_TAG=rebuilt \
  scripts/run_baselines.slurm

sbatch -p gmsap -q gpu --gres=gpu:1 --array=0-15 \
  --export=ALL,BACE_DATA=$PWD/data/curated.csv,BACE_DATASET_TAG=rebuilt \
  scripts/run_deep.slurm

sbatch -p gmsap -q gpu --gres=gpu:1 --array=0-3 \
  --export=ALL,BACE_DATA=$PWD/data/curated.csv,BACE_DATASET_TAG=rebuilt \
  scripts/run_chemprop.slurm
```
`BACE_DATASET_TAG` is written into every result row and is part of the `already_done()`
key, so this cannot collide with or overwrite the legacy campaign's rows even though the
shard filenames repeat (`shard_deep_3.jsonl` etc.) — `collect.py` merges by
`(dataset, scheme, split, model, seed)`, not just the first three.

Once this campaign finishes and `collect.py` reports its coverage (informational, not a
hard gate the way the legacy campaign is):
```bash
conda activate bace
python src/cliffs.py       # -> src/cliffs_summary.csv, src/cliffs_worst10.csv
```

---

## 4. [GRID-LOGIN] Collect, then bring results home

Run **after the whole array finishes** — each task writes its own shard, and `collect.py`
merges and reports coverage:

```bash
conda activate bace
python scripts/collect.py          # exits 1 and lists gaps if any cell is <5 seeds
```

Then, **[LOCAL/CC]**, pull just the results back (they are tiny — one JSON line per run):

```bash
rsync -avP <grid-user>@grid.wayne.edu:~/bace1-benchmark/results/results.jsonl \
      ~/<repo>/bace1-benchmark/results/
```

Do **not** rsync `logs/` wholesale — a full campaign log is large and costs tokens to read.
If a task failed, pull that one file: `rsync ...:~/bace1-benchmark/logs/deep_<id>_<task>.out .`

---

## 5. [LOCAL/CC] Generate the tables and figure

```bash
python src/tables.py       # -> tables.tex (T1/T2/T3) + fig_collapse.pdf/.png
```

Every number in the paper comes from this file. Nothing is transcribed by hand.

---

## 6. If something breaks

| symptom | cause |
|---|---|
| job rejected / preempted instantly | missing the partition/QOS pair. CPU: `-p prip -q primary`. GPU: `-p gmsap -q gpu --gres=gpu:1` |
| deep task logs `[dev] cuda False` on the GPU partition | `--gres=gpu:1` missing from the submit line, or the driver is too old for the PyPI torch wheel — reinstall a matching build, e.g. `pip install --only-binary=:all: torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118` |
| `check_gpu.slurm` raises "NO CUDA" | same; do **not** submit the deep array until it prints `GPU CHECK PASSED` |
| `OSError: Can't load ... seyonec/ChemBERTa` or a connection error inside a job | ChemBERTa not pre-fetched — rerun `scripts/prefetch_models.py` on the **login** node |
| DNS / connection failure during setup | you put `grid_env_setup.sh` under `salloc`; it must run on the login node |
| `Solving environment: ... Killed` | conda solver OOM — the script already uses mamba in `screen`; make sure you did not bypass it |
| long compiler traceback during `pip install` | an `--only-binary=:all:` was dropped, or a stale env is being reused → `conda env remove -n bace` and rerun |
| `numpy 2.x is incompatible` from torch | something re-upgraded numpy → `pip install --only-binary=:all: "numpy<2"` |
| rdkit or lightgbm fails to build | they were pip-installed; they must come from conda-forge |
| segfault when a task uses both LightGBM and torch | never happens here — baselines and deep models are **separate SLURM scripts** by design. This is a real macOS libomp double-load bug found locally; keeping the families in separate processes is deliberate, do not merge the scripts |
| `deactivate-gxx_linux-64.sh` / `deactivate-gcc_linux-64.sh: ... unbound variable` (e.g. `CONDA_BACKUP_CXX`, `CMAKE_PREFIX_PATH_USED`), in a slurm job right after start or in `grid_env_setup.sh` at any `conda create`/`activate`/`deactivate` | conda's own activate/deactivate hooks are not nounset-safe; `set -euo pipefail` before touching conda can kill the script mid-(de)activation. All four scripts (`scripts/*.slurm` and `grid_env_setup.sh`) drop `-u` for exactly this reason — if you add a new script that touches conda more than once, use `set -eo pipefail` (or wrap just the conda calls in `set +u`/`set -u`), never a bare `set -euo pipefail` |
| `results.jsonl` has interleaved/garbled lines | tasks wrote to one file. Each task must set its own `BACE_RESULTS` shard (the scripts do) |
| `collect.py` exits 1 | some **legacy-set** cell has <5 seeds; it lists exactly which — resubmit just those array indices. Chemprop/rebuilt-set gaps are reported informationally and never exit 1 |
| a task rerun duplicates rows | harmless: `collect.py` dedups on (dataset, scheme, split, model, seed), keeping the last |
| `chemprop_train: command not found`, or it rejects a flag | chemprop's CLI is pinned to 1.6.1 in requirements-pip.txt; `src/chemprop_runner.py` targets that version's flags exactly and has not been run end-to-end — always smoke-test `--array=0 --export=ALL,SEEDS=0` before the full array (§3a) |
| `src/cliffs.py` exits with "No files matching results/preds_rebuilt_..." | the rebuilt-set campaign (§3a) with `--save-preds` hasn't been run yet, or ran on the legacy set instead — check `BACE_DATASET_TAG=rebuilt` was on the submit line |

---

## 7. What this campaign answers

**The gate (settled).** Does the GNN+ChemBERTa fusion model beat a descriptor baseline
under a scaffold split with a *true* probability-based ROC-AUC / balanced accuracy? The
full 160-run legacy campaign answers **no**: `gated_fusion` loses to all three descriptor
baselines on balanced accuracy, significantly (p<0.05 vs. each). See the README for the
final table. The paper is the benchmark and the reality-check, not the architecture.

**§3a extends this, not re-opens it.** Given that answer, the remaining open questions are
(1) *why* — is the ceiling a property of the data (activity cliffs) or the representation?
— answered by `src/cliffs.py`; and (2) is the comparison fair to graph models generally,
or just to this thesis's own from-scratch GNN? — answered by adding Chemprop (a standard
D-MPNN) as a reference, and by re-running the whole comparison on the rebuilt,
provenance-tracked 8,739-compound set rather than only the legacy one.

---

## 8. Review-round controls (Paper 1; three small additions)

Answers the external review of Paper 1 (train-only baselines, branch ablation, complementarity). Everything is
legacy-set (default) and additive: existing task indices 0-39 and shard names are unchanged, new model names
never enter the Paper 1 tables, and `collect.py` reports them informationally.

**8a. Predictions of the finished GAT-GCN runs (no training).** `run_deep.slurm` has passed `--save-preds`
since commit d53fe78, so tasks 16-39 should already have written
`results/preds_legacy_<scheme>_<split>_gatgcn_oh_gated_<seed>.csv` (and lgbm/svm/chemprop predictions from the
baseline scripts). Check on the Grid, then copy them back:

```bash
ls results/preds_legacy_*_gatgcn_oh_gated_*.csv | wc -l      # expect 20 (4 settings x 5 seeds)
ls results/preds_legacy_*_lgbm_*.csv | wc -l                  # expect 20
rsync -av '<grid-user>@grid.wayne.edu:<repo>/bace1-benchmark/results/preds_legacy_*' results/
```

If the gated count is 0 (those runs predate `--save-preds`), rerun the four legacy gated tasks on a GPU node, writing to
a file `collect.py` does not glob so the published rows are not replaced (GPU kernels are not bit-deterministic,
so metrics can differ slightly; use these predictions only for the complementarity test):

```bash
for t in 33 35 37 39; do BACE_RESULTS=results/rerun_$t.jsonl python -u src/bench.py --task $t --task-kind deep --save-preds --force; done
```

(Tasks 33, 35, 37 and 39 are `gatgcn_oh_gated`; 32, 34, 36 and 38 are `gatgcn_oh_concat`. These commands use the legacy set, so run them without `BACE_DATA`/`BACE_DATASET_TAG`.) The LightGBM predictions need the same treatment
through `scripts/run_baselines.slurm` only if the lgbm count is 0.

**8b. Train-only baselines** (lgbm_tr, rf_tr, svm_tr; fit on the 70% train split like the deep models). CPU only.

```bash
sbatch -p prip -q primary --array=0-3 scripts/run_baselines_tr.slurm
```

**8c. Branch ablation** (tasks 40-43: `gatgcn_oh_gated_ablate` = the gated model retrained, then re-scored on the
test set with the graph vector, or the ChemBERTa vector, set to zero / to its validation mean). GPU as for §3.

```bash
sbatch -p gmsap -q gpu --gres=gpu:1 --array=40-43 scripts/run_deep.slurm
```

Smoke test first (1 seed, one task each) because the ablation code has only been compile-checked, not run:
`sbatch ... --array=40 --export=ALL,SEEDS=0 scripts/run_deep.slurm` and
`sbatch ... --array=0 --export=ALL,SEEDS=0 scripts/run_baselines_tr.slurm`; the log of task 40 must print a result
line and the shard must contain `abl_zero_gnn_roc_auc`.

**8d. Collect and analyse.**

```bash
python scripts/collect.py          # on the Grid; then rsync results/results.jsonl back
python src/review_round.py         # locally: complementarity (C), modality ablation (M), train-only (T)
python src/paper1_tables.py        # unchanged gates must still pass
```

Decision rule for C was fixed in `src/review_round.py` before any legacy predictions were seen: complementarity is
claimed only if the equal-weight ensemble beats LightGBM on ROC-AUC with Holm-adjusted p < 0.05 over the four settings.

---

## 9. Graph-branch diagnosis (second external review, item A1)

Question: is the graph branch of the gated model *dead* (all-zero ReLU output, a training failure) or *live but ignored*?
Two new gated variants, legacy set, 4 settings x 5 seeds each; both also record the branch ablation of §8c.

| tasks | variant | what it is |
|---|---|---|
| 44-47 | `gatgcn_oh_gated_diag` | the paper's gated model, unchanged, plus branch diagnostics: zero-fraction and dead units of the graph vector, branch norms, W1 column norms, norm of each branch's input to the hidden layer |
| 48-51 | `gatgcn_oh_gated_norm` | same, with LayerNorm on each branch before concatenation and no terminal ReLU on the graph projection |

Smoke test first (one seed, one task each), then the full arrays (reqp/requeue as before):

```bash
sbatch -p reqp -q requeue --gres=gpu:1 --array=44 --export=ALL,SEEDS=0 scripts/run_deep.slurm
sbatch -p reqp -q requeue --gres=gpu:1 --array=48 --export=ALL,SEEDS=0 scripts/run_deep.slurm
# check: python -c "import json; r=json.loads(open('results/shard_deep_44.jsonl').readline()); print({k:round(v,3) for k,v in r.items() if k.startswith('diag_')})"
sbatch -p reqp -q requeue --gres=gpu:1 --array=44-51 scripts/run_deep.slurm
python scripts/collect.py          # then rsync results/results.jsonl (and results/preds_legacy_*gatgcn_oh_gated_*) back
python src/review_round.py         # section M (ablation) and D (reading: dead / ignored / used)
```

The reading rule (dead: zero-fraction > 0.90; ignored: input to hidden layer < 10% of ChemBERTa's; otherwise redundant)
and the rescue criterion for the `_norm` variant are fixed in the docstring of `src/review_round.py` before the runs.
Existing rows (tasks 0-43) are untouched; the new names never enter the Paper 1 v3 tables.

## 10. Quick checks for the "why do simple models suffice" discussion (review round 3)

Three checks, legacy set, 4 settings x 5 seeds. Rules are fixed in the docstring of `src/review_round.py` (sections F, L, R) before any run.

| what | tasks | cost | question |
|---|---|---|---|
| 10a feature families, `scripts/run_cpuchk.slurm`, `--task-kind baseline_cpu` | 0-3 | CPU, ~5 min per task | does LightGBM's signal sit in ECFP bits, in RDKit descriptors, or in ten bulk properties (size, lipophilicity, polarity, rings)? |
| 10b learning curve, same script | same tasks | included | does LightGBM keep improving from 50% to 100% of the 80% fit set? |
| 10c graph-branch remedies, `scripts/run_deep.slurm` | 52-55 `_aux`, 56-59 `_mdrop`, 60-63 `_auxmd` | GPU, 12 tasks x ~25 min (5 seeds each) | can the graph vector be made useful (auxiliary graph-only loss, weight 0.5; ChemBERTa-vector dropout, p = 0.3; both), or is it redundant? |

The remedy variants use the `_norm` architecture (LayerNorm per branch, no terminal ReLU, so the graph vector is alive) and, like the earlier diagnostics, record the branch ablation and `diag_*` metrics; the auxiliary variants also record `aux_gnn_roc_auc`, the test ROC-AUC of the graph vector's own classifier.

```bash
git pull
# smoke tests: one seed, one task each
sbatch -p reqp -q requeue --array=3 --export=ALL,SEEDS=0 scripts/run_cpuchk.slurm
sbatch -p reqp -q requeue --gres=gpu:1 --array=52 --export=ALL,SEEDS=0 scripts/run_deep.slurm
sbatch -p reqp -q requeue --gres=gpu:1 --array=60 --export=ALL,SEEDS=0 scripts/run_deep.slurm
# check: grep -h . results/shard_cpuchk_3.jsonl | python -c "import sys,json; [print(r['model'], round(r['roc_auc'],4)) for r in map(json.loads, sys.stdin)]"
#        python -c "import json; r=json.loads(open('results/shard_deep_52.jsonl').readline()); print(round(r['aux_gnn_roc_auc'],3), round(r['roc_auc'],3))"
# full runs
sbatch -p reqp -q requeue --array=0-3 scripts/run_cpuchk.slurm
sbatch -p reqp -q requeue --gres=gpu:1 --array=52-63 scripts/run_deep.slurm
python scripts/collect.py          # then rsync results/results.jsonl back (preds for the remedy variants are saved too; not needed)
python src/review_round.py         # sections F, L, R print the data and the pre-declared RULE lines
```

Existing rows (tasks 0-51) are untouched, and the new model names never enter the Paper 1 v3 tables. Smoke-test shards are re-used by the full runs (finished seeds are skipped), so with SEEDS=0 already done the full run only adds seeds 1-4 for those tasks.

## 11. SHAP attribution of the LightGBM baseline (interpretability)

`src/shap_lgbm.py` fits the `lgbm` baseline (same settings, 80% fit set) and computes exact TreeSHAP with LightGBM's own `pred_contrib` (no `shap` package, no new dependency; env `bace` as for the other CPU jobs). Per setting it writes `results/shap/<scheme>_<split>/`: `global_features.csv` (mean |SHAP|, direction, an example fragment for each top ECFP bit), `global_top.png`, `molecules.csv` + `mol_*.svg` (confident actives/inactives and the worst errors, atoms coloured green = towards active, red = towards inactive), `smarts.csv` (exploratory substructure groups), `summary.json` (family shares, additivity check, rank stability over seeds 0-2).

```bash
git pull
sbatch -p reqp -q requeue --array=3 --export=ALL,SEEDS=0 scripts/run_shap.slurm     # smoke test: fold labels, random split, one seed (~3 min)
cat logs/shap_*_3.out | tail -5                                                       # expect 'additivity error' ~1e-8 and 'wrote .../results/shap/...'
rm -r results/shap
sbatch -p reqp -q requeue --array=0-3 scripts/run_shap.slurm                          # full: 4 settings x 3 seeds
tar czf shap_results.tgz results/shap                                                  # then, from your laptop:
# rsync -av <grid-user>@grid.wayne.edu:<path>/bace1-benchmark/shap_results.tgz .
```

The attributions explain this model, not the chemistry: ECFP bits are hashed (one bit can stand for several fragments), descriptor attributions cannot be drawn on atoms, and correlated features share credit. Rank stability across seeds is reported so that a ranking is not over-read.

## 12. v5 Stage A: seeds 5-9 for the Set A main-table models (no code change)
Frozen in `bace1_earlier_draft/PAPER1_V5_PLAN.md`. The scripts already take `SEEDS`; pass it as a shell variable in front of `sbatch`
(do NOT use `--export=ALL,SEEDS=5,6,7,8,9`: the commas split the list). New rows are appended to the existing per-task shards and
`collect.py` deduplicates on (dataset, scheme, split, model, seed), so seeds 0-4 are untouched. Set A is the default dataset tag.
Before the first collect, keep the 5-seed file used for v4: `cp results/results.jsonl results/results_v4_5seed.jsonl` (already in git).
`paper1_tables.py --results results/results_v4_5seed.jsonl --out <dir>` regenerates the v4 tables; the 10-seed file needs the v5 gates.

```bash
git pull
# 1. CPU, quick; check these first (a few minutes)
SEEDS=5,6,7,8,9 sbatch -p reqp -q requeue --array=0-3 scripts/run_baselines.slurm      # majority, lgbm, rf, svm
SEEDS=5,6,7,8,9 sbatch -p reqp -q requeue --array=0-3 scripts/run_baselines_tr.slurm   # train-only baselines (Table A7)
SEEDS=5,6,7,8,9 sbatch -p reqp -q requeue --array=0-3 scripts/run_cpuchk.slurm         # feature families, learning curve (Table A6)
# 2. GPU
SEEDS=5,6,7,8,9 sbatch -p reqp -q requeue --gres=gpu:1 --array=0-3 scripts/run_chemprop.slurm
SEEDS=5,6,7,8,9 sbatch -p reqp -q requeue --gres=gpu:1 --array=0-15,28-39 scripts/run_deep.slurm
#    0-15 = GINE grid (gnn_only, chemberta_only, concat_fusion, gated_fusion); 28-31 = gatgcn_oh_only; 32-39 = gatgcn_oh_concat/_gated
```
Optional later (appendix analyses at 10 seeds, about 2 GPU-h each block): `--array=40-43` (branch ablation), `--array=44-51` (diagnostic), `--array=52-63` (remedies).
Check: `python -c "import json,collections as c; print(sorted(c.Counter(json.loads(l)['seed'] for l in open('results/shard_base_0.jsonl'))))"` should list 0-9.


## 13. v5 stages B and C: tuned baselines and tuned deep models (`src/tune.py`, rule T1)
Frozen in `bace1_earlier_draft/PAPER1_V5_PLAN.md` (section 3, T1). Nested and validation-only: per (model, setting, seed) a fixed random search
(numpy RNG seed 12345, identical across seeds and settings, config 0 = the model's current default) trains every config on the train split,
selects on the validation split only, and reports the selected config's test metrics. Budgets include config 0: LightGBM 40, RF 40, SVM 9 (whole
C x gamma grid), ChemBERTa-only 12, gated GAT-GCN 12. Rows are named `<model>_tuned` (`lgbm_tuned`, `rf_tuned`, `svm_tuned`, `chemberta_only_tuned`,
`gatgcn_oh_gated_tuned`) with extra columns `cfg_id`, `cfg` (JSON string), `val_roc_auc`, `n_configs`, `n_failed`; deep rows also `lr_ratio` (= lr_bert / lr_rest)
and the `abl_*` / `diag_*` fields. Set A only (default dataset tag). Existing task indices, shard names and model rows are untouched.

Dropout in the deep search is the probability on EVERY dropout layer: the graph encoder's `Dropout`, the GAT attention dropout, and ChemBERTa's own hidden and
attention dropout (config 0 leaves each layer at its native p, graph 0.2 and ChemBERTa's own).

Local checks (no Grid): `python src/tune.py --selftest` (selection reads validation columns only, resume skips finished configs, sampler invariants) and
`python src/tune.py --dry-run [--kind cpu|deep] [--model M]` (prints the config lists, asserts they are identical for two different seeds).

```bash
git pull
conda activate bace
python src/tune.py --selftest && python src/tune.py --dry-run | grep '^=='        # 40, 40, 9, 12, 12 configs
```

### Smoke tests (do these before the full arrays)
CPU: one task each for LightGBM and SVM, seed 0, two configs (config 0 and one draw); check the shard has `cfg_id`, `val_roc_auc`, `n_configs=2`.
```bash
SEEDS=0 BUDGET=2 sbatch -p reqp -q requeue --array=0,8 scripts/run_tune_cpu.slurm
python -c "import json; [print({k: r[k] for k in ('model','cfg_id','val_roc_auc','n_configs','roc_auc')}) for t in (0,8) for r in map(json.loads, open(f'results/shard_tune_cpu_{t}.jsonl'))]"
```
Deep: seed 0, config 0 only (`BUDGET=1`), all 8 (model, setting) tasks (index = seed*8 + model_index*4 + setting_index, so seed 0 is `--array=0-7`).
```bash
BUDGET=1 sbatch -p reqp -q requeue --gres=gpu:1 --array=0-7 scripts/run_tune_deep.slurm
python - <<'PY'
import json
stored = {}
for l in open('results/results_v4_5seed.jsonl'):
    r = json.loads(l)
    if r.get('dataset', 'legacy') == 'legacy' and r['seed'] == 0: stored[(r['model'], r['scheme'], r['split'])] = r['roc_auc']
bad = 0
for t in range(8):
    r = json.loads(open(f'results/shard_tune_deep_{t}.jsonl').readline())
    m = r['model'].replace('_tuned', ''); s = stored[(m, r['scheme'], r['split'])]
    ok = abs(r['roc_auc'] - s) <= 0.02; bad += not ok
    print(f"{m:16s} {r['scheme']:24s} {r['split']:9s} tuned-cfg0 {r['roc_auc']:.4f}  stored {s:.4f}  diff {r['roc_auc']-s:+.4f}  {'ok' if ok else 'FAIL'}")
print('ACCEPT' if not bad else f'REJECT: {bad} task(s) differ by more than 0.02')
PY
```
Acceptance rule (deep): config 0, seed 0, test ROC-AUC within 0.02 of the stored `chemberta_only` / `gatgcn_oh_gated` seed-0 value in every one of the 8 tasks
(GPU kernels are not bit-deterministic, so 1e-4 is not expected here). If any task is outside 0.02 do not start the full deep array. The gated config 0 row
must also contain `abl_zero_gnn_roc_auc`. Smoke logs and shards are reused by the full runs: finished configs are skipped, and a shard row written with a smaller
`n_configs` is superseded by the later row for the same (dataset, scheme, split, model, seed) when `collect.py` keeps the last line.

### Full runs, in this order (CPU first)
```bash
# 1. CPU: 12 tasks = lgbm 0-3, rf 4-7, svm 8-11 (setting = index % 4: drop/scaffold, drop/random, fold/scaffold, fold/random); seeds 0-9 inside each task
sbatch -p reqp -q requeue --array=0-11 scripts/run_tune_cpu.slurm
# 2. deep, seeds 0-4 (tasks 0-39), then, after looking at them, seeds 5-9 (tasks 40-79)
sbatch -p reqp -q requeue --gres=gpu:1 --array=0-39  scripts/run_tune_deep.slurm
sbatch -p reqp -q requeue --gres=gpu:1 --array=40-79 scripts/run_tune_deep.slurm
```
A task that is preempted or hits the wall clock is resubmitted unchanged (`--array=<index>`): finished configs are read from `results/tune/` and skipped.
Time limits are 4 h (CPU) and 1.6 h (deep); the stored default runs (median / max seconds per run, 20 runs each) are LightGBM 12 / 676, RF 3.4 / 5.7,
SVM 162 / 286, ChemBERTa-only 67 / 132, gated 264 / 485, so 12 gated configs take about 53 min at the median and up to about 97 min at the maximum
(batch size 32 is slower); the resume rule covers the tail. Config failures (for example an out-of-memory) are logged with `status: failed` in the per-config file,
counted in `n_failed`, and never replaced.

### Collect
```bash
python scripts/collect.py          # on the Grid: merges shard_tune_cpu_*.jsonl and shard_tune_deep_*.jsonl with all other shards
rsync -av <grid-user>@grid.wayne.edu:~/bace1-benchmark/results/results.jsonl results/        # from your laptop
rsync -av <grid-user>@grid.wayne.edu:~/bace1-benchmark/results/tune/ results/tune/            # per-config logs (T5 and the T4 ablation by config need them)
```
`collect.py` dedups on (dataset, scheme, split, model, seed), so the `_tuned` rows do not collide with the default rows. Expected after the full arrays:
4 settings x 10 seeds = 40 rows for each of the five `_tuned` models. Selection is reproducible from `results/tune/*.jsonl` (columns `cfg_id`, `val_roc_auc`).

### 13a. Tasks that died with `CUDA error: no kernel image is available` (Blackwell GPU nodes)
`torch==2.4.1` ships no kernels for Blackwell cards (`NVIDIA RTX PRO 4000 Blackwell`, sm_120); a task that lands on such a node fails every config, and the old code logged all of them as `failed`
(a logged failure counts as done, so a plain resubmission would skip them). Now `run_tune_deep.slurm` stops in a preflight on such a node before logging anything, and `RETRY_FAILED=1` reruns configs already logged as failed
(the failed lines stay in the file; an ok result supersedes them). Cleanup and resubmission:
```bash
git pull
# 1. which tasks have no reported row, and which nodes they ran on
python -c "import os; print(','.join(str(t) for t in range(80) if not os.path.exists(f'results/shard_tune_deep_{t}.jsonl') or os.path.getsize(f'results/shard_tune_deep_{t}.jsonl')==0))"
sacct -j <jobid> --format=JobID%20,State,NodeList,Elapsed | grep -v COMPLETED
sinfo -p reqp -o "%N %G" | head      # find the Blackwell nodes
# 2. resubmit only those tasks, away from those nodes
RETRY_FAILED=1 sbatch -p reqp -q requeue --gres=gpu:1 --exclude=<blackwell-node-list> --array=<the list from step 1> scripts/run_tune_deep.slurm
```
Tasks that finished on other nodes are untouched (their rows exist and are skipped). Running on a Blackwell node needs a torch build with CUDA >= 12.8; that is an environment change for the whole campaign, so it is not done here.

## 15. Results flow and git hygiene (written 2026-11-02)
Rule: **never track a path the Grid writes.** Code goes local -> Grid by `git push` / `git pull`; results go Grid -> local by `rsync`, never by git.
- Written by the Grid and therefore git-ignored: `results/results.jsonl`, `results/shard_*.jsonl`, `results/preds_*.csv`, `results/tune/`, `logs/`, `.hf_cache/`.
- Evidence worth keeping is committed under NEW names the Grid never writes: `results/results_v4_5seed.jsonl`, `results/frozen/results_v5_10seed.jsonl`, `results/frozen/tune_logs_v5.tgz`, `results/frozen/MANIFEST.txt` (sha256 and provenance). A snapshot is a copy made after a collect, never edited, and a later campaign gets a new file (`results/frozen/results_<tag>.jsonl`), not an overwrite.
- Do not `git add -f results/results.jsonl` or `results/tune/`: once tracked, the Grid's next collect or tuning run modifies a tracked file and `git pull` refuses with "Your local changes ... would be overwritten".
- Pull the code first, then run: `git pull` on the Grid should print only code files. If it stops with "untracked working tree files would be overwritten" (a path the Grid generated is now also tracked, which happened in principle with `results/shap/` after commit ee5bb1b), move the Grid's copy aside, pull, and compare:
  `mv results/shap results/shap_grid_$(date +%F) && git pull && diff -r results/shap results/shap_grid_* | head`
  If it stops with "local changes ... would be overwritten" for a tracked file: `git stash && git pull && git stash pop` (or `git checkout -- <file>` if the Grid's edit is not wanted).
- Rule C at ten seeds needs the seed 5-9 prediction files of the two models it compares. From the LOCAL machine (replace the host):
  `rsync -av --include='preds_legacy_*_lgbm_[5-9].csv' --include='preds_legacy_*_gatgcn_oh_gated_[5-9].csv' --exclude='*' <grid-host>:drug-discovery-thesis/bace1-benchmark/results/ bace1-benchmark/results/`
  then `python src/review_round.py --only C --k 10` (it prints "predictions missing" for any cell that lacks a seed).


## 16. v5 Stage D: learning curve (D1), checkpoint swap (D2), descriptor access (D4)
Rules, frozen before any run: `bace1_earlier_draft/PAPER1_V5_STAGE_D_RULES.md` (commit it first). Set A only, seeds 0-4, default configuration. Code is additive: tasks 0-63, shard names and every
existing row are untouched. New tasks are appended to the deep grid and run through the existing `scripts/run_deep.slurm`; shards are `results/shard_deep_<task>.jsonl` (indices >= 64, so no collision).
Within each block the setting order is drop/scaffold, drop/random, fold/scaffold, fold/random (as everywhere in the deep grid); each task runs the five seeds.

| tasks | block | rows (`model`) | runs |
|---|---|---|---|
| 64-67 / 68-71 | D4 | `chemberta_desc` / `chemberta_ecfp` | 20 + 20 |
| 72-75 / 76-79 / 80-83 | D1, ChemBERTa-only at 25 / 50 / 75% of the training split | `chemberta_only_f25` / `_f50` / `_f75` | 20 each |
| 84-87 / 88-91 / 92-95 | D1, gated GAT-GCN at 25 / 50 / 75% | `gatgcn_oh_gated_f25` / `_f50` / `_f75` | 20 each |
| 96-99 / 100-103 / 104-107 / 108-111 | D2, checkpoint `mlm77` / `mtr77` / `pubchem10m` / `molformer` | `chemberta_only_ck_<tag>` | 20 each |

D1 = 120 runs, D4 = 40, D2 = 60 for the three RoBERTa-type candidates and 80 with MoLFormer (the brief says "up to about 60"; the fourth candidate adds 20). D2 tags map to the hub names in `src/bench.py` `D2_CKPTS`
(`DeepChem/ChemBERTa-77M-MLM`, `DeepChem/ChemBERTa-77M-MTR`, `seyonec/PubChem10M_SMILES_BPE_450k`, `ibm/MoLFormer-XL-both-10pct`); these names are UNVERIFIED until step 1 below. Run only the D2 tasks of VERIFIED tags.
A D2 task sets `BACE_CHEMBERTA` itself from its row name (`src/bench.py`), and `deep.py` refuses to run if the process checkpoint does not match the row name. `BACE_CHEMBERTA` unset = the default checkpoint, and all existing rows are written as before.

**Cost (estimate, not measured for these variants).** From the stored default per-run medians (ChemBERTa-only 67 s, gated 264 s; section 13): D1 about 0.6 GPU-h (ChemBERTa-only) + 2.2 GPU-h (gated), D4 about 0.8 GPU-h, D2 about 1 GPU-h,
plus about a minute per task for dataset construction and model load (and the one-off RDKit descriptor computation in each D4 task): roughly 5-6 GPU-h. The planning budget in the brief is 15-20 GPU-h. Each task is far below the 8 h limit of `run_deep.slurm`.

### 1. Login node: verify and fetch the D2 checkpoints (needs internet; compute nodes have none)
```bash
git pull
conda activate bace
python scripts/prefetch_models.py --verify 2>&1 | tee prefetch_verify.log
```
Per candidate it prints: resolves on the hub or not; the model card's lines that mention corpus, size or objective (verbatim) and any `datasets` metadata; `config.json` fields; parameters counted from the loaded model; whether any encoder weight is missing
from the checkpoint (that fails the candidate); a forward pass; an offline reload. It ends with `VERIFIED_TAGS=<tags>`. Read the card excerpts yourself and report the VERIFIED tags and the corpus statements back; if a card states no corpus, say so, nothing is inferred.
MoLFormer executes code from the hub (`trust_remote_code`): it is skipped unless you read the repository code and rerun with `--trust-remote-code`. If nothing resolves, D2 is "not run" and D1 and D4 go ahead. The default checkpoint is untouched (`python scripts/prefetch_models.py` without arguments behaves as before).

### 2. Smoke tests (one seed, one setting: task 1 = drop_intermediate / scaffold). Do these before the arrays
```bash
for m in chemberta_only chemberta_only_f100 chemberta_only_f50 gatgcn_oh_gated_f25 chemberta_desc chemberta_ecfp; do
  MODELS=$m SEEDS=0 sbatch -p reqp -q requeue --gres=gpu:1 --array=1 scripts/run_deep_smoke.slurm
done
# one per VERIFIED checkpoint, e.g.:
MODELS=chemberta_only_ck_mlm77 SEEDS=0 sbatch -p reqp -q requeue --gres=gpu:1 --array=1 scripts/run_deep_smoke.slurm
# when all have finished (they write results/smoke_1_<model>.jsonl, which collect.py ignores):
python scripts/check_stage_d_smoke.py
```
Acceptance (fixed in advance, implemented in `scripts/check_stage_d_smoke.py`): default `chemberta_only` and `chemberta_only_f100` (= `train_frac=1.0`), seed 0, test ROC-AUC each within 0.02 of the stored default seed-0 value in `results/frozen/results_v5_10seed.jsonl`
(GPU runs are not bit-deterministic; the same rule as section 13); every other smoke row has a finite validation ROC-AUC above 0.5 and carries `n_train` (expected 2106 for `_f50` and 1053 for the gated `_f25` on this setting, 4212 training molecules),
`n_feat` (descriptor and ECFP columns that survive the zero-variance drop on the training split) or `ckpt`. The script exits 1 and prints REJECT otherwise; **do not start the arrays after a REJECT** (a failure of the default or `_f100` row means the
code change altered default behaviour: stop and report, do not loosen the 0.02). Smoke rows are not results and are never collected. If a smoke job dies with `CUDA error: no kernel image is available`, it landed on a Blackwell node: resubmit with `--exclude=<node>` (section 13a).

### 3. Arrays (after step 2 prints ACCEPT)
```bash
SEEDS=0,1,2,3,4 sbatch -p reqp -q requeue --gres=gpu:1 --array=64-71 scripts/run_deep.slurm      # D4
SEEDS=0,1,2,3,4 sbatch -p reqp -q requeue --gres=gpu:1 --array=72-95 scripts/run_deep.slurm      # D1
SEEDS=0,1,2,3,4 sbatch -p reqp -q requeue --gres=gpu:1 --array=96-99,100-103 scripts/run_deep.slurm   # D2: only the tag ranges that VERIFIED (96-99 mlm77, 100-103 mtr77, 104-107 pubchem10m, 108-111 molformer)
```
A preempted or failed task is resubmitted unchanged (`--array=<index>`): finished seeds are read from its shard and skipped.

### 4. Collect, copy back, evaluate
```bash
python scripts/collect.py          # on the Grid (it prints the legacy-set coverage; Stage D rows are not in its coverage lines)
python -c "import json,collections as c; n=c.Counter(r['model'] for r in map(json.loads,open('results/results.jsonl'))); print({m:n[m] for m in sorted(n) if m in ('chemberta_desc','chemberta_ecfp') or '_f25' in m or '_f50' in m or '_f75' in m or '_ck_' in m})"   # expect 20 per model
rsync -av <grid-user>@grid.wayne.edu:~/bace1-benchmark/results/results.jsonl results/        # from your laptop (same host/path form as section 13)
python src/review_round.py --only D --k 5 --results results/results.jsonl
```
`--only D` reads the comparators (default `chemberta_only`, `gatgcn_oh_gated`, `lgbm`, `lgbm_f*`, seeds 0-4) from `results/frozen/results_v5_10seed.jsonl` (`--base FILE` overrides) and the Stage D rows from `--results`; it prints "rows missing" instead of a verdict for any cell without all five seeds.
Snapshot the Stage D evidence after the final collect under a new name, as in section 15: `cp results/results.jsonl results/frozen/results_v5_stageD.jsonl` (never overwrite an existing snapshot).


## 17. v5 Stage E: does the graph-branch conclusion survive a stronger sequence encoder? (rules E1, E2)
Rules, frozen before any run: `bace1_earlier_draft/PAPER1_V5_STAGE_E_RULES.md` (commit it first). Set A only, seeds 0-4, default configuration, no tuning. Code is additive: tasks 0-111, shard names and every existing row are untouched.
New tasks 112-127 run through the existing `scripts/run_deep.slurm`; shards are `results/shard_deep_<task>.jsonl`. Within each block the setting order is drop/scaffold, drop/random, fold/scaffold, fold/random; each task runs the five seeds.

| tasks | rows (`model`) | variant | checkpoint (hub name, as in D2) | runs |
|---|---|---|---|---|
| 112-115 | `gatgcn_oh_gated_ablate_ck_mtr77` | default gated model + ablation record | `mtr77` = `DeepChem/ChemBERTa-77M-MTR` (hidden 384) | 20 |
| 116-119 | `gatgcn_oh_gated_ablate_ck_pubchem10m` | same | `pubchem10m` = `seyonec/PubChem10M_SMILES_BPE_450k` (hidden 768) | 20 |
| 120-123 | `gatgcn_oh_gated_auxmd_ck_mtr77` | LayerNorm + aux graph loss + ChemBERTa-vector dropout | `mtr77` | 20 |
| 124-127 | `gatgcn_oh_gated_auxmd_ck_pubchem10m` | same | `pubchem10m` | 20 |

80 runs. A Stage E task sets `BACE_CHEMBERTA` itself from its row name (`src/bench.py`, same mechanism as D2; one checkpoint per process, two checkpoints in one `--models` list are refused), and `deep.py` refuses to run if the process checkpoint does not match the row name.
Default-checkpoint behaviour is unchanged (`BACE_CHEMBERTA` unset = `seyonec/ChemBERTa-zinc-base-v1`, no `ckpt` field in the row). The comparator rows `chemberta_only_ck_<tag>` (D2, 20 per checkpoint) are already in `results/frozen/results_v5_stageD.jsonl`; nothing of D2 is rerun.
Both checkpoints are already in the Grid's `.hf_cache` from D2, so no login-node fetch is needed; if `git status` shows the cache was cleared, rerun `python scripts/prefetch_models.py --verify` on the login node first (compute nodes have no internet).

Width: the gate, the first head layer and (for `_auxmd`) the ChemBERTa LayerNorm take their width from the checkpoint's `hidden_size`: 64 + 384 = 448 for `mtr77`, 64 + 768 = 832 for `pubchem10m`. Nothing in `Model` is hard-coded to 768 or 832.

**Cost (estimate, not measured for these variants).** From the stored default medians (gated 264 s per run, section 13): 80 runs is about 6-7 GPU-h of training, plus about a minute per task for dataset construction and model load; the brief's budget is about 10 GPU-h. Each task is far below the 8 h limit of `run_deep.slurm`.

### 1. Smoke tests (one seed, one setting: task 1 = drop_intermediate / scaffold). Do these before the arrays
Blackwell GPU nodes have no torch 2.4.1 kernels (section 13a): add `--exclude=<blackwell-node-list>` (find it with `sinfo -p reqp -o "%N %G" | head`) to every submit line below.
```bash
git pull
for m in gatgcn_oh_gated_ablate gatgcn_oh_gated_ablate_ck_mtr77 gatgcn_oh_gated_ablate_ck_pubchem10m gatgcn_oh_gated_auxmd_ck_mtr77 gatgcn_oh_gated_auxmd_ck_pubchem10m; do
  MODELS=$m SEEDS=0 sbatch -p reqp -q requeue --gres=gpu:1 --exclude=<blackwell-node-list> --array=1 scripts/run_deep_smoke.slurm
done
# when all five have finished (they write results/smoke_1_<model>.jsonl, which collect.py ignores; delete a smoke file before rerunning that model, the runs append):
python scripts/check_stage_e_smoke.py
```
Acceptance (fixed in advance, implemented in `scripts/check_stage_e_smoke.py`): the default-checkpoint `gatgcn_oh_gated_ablate`, seed 0, drop / scaffold, has test ROC-AUC within 0.02 of the stored seed-0 value in `results/frozen/results_v5_stageD.jsonl`
(GPU runs are not bit-deterministic; the same rule as sections 13 and 16) and no `ckpt` field; each of the four Stage E smoke rows has a finite validation ROC-AUC above 0.5, `ckpt` equal to the hub name of its tag, and finite zero/mean x gnn/bert ablation fields and `diag_*` fields
(`_auxmd` also `aux_gnn_roc_auc`). The script prints ACCEPT or REJECT; **do not start the arrays after a REJECT** (a failure of the default-checkpoint row means the code change altered default behaviour: stop and report, do not loosen the 0.02).
Smoke rows are not results and are never collected. If a job dies with `CUDA error: no kernel image is available`, it landed on a Blackwell node: resubmit with `--exclude=<node>`.

### 2. Arrays (after step 1 prints ACCEPT)
```bash
SEEDS=0,1,2,3,4 sbatch -p reqp -q requeue --gres=gpu:1 --exclude=<blackwell-node-list> --array=112-127 scripts/run_deep.slurm
#   112-115 ablate/mtr77, 116-119 ablate/pubchem10m, 120-123 auxmd/mtr77, 124-127 auxmd/pubchem10m  (any sub-range works: --array=112-119 for the ablate rows only)
```
A preempted or failed task is resubmitted unchanged (`--array=<index>`): finished seeds are read from its shard and skipped. A run is rerun, never dropped.
A preempted task (`CANCELLED ... DUE TO PREEMPTION`) is requeued by Slurm on its own; do not resubmit it while `squeue` shows it. Observed on this array (2026-11-04): tasks 121-127 all failed on node `msa2` with `FAILED 0:53`, 00:00:00 elapsed and no `logs/deep_<jobid>_<task>.out`
(the script never started; cause not established), while the other tasks ran normally on other nodes. Resubmit such tasks with `--exclude=msa2,<blackwell-node-list>`.

### 3. Collect, copy back, evaluate
```bash
python scripts/collect.py          # on the Grid
python -c "import json,collections as c; n=c.Counter(r['model'] for r in map(json.loads,open('results/results.jsonl'))); print({m:n[m] for m in sorted(n) if m.startswith('gatgcn_oh_gated_') and '_ck_' in m})"   # expect 20 per model name, 80 in all
rsync -av <grid-user>@grid.wayne.edu:~/bace1-benchmark/results/results.jsonl results/        # from your laptop (same host/path form as section 13)
python src/review_round.py --only E --k 5 --results results/results.jsonl
```
`--only E` reads the Stage E rows from `--results` and the comparators (`chemberta_only_ck_<tag>`, `lgbm`, seeds 0-4) from `results/frozen/results_v5_stageD.jsonl` (`--base FILE` overrides). It prints, per (variant, checkpoint) cell, the per-setting numbers (ROC-AUC of the variant and of the comparator, E2 difference with p,
zero-graph difference with p, LightGBM) and one `RULE E1` and one `RULE E2` line, then the multiplicity count and the overall `RULE E` line; for a cell without five seeds in every setting it prints "rows missing" instead of a verdict.
Snapshot after the final collect under a new name, as in section 15 (never overwrite an existing snapshot) and add the MANIFEST entry: `cp results/results.jsonl results/frozen/results_v5_stageE.jsonl && sha256sum results/frozen/results_v5_stageE.jsonl`.
