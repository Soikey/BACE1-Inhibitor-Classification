# BACE1 classification: curated datasets, split indices, core code, tuning logs, attribution tables and per-seed results

Supplementary data and code for *Does a Graph Branch Help a Chemical Language Model? A Controlled Evaluation of Gated GNN-ChemBERTa Fusion for BACE1 Classification* (Tabassum, Shadid, Youssouf; manuscript). Everything derives from the public ChEMBL database (target CHEMBL4822, human BACE1). The package is deliberately lean: the two datasets, the core code, the frozen results and the files the paper's claims rest on.

## What is here

| path | content |
|---|---|
| `bace1-benchmark/data/bace1_bioactivity_data_curated.csv` | **Set A**: 7,459 compounds (ChEMBL identifier, canonical SMILES, IC50 in nM, class active / intermediate / inactive; active IC50 <= 1,000 nM, inactive >= 10,000 nM) |
| `bace1-benchmark/data/curated.csv` | **Set B**: 8,739 compounds rebuilt from ChEMBL 37 by `src/curate.py` (median pIC50 over replicates per InChIKey, active pIC50 >= 6, inactive <= 5) |
| `bace1-benchmark/data/provenance.json`, `DATASET_CARD.md` | audit log of Set B (ChEMBL version, dates, row counts after every filtering step) and the dataset card |
| `bace1-benchmark/src/` | the core code: `bench.py` (baselines, splits, metrics, task grid), `deep.py` (GAT-GCN, ChemBERTa and the fusion models), `chemprop_runner.py`, `tune.py` (the validation-only search), `review_round.py` (rules C, D, E, F, L, R), `tune_analysis.py` (rules T2-T5), `paper1_tables.py` (accessors and gates imported by `tune_analysis.py`; the LaTeX table generation of the manuscript is not part of this package), `shap_lgbm.py`, `post_hoc_ecfp_mlp.py`, `posthoc_audit.py`, `curate.py` (**the ChEMBL query and the curation of Set B**; needs internet and re-queries the live ChEMBL), `export_splits.py`, `summarise_results.py` |
| `bace1-benchmark/results/frozen/results_v5_stageE.jsonl` | **every run of the study** (1,721 rows): one line per dataset, label scheme, split, model and seed with accuracy, balanced accuracy, ROC-AUC, PR-AUC, MCC, F1, confusion counts, learned gate means, branch-ablation and diagnostic values |
| `bace1-benchmark/results/frozen/results_v5_posthoc.jsonl` | 40 post hoc rows (an ECFP4-only MLP without ChemBERTa; not pre-declared) |
| `bace1-benchmark/results/frozen/tune_logs_v5.tgz` | the 200 per-configuration logs of the hyperparameter search (restore with `tar xzf ... -C results`) |
| `bace1-benchmark/results/frozen/splits_v5.csv` | **split indices**: one row per (dataset, scheme, split, seed, compound identifier, partition in {train, val, test}); 60 cells (Set A seeds 0-9, Set B seeds 0-4) |
| `bace1-benchmark/results/per_run_results.csv`, `summary_by_model.csv` | **machine-readable tables**: the main metrics of every run, and their mean, s.d. and number of seeds per (dataset, label scheme, split, model). `python src/summarise_results.py` regenerates both |
| `bace1-benchmark/results/shap/<scheme>_<split>/` | TreeSHAP result tables of the LightGBM baseline for all four settings (seeds 0-2): `global_features.csv`, `summary.json`, `molecules.csv` |
| `bace1-benchmark/results/preds_legacy_rule_c_10seed.zip` | per-compound test probabilities of LightGBM and the gated model on Set A, four settings, seeds 0-9 (80 files; the inputs of rule C) |
| `bace1-benchmark/docs/GRID_COMMANDS.md` | the exact cluster commands of each stage, kept as the dated runbook |
| `bace1_earlier_draft/` | **the dated texts of the pre-declared rules** (`PAPER1_V5_PLAN.md`: tuning protocol and rules T1-T5; `PAPER1_V5_FRAMING.md`; `PAPER1_V5_STAGE_D_RULES.md`; `PAPER1_V5_STAGE_E_RULES.md`) and `PREDECLARATION_INDEX.md`, which lists every rule with the file and git commit date of its declaration |
| `requirements.txt`, `MANIFEST.sha256` | pinned software of record (versions printed on the Grid); sha256 of every file in this package |

Internal names: the code and the result files call Set A **legacy** and Set B **rebuilt**; label schemes are `intermediate_as_inactive` (**fold**) and `drop_intermediate` (**drop**); splits are `random` (stratified) and `scaffold` (per-seed shuffled Bemis-Murcko groups). Rows whose model name ends in `_tuned` are the validation-selected configuration of that model; the others use default settings.

**Names in the manuscript and in this record.** The manuscript's rule names and the labels used here: tuning rule = T2, gap rule = T3, branch rule = T4, ratio summary = T5, deep curve rule = D1, checkpoint rule = D2, input-feature rule = D4, encoder-branch rule = E1, encoder-fusion rule = E2, remedy rule = R, feature-family rule = F, LightGBM curve rule = L, ensemble rule = C. "Stage D" is the manuscript's *post-tuning diagnostics* and "Stage E" its *stronger-checkpoint check*. A third Stage D check, D3 (an edge-aware encoder), was dropped before any run and never run.

ChEMBL release of each set. Set B: ChEMBL 37 (release date 2026-05-01, retrieved 2026-09-09; `data/provenance.json`). Set A: **UNRESOLVED, for the authors to fill: no committed file states the ChEMBL release Set A was extracted from.**

## Reproducing the results (CPU only, from `bace1-benchmark/`)

```bash
pip install -r ../requirements.txt     # LightGBM needs libomp on macOS; the deep models need torch
python src/summarise_results.py        # per_run_results.csv and summary_by_model.csv
# tuning rules T2-T5 (reads results/results.jsonl and results/tune/; writes ../bace1_earlier_draft/revised_v5/paper1_tuned.tex)
cp results/frozen/results_v5_stageE.jsonl results/results.jsonl && tar xzf results/frozen/tune_logs_v5.tgz -C results
python src/tune_analysis.py
# rule C (ensemble), ten seeds; rules D and E
unzip results/preds_legacy_rule_c_10seed.zip -d results
python src/review_round.py --only C --k 10
python src/review_round.py --only D --k 5 --results results/frozen/results_v5_stageE.jsonl
python src/review_round.py --only E --k 5 --results results/frozen/results_v5_stageE.jsonl
python src/posthoc_audit.py            # post hoc analyses: Holm adjustments, tuning headroom, readout variants, seed blocks
python src/export_splits.py --out /tmp/splits_v5.csv   # regenerates the split indices and checks the test-set sizes against the results
```

## Re-running models

Baselines run on CPU, for example `python src/bench.py --scheme drop_intermediate --split scaffold --models lgbm,rf,svm --seeds 0,1,2,3,4` (Set B: prefix `BACE_DATA=$PWD/data/curated.csv BACE_DATASET_TAG=rebuilt`). The deep models need a GPU and the ChemBERTa weights (`seyonec/ChemBERTa-zinc-base-v1`, downloaded from the Hugging Face hub on first use; on a cluster without internet fetch them first). The task grid of each stage is `deep_tasks()` in `src/bench.py`, and `docs/GRID_COMMANDS.md` gives the cluster commands. GPU kernels are not bit-deterministic, so a rerun of a deep model can differ from the logged value (by about 0.01 ROC-AUC per seed); the logged values are the ones reported in the paper.

## Protocol in one paragraph

70/10/20 train/validation/test split. Selection of anything (configurations, checkpoints, epochs) uses the validation split only; the test split is read once per run. Set A: ten seeds (0-9) for the main comparison (default and tuned), five seeds (0-4) for the post-tuning diagnostics, the stronger-checkpoint check, the post hoc network, the branch diagnostic and the remedies, three seeds (0-2) for SHAP. Set B: five seeds. ROC-AUC is computed from predicted probabilities. Paired two-sided t-tests over shared seeds, unadjusted unless a rule says Holm.

## Licence

The curated data (and results derived from them) are derived from ChEMBL, which is distributed under CC BY-SA 3.0; they are released under **CC BY-SA 4.0** with attribution to ChEMBL (Zdrazil et al., Nucleic Acids Res. 2024; Gaulton et al., Nucleic Acids Res. 2012). The code is released under the **MIT licence**. See `LICENSE.md`.

## Citation

> Tabassum, M., Shadid, M. A. H., Youssouf, N. (2026). *BACE1 classification: curated datasets, split indices, core code, tuning logs, attribution tables and per-seed results* (v1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25646209
