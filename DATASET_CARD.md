# BACE1 (CHEMBL4822) rebuilt bioactivity benchmark — dataset card

Rebuilt IC50 bioactivity set for human beta-secretase 1 (BACE1), pulled from ChEMBL and
curated by a scripted, auditable pipeline (`src/curate.py`) for the re-evaluation of a
GNN+ChemBERTa fusion model originally proposed in an undergraduate thesis. This card
describes `data/curated.csv`, `data/folds.csv`, and `data/provenance.json`.

## KNOWN LIMITATIONS — read this before using the set

- **After dropping the intermediate pIC50 band — the labeling scheme this benchmark's
  headline numbers use — the set is 81.0% active (5,753 active / 1,347 inactive = 7,100
  compounds).** This is *more* imbalanced than the 7,459-compound legacy set it replaces
  (78.7% active, 4,735/6,018, after the same drop), not less.
- **Accuracy is not a usable metric on this set.** Under a scaffold split the majority-class
  baseline alone exceeds 90% accuracy. Report balanced accuracy, MCC, and probability-based
  ROC-AUC, always alongside a majority-class baseline.
- The full three-way label split (active / intermediate / inactive) is 65.8% / 18.8% / 15.4%
  of all 8,739 compounds; the 81.0% figure above applies only after intermediates are
  dropped, which is what `bench.py --scheme drop_intermediate` does.
- 633 compounds (7.2% of the set) carry a `replicate_disagreement` flag (see below). This
  flag is informational — it has **not** been used to filter or exclude any compound from
  `curated.csv`. Anyone excluding these compounds for a robustness check should say so.
- 569 compounds (6.5%) rest on at least one censored (`>`/`<`) measurement rather than an
  exact value.

## Provenance

| field | value |
|---|---|
| source | ChEMBL |
| database version | ChEMBL_37 |
| ChEMBL release date | 2026-05-01 |
| retrieved | 2026-09-09 |
| target | CHEMBL4822 (Beta-secretase 1, *Homo sapiens*) |
| activity type | IC50, standard_units == nM |
| final compound count | 8,739 |
| SHA-256 of `curated.csv` | `9719d2d7b482a9b6fbebb73a09d0159cb533238eabad253b7e2aba078c48b22b` |

Verify the file you have with:
```bash
shasum -a 256 data/curated.csv
```

Full raw ChEMBL API status response at retrieval time is preserved in
`data/provenance.json` under `chembl_status`.

## Curation log

Produced by `src/curate.py`, run once against the ChEMBL API. Every step is logged with the
row counts before/after and why rows were removed; nothing here is transcribed by hand.

| step | before | after | removed | note |
|---|---|---|---|---|
| fetched IC50 activities | 13,777 | 13,777 | 0 | target=CHEMBL4822 |
| units == nM | 13,777 | 13,614 | 163 | |
| usable relation | 13,614 | 13,541 | 73 | kept 630 censored records that are informative |
| valid positive value | 13,541 | 13,541 | 0 | |
| has SMILES | 13,541 | 13,539 | 2 | |
| standardized OK | 13,539 | 13,539 | 0 | salt strip, normalize, neutralize |
| dedup by InChIKey | 13,539 | 8,739 | 4,800 | replicates -> median pIC50 |

"Standardized OK" = RDKit `MolStandardize`: largest-fragment choice (salt/solvent strip),
`Normalizer`, then `Uncharger` (neutralize), followed by `SanitizeMol`. Canonical SMILES and
InChIKey are computed from the standardized molecule.

## Class balance and pIC50 thresholds

pIC50 = 9 − log10(IC50 in nM), taken from the **median** across replicate measurements per
InChIKey (see dedup step above).

- `active_cut` = 6.0 → `class == "active"` if pIC50 ≥ 6.0
- `inactive_cut` = 5.0 → `class == "inactive"` if pIC50 ≤ 5.0
- `5.0 < pIC50 < 6.0` → `class == "intermediate"`

| class | n | % of 8,739 |
|---|---|---|
| active | 5,753 | 65.8% |
| intermediate | 1,639 | 18.8% |
| inactive | 1,347 | 15.4% |

`bench.py --scheme drop_intermediate` drops the intermediate band before training/scoring;
that is the scheme behind this benchmark's headline numbers, and it is what produces the
81.0%-active figure in KNOWN LIMITATIONS.

## Scaffold statistics

Bemis-Murcko scaffolds (`includeChirality=False`) computed from `std_smiles`.

- distinct scaffolds: 3,092
- largest scaffold group: 172 compounds (2.0% of set)
- singleton scaffolds (a scaffold owned by exactly one compound): 1,951 (22.3% of compounds)

**`scaffold_fold` (0–4), important caveat:** `curate.py` computes one fixed 5-fold
scaffold-grouped assignment (greedy group-to-smallest-fold, `seed=0`) and stores it as the
`scaffold_fold` column, so external users can reproduce a canonical split without rerunning
scaffold clustering themselves. **This benchmark's own reported results do not read this
column.** `src/bench.py`'s scaffold split (`--split scaffold`) recomputes scaffold groups at
run time and does a seeded 70/10/20 group-shuffle train/val/test split independently for
each of 5 seeds, specifically to measure how much scaffold-split variance affects the
result — a fixed fold assignment would defeat that purpose. Use `scaffold_fold` when you
want one fixed, citable split to compare against; use `bench.py`'s on-the-fly splitting if
you are trying to reproduce this repo's cross-seed variance numbers.

## Censored records: what was kept and why

Source: `src/curate.py`, "usable relation" step. ChEMBL activities carry a
`standard_relation` (`=`, `>`, `>=`, `<`, `<=`). A censored record (relation ≠ `=`) is kept
only when the censoring direction is informative enough to place the compound unambiguously
on the correct side of a class threshold; otherwise it is dropped:

- kept if `standard_relation == '='` (exact value), **or**
- kept if `standard_relation in ('>', '>=')` **and** `standard_value(nM) >= 10^(9 - inactive_cut)` (10,000 nM) — i.e. "IC50 is at least this weak" and that floor is already at or past the inactive cut, so the compound is inactive regardless of exactly how weak, **or**
- kept if `standard_relation in ('<', '<=')` **and** `standard_value(nM) <= 10^(9 - active_cut)` (1,000 nM) — i.e. "IC50 is at least this strong" and that ceiling is already at or past the active cut, so the compound is active regardless of exactly how strong.

All other censored records (e.g. `>100 nM`, which does not by itself imply inactivity) are
dropped as uninformative. This step removed 73 of 13,614 records and explicitly kept 630
censored ones under this rule (`n_censored` per compound in `curated.csv` counts how many of
its surviving replicate measurements were censored; 569 compounds have `n_censored > 0`).
This rule is stated directly in `curate.py`'s inline comment and is not re-derived here from
guesswork.

## Replicate-disagreement flag

Verified against the actual data (not assumed): `replicate_disagreement` is `True` iff
`spread > 1.0`, where `spread` is `max(pIC50) − min(pIC50)` across all replicate
measurements collapsed into that compound's InChIKey (so it is defined only where
`n_meas >= 2`; every flagged compound in the release has `n_meas >= 2`, min 2, up to 28).
633 of 8,739 compounds (7.2%) are flagged.

This is a **flag, not a filter** — flagged compounds are already folded into `curated.csv`
using their median pIC50 and are not excluded anywhere in this release. It exists so
downstream users can run a sensitivity check (e.g. drop or down-weight high-disagreement
compounds) without having to recompute replicate spread from raw ChEMBL data themselves.

## Files in this release

| file | contents |
|---|---|
| `data/curated.csv` | one row per compound (8,739 rows): `inchikey`, `pIC50`, `n_meas`, `n_censored`, `spread`, `std_smiles`, `molecule_chembl_id`, `class`, `replicate_disagreement`, `scaffold_fold` |
| `data/folds.csv` | `molecule_chembl_id`, `inchikey`, `fold` — a lighter-weight id→fold lookup. Verified identical to the `scaffold_fold` column in `curated.csv` (full outer merge on `molecule_chembl_id` + `inchikey`, all 8,739 rows matched, zero value mismatches). Provided only for users who want the fold assignment without the rest of the columns; it carries no additional information. |
| `data/provenance.json` | machine-readable version of the provenance table and curation log above, plus the raw ChEMBL `/status` response at retrieval time |
| `data/dataset_stats.md` | machine-generated summary (class balance, scaffold stats) emitted by `curate.py` in the same run that produced `curated.csv` |
| `data/bace1_bioactivity_data_curated.csv` | the legacy, thesis-era curated set (7,459 compounds) referenced above for comparison; not part of this release's provenance chain |

## Loader snippet

Reproduces the canonical fixed scaffold split from `scaffold_fold` (0–4). Tested against
the actual `curated.csv` shipped in this release.

```python
import pandas as pd

df = pd.read_csv("data/curated.csv")           # 8,739 rows, one per compound
LABEL_COL, FOLD_COL = "class", "scaffold_fold"  # folds are 0..4, scaffold-grouped

def get_fold(df, fold, n_folds=5):
    """Held-out test = `fold`; the next fold (mod n_folds) is validation; rest is train."""
    val_fold = (fold + 1) % n_folds
    test  = df[df[FOLD_COL] == fold]
    val   = df[df[FOLD_COL] == val_fold]
    train = df[~df[FOLD_COL].isin([fold, val_fold])]
    return train, val, test

train, val, test = get_fold(df, fold=0)
# drop_intermediate scheme used by this benchmark's headline numbers:
train = train[train[LABEL_COL] != "intermediate"]
val   = val[val[LABEL_COL] != "intermediate"]
test  = test[test[LABEL_COL] != "intermediate"]
print(len(train), len(val), len(test))
```

## License

Data: CC BY-SA 4.0 (derived from ChEMBL, CC BY-SA 3.0; attribute ChEMBL). Code: MIT. See `LICENSE.md`.
