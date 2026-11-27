# Data Sources, Column Mapping and Reconstruction

## Private historical sources (not distributed)

- `data/raw/cohort_primary_deidentified.csv`: historical local primary file, 311 rows, derived from `BDD1.csv` with the `ID` and unnamed index fields removed. **Not included in the public repository.**
- `data/raw/cohort_supplementary_deidentified.csv`: historical local supplementary file, 311 rows, derived from the extended clinical workbook with the two ID fields and unnamed index field removed. **Not included.**
- `data/reference/stage3_reference.csv`: historical categorized reference (version 3), 311 rows by 20 columns, used as the reference for the supplementary-variable merge. **Not included.**
- `data/processed/analysis_input.csv`: historical final categorized analysis input (version 5), 311 rows by 25 columns; preserved without changing a data value or column order in the original private handoff. **Not included.**

Removing direct identifiers from these files did **not** establish that their
patient-level clinical records were anonymous or approved for redistribution.
The paths document where authorized users should place local files; these
inputs and their contents are intentionally excluded from the public archive.

## Versions history

| Source stage | Transformation observed | Result |
| --- | --- | --- |
| Primary `BDD1.csv` | Data preparation bins continuous measurements, encodes binary variables, drops non-model fields | Version 2 (20 columns) |
| Version 2 to Version 3 | `FVI1` corrected to `FEV1`; graft categories `0: left`, `1: right`, `2: bilateral` recoded to `0: single`, `1: bilateral` | Version 3 (20 columns) |
| Version 3 plus supplementary workbook | Add CMV serostatus, six-minute walk distance, RV/TLC, max cold ischemic time, early unplanned reoperation and acute cellular rejection; rename listing duration to WLD | Version 4 (26 columns) |
| Version 4 to Version 5 | Remove `O2` column without other changes | **Final Version 5 (25 columns)** |


## Main analysis column names

The private final input order must not change for the historical pipeline; CPBayes outputs use position-based variable identifiers. The following is documentation only and **not** a released dataset.

```text
0 Age              1 Sex               2 Height            3 BMI
4 FEV1             5 FVC               6 TLC               7 Graft_Type
8 WLD              9 SupEmer           10 NIV              11 Time_to_Death
12 MV_Duration     13 ECLS             14 AMR              15 CLAD
16 BP_1y          17 MP_1y            18 VP_1y            19 CMV_rs
20 SMWD           21 RV_TLC           22 max_CIT          23 early_uROR
24 ACR
```

Figure labels reorder these IDs for clinical presentation and use several shortened names: `Graft_Type` -> `GType`, `SupEmer` -> `SEm`, `SMWD` -> `6MWD`, `RV_TLC` -> `RV/TLC`, `MV_Duration` -> `MVD`, and `Time_to_Death` -> `TTD`. The graph builder changes only display labels, **not** internal node IDs.

## Discretization (decisions are made through a discussion with the medical experts and with their confirmation)

The primary table uses fixed boundaries: Age (60), Height (174), BMI (18.5/25), FEV1 (50/70), FVC (50/80), TLC (50/70), waiting-list duration (90/600), mechanical-ventilation duration (7/21), and time-to-death (182/365). Missing `Time_DC` was historically assigned category 2 (>12 months). Supplementary `6MWD`, `RV/TLC`, and `max_CIT` are split at their nonmissing medians; zeros in RV/TLC are treated as missing, and missing ACR is encoded as `Non` before binary mapping. Variable-specific details are documented in `scripts/prepare_data.py`.

**Important limitation:** the original supplementary merge was positional. This code archive does not validate row-level patient matching. Accordingly, authorized users should use the exact original, privately held final input for the main experiments rather than treating reconstruction as a verified substitute. The original input is not included in this repository.
