# Technical Pipeline and Manuscript Mapping

## A. Bayesian-network learning

`run_bootstrap.py` creates one 311-row sample with replacement per replicate. Each sample is passed to `run_em.py`, which performs structural EM in two stages: an initial pass without TLC and a subsequent CPT/TLC-including pass. Each iteration writes weighted completed observations with a `sample_probability` column. Locally installed external tools (`csv2cpbayes_*.exe` and the separately obtained CPBayes solver `cpbayes`) prepare scores and infer DAGs; the locally compiled parameter-estimation tool (`learnParams_*.exe`) creates BIF files, and pyAgrum LazyPropagation supplies joint posteriors over missing fields. The executables are not committed to Git. A zero-indexed convergence cutoff of 10 or DAG equality is used in the supplied script (there can be 11 passes, numbered 0–10).

The output subdirectories under `CPBayes_DAG/` and `data/` may be created during execution. The required input locations `data/raw/`, `data/reference/` and `data/processed/` and their private contents are **not** generated or provided by the public repository; authorized users must supply the necessary inputs locally. For the main 1,000 AIC replicates, `run_bootstrap.py` writes:

- `learned_structures_dag_aic.csv`: ordered first-pass DAG filenames.
- `learned_structures_cpt_dag_aic.csv`: ordered final-stage DAG filenames; consumed by the reporting and Shapley aggregation scripts.

`run_em.py` can also be invoked once on the unbootstrapped input. The final `.dag` from that run is the baseline network needed by `consolidate_network.py`, corresponding to the article's initial CPDAG (Figure 2).

## B. Shapley scoring

`run_shapley.py` invokes a **locally compiled** `bin/shapley.exe` against the final weighted CSV in each bootstrap experiment folder, creating files under `CPBayes_shapley_singles/`. `aggregate_shapley.py` reads the filenames in the ordered manifest, locates their corresponding score files, and averages the score entries by matching parent-set metadata. The output is `results/averaged_cpt_aic.txt`.

The optional weight calculation in `consolidate_network.py` computes parent contributions from these score tables and normalizes widths separately for each child. Missing score entries cause an explicit error rather than silently inventing values.

## C. Confidence, pruning and orientation

`consolidate_network.py`:

1. Converts each final DAG to a CPDAG and applies Meek's rules.
2. Counts each unordered pair at most once per bootstrap replicate, regardless of its edge orientation.
3. Retains pairs with frequency strictly above 60% across **1,000** replicates.
4. Gets the skeleton and original unshielded colliders from the independently learned baseline network.
5. Prunes pairs below threshold; reintroduces only baseline v-structures whose two links remain; applies Meek's rules.
6. Exports confidence tables (`link_confidence.csv`, `confidence_table.csv`, `complete_table.csv`), baseline DOT (`initial_graph.dot`) and pruned DOT (`final_graph.dot`). Shapley weights are included if the aggregate scores were supplied.

## D. Relation to manuscript outputs

| Manuscript output | Related code/source |
| --- | --- |
| Table 1 — population characteristics | `scripts/statistics/population_statistics.py`, raw de-identified source |
| Table 2 — survival-group comparisons | `scripts/statistics/population_statistics.py` |
| Table 3 — learned link confidence | `scripts/consolidate_network.py` confidence CSVs |
| Table 4 — correlation vs directed arcs | `scripts/statistics/association_comparison.py` (reads generated final DOT) |
| Figure 1 — hybrid correlation matrix | `scripts/statistics/pairwise_associations.py` |
| Figure 2 — primary/unbootstrapped CPDAG | `run_em.py` and `consolidate_network.py` initial DOT |
| Figure 3 — stable pruned and oriented network | `consolidate_network.py` final DOT and optional Shapley score weighting |

The source manuscript draft distinguishes 25 selected variables, 311 subjects, and 1,000 bootstrap replicates, consistent with the **private** historical `analysis_input.csv` (not redistributed).

## E. Optional descriptive statistics

The three scripts under `scripts/statistics/` read the **private, excluded** `data/raw/cohort_supplementary_deidentified.csv` and/or generated confidence/correlation CSVs. These reports cannot be regenerated from a fresh public clone alone. The correlation and population-statistics scripts preserve historical statistical decisions.
