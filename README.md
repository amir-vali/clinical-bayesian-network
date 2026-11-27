# Clinical Bayesian Network

This project gathers the analytical workflow for the lung-transplantation Bayesian-network study: preparation of 25 clinical variables, structural expectation–maximization (EM), exact score-based CPBayes learning, bootstrap link stability, Shapley-based arc weights, and graph/report generation.

The key historical parameters are **AIC score**, **DAG convergence**, **1,000 bootstrap replicates**, and a **strictly greater than 60%** link-stability threshold.

## Project layout

The tree below lists **source-controlled** files. The clinical input tables and
locally installed executables are **not distributed**; see the setup instructions
below for the local-only `data/` and `bin/` directories.

```text
clinical_bayesian_network/
├── LICENSE                         MIT license for this project
├── README.md                       Project overview and workflow
├── requirements.txt                Indicative Python dependencies
├── docs/
│   ├── DATA_PROVENANCE.md          Column mappings and private source history
│   └── PIPELINE_DETAILS.md         Dependencies, outputs and paper mapping
├── scripts/
│   ├── prepare_data.py            Data preprocessing (requires private inputs)
│   ├── run_em.py                  Structural EM (initial and CPT/TLC stages)
│   ├── run_bootstrap.py           AIC, 1,000 bootstrap replicates
│   ├── csv2cpbayes*.py            Conversion to CPBayes instances
│   ├── cpbayes.py                 External exact structure solver wrapper
│   ├── _external_tools.py         Subprocess and temporal-tier configuration
│   ├── run_shapley.py             Per-replicate score preparation
│   ├── aggregate_shapley.py       Average bootstrap score files
│   ├── consolidate_network.py     Pruning, orientation, confidence tables and DOT
│   └── statistics/                Optional descriptive/correlation reports
├── src/c++/
│   ├── src/
│   │   ├── parentsFinder.cpp      A class for computing the optimal sets of parents
│   │   ├── parentsFinder.h        of a given node (discards the dominated sets) and
│   │   ├── pathFinder_inl.h       assign them their score (AIC, BIC, etc)
│   │   ├── subsets.cpp            A class for handling efficiently sets of nodes
│   │   ├── subsets.h              (in particular, provides operators to handle
│   │   └── subsets_inl.h          sets)
│   ├── CMakeLists.txt             Configurable aGrUM-based build
│   ├── csv2cpbayes.cpp            Weighted CSV → CPBayes score instances
│   ├── learnParams.cpp            Parameter learning and BIF generation
│   └── shapley.cpp                Parent-child contribution score preparation
├── src/engine/
│   ├── bayesnet.py                Historical Bayesian-network algorithms
│   ├── mixed.py                   CPDAG and partially directed graph utilities
│   └── triangles.py               Triangle/collider utilities
└── results/.gitkeep              Placeholder for ignored generated reports
```

Local-only directories such as `data/raw/`, `data/reference/`,
`data/processed/`, and `bin/` are excluded by `.gitignore` and may be absent
from a fresh Git clone. Create them locally if needed; **never commit patient-level
clinical data, including de-identified records**, without explicit authorization.

## Workflow and relationship between files

```text
private primary cohort ---[historical recoding]---> stage 3 (20 columns)
           |                                                |
           |             private supplement (38 raw cols)   |
           |                               |                |
           +-------------------------------+----------------+
                                                           |
                            scripts/prepare_data.py        |
                                    |                      |
                                    v                      |
                     analysis_input.csv (25 columns) <-----+
                                    |
                  +-----------------+-------------------+
                  |                                     |
           run_em.py (once)                      run_bootstrap.py
                  |                             (1000 x run_em.py)
             baseline DAG                        bootstrap CPT(TLC) DAGs
                  |                                     |
                  |                         run_shapley.py (score files)
                  |                                     |
                  |                         aggregate_shapley.py
                  |                                     |
                  +------------------+------------------+
                                     |
                            consolidate_network.py
                                     |
                      bootstrap confidence tables
                      initial and pruned CPDAG DOT graphs
                      optionally Shapley-weighted arcs
```

`run_em.py` first drops `TLC` to perform the initial EM phase, then restores `TLC` in a second phase with probability-weighted samples. `src/engine` intentionally retains the historical CPDAG algorithms to avoid making unverified scientific changes during clean-up.


## External CPBayes solver and C++ build

This repository **does not redistribute** the external CPBayes executable.
Obtain the exact Bayesian-network structure-learning program by Peter van Beek
and Hella-Franziska Hoffmann from its [original research page](https://cs.uwaterloo.ca/~vanbeek/Research/research_ml.html),
following the upstream documentation and its redistribution terms. This is
**not** the unrelated R package with the same name. For the historical Python
wrappers, place a locally compiled/obtained, executable-compatible solver at
`bin/cpbayes` (on Unix/WSL). The external solver is not covered by this
repository's MIT license.

The other three command-line tools have source code under `src/c++/`. They
require a compatible **C++ aGrUM installation**, a C++20 compiler, and CMake
3.18+. The Python package `pyAgrum` alone does not supply the C++ development
configuration required by `CMakeLists.txt`.

From the project root on Linux/WSL, configure with either the **installation
prefix** or the directory containing `aGrUMConfig.cmake`:

```bash
cmake -S src/c++ -B build/cpp -DCMAKE_PREFIX_PATH=/path/to/agrum-install
# Alternatively: cmake -S src/c++ -B build/cpp -DaGrUM_DIR=/path/to/cmake/aGrUM
cmake --build build/cpp --parallel
```

The historical Python scripts expect these **local** filenames even on Unix:
`bin/csv2cpbayes_aic.exe`, `bin/learnParams_aic.exe`, and `bin/shapley.exe`.
If the tools compile successfully, install/copy them using the following
Linux/WSL example (the build paths may differ with other CMake generators):

```bash
mkdir -p bin
install -m 755 build/cpp/csv2cpbayes bin/csv2cpbayes_aic.exe
install -m 755 build/cpp/learnParams bin/learnParams_aic.exe
install -m 755 build/cpp/shapley bin/shapley.exe
# Separately obtain/build the upstream CPBayes program and put it at bin/cpbayes.
# Ensure bin/cpbayes is executable (chmod +x bin/cpbayes).
```

The provided C++ scoring sources are configured for the historical **AIC**
workflow (not a separately verified BIC build). If the exact aGrUM version or
other dependencies differ, compilation or runtime adaptation may be necessary.
The compilation and end-to-end workflow have **not** been independently
verified with current software versions. Do not add locally compiled binaries
to Git; `bin/` is intentionally ignored.

## How to use the code

Commands are run **from the project root**. The external executables must be obtained or compiled locally under `bin/` as described above. These example commands also require authorized access to the private input datasets; they will not work on a fresh public clone without them. No installation, runtime check, or experiment is implied here.

```bash
# Optional: reconstruct the final input from the historical stage-3 reference
python scripts/prepare_data.py

# Optional: reconstruct stage 3 from the de-identified primary source as well
python scripts/prepare_data.py --rebuild-stage3

# A single unbootstrapped EM run to provide the primary/reference DAG
python scripts/run_em.py data/processed/analysis_input.csv _baseline AIC DAG

# Original study configuration: 1,000 samples, AIC and DAG
python scripts/run_bootstrap.py

# Shapley scores for the final EM instance in each bootstrap run
python scripts/run_shapley.py --exe_dir DAG_AIC --score_type AIC
python scripts/aggregate_shapley.py

# Create automatically pruned graph and confidence tables.
# Replace the DAG filename below with the final baseline CPT DAG selected
# from CPBayes_DAG/DAG_AIC_baseline/ after the single EM run.
python scripts/consolidate_network.py \
  --baseline-dag CPBayes_DAG/DAG_AIC_baseline/updated_df_with_prob_cpt_<iteration>.dag \
  --shapley-scores results/averaged_cpt_aic.txt
```

The `prepare_data.py` script **does not overwrite** `data/processed/analysis_input.csv`; it writes a rebuilt candidate to `results/` for separate comparison. This prevents an unverified reconstruction from silently replacing the dataset actually used in the study. `run_bootstrap.py` does not set a random seed by default, because the historical random seed was not documented.

To visualize a generated DOT file with Graphviz (when installed), a reviewer may use `dot -Tpdf results/final_graph.dot -o results/final_graph.pdf`. The DOT file preserves the original CPBayes column order internally while presenting the manuscript's node indices in labels.

## Confidential data and reproducibility

The study uses patient-level clinical data that are **not included** in this
public-source archive, even when identifiers were removed. No permission to
redistribute those data is implied by the MIT software license. The original
input for the principal analysis was `data/processed/analysis_input.csv` (311
rows and 25 variables), which must be obtained through the study's authorized
data-access process. The optional population and association scripts also
require private raw tables. A fresh clone provides code and documentation,
**not** a runnable copy of the original study or guaranteed numerical
reproduction. Further details are in `docs/DATA_PROVENANCE.md`.

For local work, you may create the ignored data directories with:

```bash
mkdir -p data/raw data/reference data/processed bin
```

Keep all confidential inputs and generated patient-level intermediates out of
Git, including its commit history. Public releases must be reviewed for
secrets, identifiable metadata, and third-party redistribution permissions.

## Historical settings and interpretation

| Setting | Value / behavior |
| --- | --- |
| Cohort and final input | 311 rows, 25 columns; private `data/processed/analysis_input.csv` (not distributed) |
| Bayesian-network score | AIC |
| EM structure-convergence criterion | DAG equality (with limit 10 iterations in the script) |
| EM arrangement | First without TLC, then with TLC |
| Bootstrap samples | 1,000; sampling with replacement, sample size 311 |
| Stable link | Undirected pair present in **more than 60%** of CPDAGs |
| Orientation | Supported v-structures followed by Meek's rules |
| Edge/arc rendering | Shapley weighting if averaged scores are available |

## Scope of the public-source archive

**Included:** Historical CPDAG algorithm modules; data-preparation,
aggregation and reporting scripts; structural-EM implementation; the C++
source for three auxiliary tools; the project's own MIT license; and
technical documentation.

**Excluded:** All raw, reference and processed clinical tables; the third-party
CPBayes executable; all locally compiled executables; and intermediate outputs.
The project license does not override any third-party software licensing or
clinical-data confidentiality requirements.

**Citation:** A formal software citation can be added once the paper's final
bibliographic information and repository release identifier are available.
