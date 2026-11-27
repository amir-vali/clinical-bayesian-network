# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Run the historical AIC / DAG structural-EM bootstrap experiment.

The final configuration used 1,000 bootstrap samples with replacement. Each
sample is the same size as the input dataset, and invokes run_em.py twice (first
without TLC, then with TLC).

This script only runs when invoked explicitly; it is never run by importing it.
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/processed/analysis_input.csv"
SAMPLE_ROOT = ROOT / "samples"
DAG_ROOT = ROOT / "CPBayes_DAG"
EM_SCRIPT = ROOT / "scripts/run_em.py"


def latest_dag(folder: Path, prefix: str, excluded: tuple[str, ...] = ()) -> str:
    """Identify the latest .dag file for a single EM run by modification time."""
    matches = [path for path in folder.glob(f"{prefix}*.dag")
               if not any(fnmatch.fnmatch(path.name, pattern) for pattern in excluded)]
    if not matches:
        raise FileNotFoundError(f"No learned DAG beginning with {prefix!r} in {folder}")
    return max(matches, key=lambda path: path.stat().st_mtime).name


def run_bootstrap(input_csv: Path, replicates: int, seed: int | None = None) -> None:
    """Sample with replacement, perform EM, then write ordered DAG manifests."""
    original = pd.read_csv(input_csv)
    score, graph = "AIC", "DAG"  # Historical final configuration
    experiment = f"{graph}_{score}"
    sample_dir = SAMPLE_ROOT / experiment
    sample_dir.mkdir(parents=True, exist_ok=True)
    learned, learned_with_tlc = [], []

    # The optional seed is useful for a newly run analysis but
    # does not reproduce undocumented old samples.
    for index in range(1, replicates + 1):
        sample = original.sample(len(original), replace=True,
                                 random_state=None if seed is None else seed + index)
        sample_path = sample_dir / f"bootstrap_sample_{index}.csv"
        sample.reset_index(drop=True).to_csv(sample_path, index=False)
        run_suffix = f"_boot_{index}"
        subprocess.run([
            sys.executable, str(EM_SCRIPT), str(sample_path.relative_to(ROOT)),
            run_suffix, score, graph,
        ], check=True, cwd=ROOT)

        learned_dir = DAG_ROOT / f"{experiment}{run_suffix}"
        learned.append(latest_dag(
            learned_dir, "updated_df_with_prob_",
            ("updated_df_with_prob_cpt_*", "updated_df_with_prob_format_*"),
        ))
        learned_with_tlc.append(latest_dag(learned_dir, "updated_df_with_prob_cpt_"))

    for filename, values in (
        ("learned_structures_dag_aic.csv", learned),
        ("learned_structures_cpt_dag_aic.csv", learned_with_tlc),
    ):
        (ROOT / filename).write_text("\n".join(values) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    run_bootstrap(args.input, args.replicates, seed=args.seed)


if __name__ == "__main__":
    main()
