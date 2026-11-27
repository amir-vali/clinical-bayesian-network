# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Shared file-oriented wrappers around the CPBayes executables.

Each executable is preserved under bin/. Temporal tiers and options
are carried as proposed by medical experts.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TIERS_WITH_TLC = (
    "0 1 2 19 | 3 | 4 5 6 20 21 | 10 | 8 9 | 7 22 23 | "
    "12 13 | 14 24 16 17 18 | 15 | 11"
)
TIERS_NO_TLC = (
    "0 1 2 18 | 3 | 4 5 19 20 | 9 | 7 8 | 6 21 22 | "
    "11 12 | 13 23 15 16 17 | 14 | 10"
)


def build_instances(experiment_dir: str, *, with_tlc: bool, score: str = "aic") -> None:
    """Convert every CSV file in an experiment folder into an instance file."""
    executable = ROOT / "bin" / f"csv2cpbayes_{score.lower()}.exe"
    temporal_tiers = TIERS_WITH_TLC if with_tlc else TIERS_NO_TLC
    input_dir = ROOT / "data" / experiment_dir
    output_dir = ROOT / "CPBayes_instances" / experiment_dir
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for csv_file in sorted(input_dir.glob("*.csv")):
        instance_file = output_dir / (csv_file.stem + ".txt")
        if not instance_file.exists():
            subprocess.run([
                str(executable), str(csv_file), str(instance_file),
                "4", temporal_tiers, "1",
            ], cwd=ROOT, check=True)


def solve_instances(experiment_dir: str) -> None:
    """Invoke the provided exact score-based DAG solver for available instances."""
    executable = ROOT / "bin/cpbayes"
    input_dir = ROOT / "CPBayes_instances" / experiment_dir
    output_dir = ROOT / "CPBayes_DAG" / experiment_dir
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for instance_file in sorted(input_dir.glob("*.txt")):
        dag_file = output_dir / (instance_file.stem + ".dag")
        if not dag_file.exists():
            subprocess.run([str(executable), str(instance_file), str(dag_file)],
                           cwd=ROOT, check=True)
