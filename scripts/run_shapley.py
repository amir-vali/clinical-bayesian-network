# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Build one Shapley-score file per final structural-EM bootstrap replicate.

This implementation selects the most recently modified CSV in each
experiment directory. It retains the exact command arguments for the
supplied shapley.exe (4, AIC, 1).
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_index(folder: Path) -> int | None:
    """Read trailing _boot_N from a folder, or return None."""
    match = re.search(r"_boot_(\d+)$", folder.name)
    return int(match.group(1)) if match else None


def run_shapley(experiment: str = "DAG_AIC", score_type: str = "AIC") -> None:
    """Process the bootstrap directories in ascending replicate order."""
    data_root = ROOT / "data"
    out_root = ROOT / "CPBayes_shapley_singles"
    executable = ROOT / "bin/shapley.exe"
    folders = sorted(
        (p for p in data_root.glob(f"{experiment}_boot_*")
         if p.is_dir() and bootstrap_index(p) is not None),
        key=lambda path: bootstrap_index(path) or 0,
    )
    if not folders:
        raise FileNotFoundError(f"No bootstrap data folders found for {experiment}")
    for folder in folders:
        files = list(folder.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No EM-weighted CSV file found in {folder}")
        latest = max(files, key=lambda path: path.stat().st_mtime)
        dest = out_root / folder.name / f"{latest.stem}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            subprocess.run([
                str(executable), str(latest), str(dest), "4", score_type, "1",
            ], check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe_dir", default="DAG_AIC")
    parser.add_argument("--score_type", choices=("AIC", "BIC", "Log2Likelihood"),
                        default="AIC")
    args = parser.parse_args()
    run_shapley(args.exe_dir, args.score_type)


if __name__ == "__main__":
    main()
