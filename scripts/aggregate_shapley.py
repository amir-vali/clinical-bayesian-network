# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Aggregate per-bootstrap Shapley instance scores for downstream graph weighting.

The format is line-based, as emitted by the supplied shapley.exe.
Each score is averaged across the corresponding 1,000 bootstrap
files and rounded to three decimals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_manifest(manifest: Path) -> list[str]:
    """Read the ordered bootstrap DAG filenames (one filename per replicate)."""
    names = [line.strip() for line in manifest.read_text().splitlines()]
    if not names or any(not name or name == "None" for name in names):
        raise ValueError(f"Missing or empty DAG filename in {manifest}")
    return names


def aggregate_scores(paths: list[Path], output_file: Path) -> None:
    """Average the numeric score in corresponding instance-file lines.

    Headers and parent-set metadata are preserved. This implementation
    verifies that the metadata agree across replicates, preventing
    accidental averaging of unrelated score entries.
    """
    if not paths:
        raise ValueError("No Shapley score files were supplied")
    if missing := [p for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"Missing {len(missing)} score files; first: {missing[0]}")

    reference_metadata = None
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        metadata: list[tuple[str, str]] = []
        for index, line in enumerate(lines):
            fields = line.strip().split()
            if not fields:
                metadata.append(("blank", line))
            elif index == 0 or (
                len(fields) == 2 and all(f.isdigit() for f in fields)
                and fields != ["0", "0"]
            ):
                metadata.append(("header", line))
            else:
                metadata.append(("score", " ".join(fields[1:])))
                sums[index] = sums.get(index, 0.0) + float(fields[0])
                counts[index] = counts.get(index, 0) + 1
        if reference_metadata is None:
            reference_metadata = metadata
        elif metadata != reference_metadata:
            raise ValueError(f"Shapley instance structure differs in {path}; do not average by line index")

    assert reference_metadata is not None
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as dest:
        for index, (kind, suffix) in enumerate(reference_metadata):
            if kind == "score":
                dest.write(f"{round(sums[index] / counts[index], 3)} {suffix}\n")
            else:
                dest.write(suffix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT_ROOT / "learned_structures_cpt_dag_aic.csv")
    parser.add_argument("--score-root", type=Path,
                        default=PROJECT_ROOT / "CPBayes_shapley_singles")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "results/averaged_cpt_aic.txt")
    args = parser.parse_args()

    names = read_manifest(args.manifest)
    paths = [args.score_root / f"DAG_AIC_boot_{i}" / f"{Path(name).stem}.txt"
             for i, name in enumerate(names, 1)]
    aggregate_scores(paths, args.output)
    print(f"Aggregated {len(paths)} Shapley score files into {args.output}")


if __name__ == "__main__":
    main()
