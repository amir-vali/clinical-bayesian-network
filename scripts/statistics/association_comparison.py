# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Compare pairwise associations with the actual automatically consolidated graph.

The graph is read from the DOT file produced by scripts/consolidate_network.py,
ensuring that comparison tables reflect the cleaned, automatically pruned network.

Run from the project root after pairwise_associations.py and
consolidate_network.py have generated their source files.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "results"
INPUT_COLUMNS = pd.read_csv(ROOT / "data/processed/analysis_input.csv", nrows=0).columns.tolist()
REPORT_NAMES = {
    "Graft_Type": "GType", "SupEmer": "SEm", "Time_to_Death": "TTD",
    "MV_Duration": "MVD", "SMWD": "6MWD", "RV_TLC": "RV/TLC",
}
REPORT_ORDER = [
    "Age", "Sex", "Height", "BMI", "CMV_rs", "FEV1", "FVC", "TLC",
    "RV/TLC", "6MWD", "NIV", "SEm", "WLD", "max_CIT", "GType",
    "early_uROR", "ECLS", "MVD", "ACR", "AMR", "BP_1y", "MP_1y",
    "VP_1y", "CLAD", "TTD",
]
DOT_ARC = re.compile(r'^\s*n(\d+)\s*->\s*n(\d+)\s*\[(.*)\];\s*$')


def read_graph_links(dot_path: Path) -> tuple[set[tuple[str, str]], set[frozenset[str]]]:
    """Read directed and undirected links from the generated DOT graph."""
    arcs: set[tuple[str, str]] = set()
    edges: set[frozenset[str]] = set()
    for line in dot_path.read_text(encoding="utf-8").splitlines():
        match = DOT_ARC.match(line)
        if not match:
            continue
        u, v, attributes = match.groups()
        a = REPORT_NAMES.get(INPUT_COLUMNS[int(u)], INPUT_COLUMNS[int(u)])
        b = REPORT_NAMES.get(INPUT_COLUMNS[int(v)], INPUT_COLUMNS[int(v)])
        if "dir=none" in attributes:
            edges.add(frozenset((a, b)))
        else:
            arcs.add((a, b))
    return arcs, edges


def make_comparison() -> pd.DataFrame:
    """Write the link-vs-correlation table using computed graph directions."""
    arcs, edges = read_graph_links(OUTPUTS / "final_graph.dot")
    correlations = pd.read_csv(OUTPUTS / "correlation_matrix_raw.csv", index_col=0)
    pvalues = pd.read_csv(OUTPUTS / "correlation_matrix_pvalues.csv", index_col=0)
    confidences = pd.read_csv(OUTPUTS / "complete_table.csv", index_col=0)
    for name, frame in (("Correlation", correlations), ("P-value", pvalues),
                        ("Confidence", confidences)):
        missing = set(REPORT_ORDER) - set(frame.columns) | (set(REPORT_ORDER) - set(frame.index))
        if missing:
            raise ValueError(f"{name} table is missing variable labels: {sorted(missing)}")

    records = []
    for i, first in enumerate(REPORT_ORDER):
        for second in REPORT_ORDER[i + 1:]:
            link = frozenset((first, second))
            records.append({
                "Pairwise combination": f"{first} - {second}",
                "Correl Coef": correlations.at[first, second],
                "Adj-p-values": pvalues.at[first, second],
                "Directed Arc (yes/no)": "Yes" if (
                    (first, second) in arcs or (second, first) in arcs
                ) else "No",
                "Undirected Arc (yes/no)": "Yes" if link in edges else "No",
                "Level confidence (link)": confidences.at[first, second],
            })
    table = pd.DataFrame.from_records(records)
    table["_absolute"] = table["Correl Coef"].abs()
    table = table.sort_values(["_absolute", "Adj-p-values"], ascending=[False, True])
    table = table.drop(columns="_absolute")
    OUTPUTS.mkdir(exist_ok=True)
    table.to_csv(OUTPUTS / "sorted_correlations.csv", index=False)
    return table


def main() -> None:
    comparison = make_comparison()
    fig, ax = plt.subplots(figsize=(7, 4))
    comparison["Correl Coef"].hist(bins=20, ax=ax)
    ax.set(xlabel="Correlation coefficient", ylabel="Count")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "correlation_coefficient_histogram.pdf")
    plt.close(fig)
    print(f"Wrote comparison table and histogram to {OUTPUTS}")


if __name__ == "__main__":
    main()
