# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Summarize bootstrap link stability and construct an automatically pruned CPDAG.

Steps: read baseline AIC DAG, count unoriented skeleton links in 1,000 bootstrap
CPDAGs, keep only links with stability > 60%, reinsert supported baseline
v-structures, and propagate Meek's orientation rules. Optionally use the
averaged Shapley instance scores to weight arcs in a DOT graph.

"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyAgrum as gum

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src/engine"))
import mixed  # noqa: E402 - local legacy helper must be importable by its original name

THRESHOLD = 60.0
EXPECTED_BOOTSTRAPS = 1000
ANALYSIS_INPUT = PROJECT_ROOT / "data/processed/analysis_input.csv"
MANIFEST = PROJECT_ROOT / "learned_structures_cpt_dag_aic.csv"
DAG_ROOT = PROJECT_ROOT / "CPBayes_DAG"

# Display labels reflect the manuscript; analysis columns retain their original
# order so CPBayes node IDs and temporal constraints do not silently change.
DISPLAY_NAMES = {
    "Graft_Type": "GType", "SupEmer": "SEm", "Time_to_Death": "TTD",
    "MV_Duration": "MVD", "SMWD": "6MWD", "RV_TLC": "RV/TLC",
}
MANUSCRIPT_ORDER = [
    "Age", "Sex", "Height", "CMV_rs", "BMI", "FEV1", "FVC", "TLC",
    "SMWD", "RV_TLC", "NIV", "WLD", "SupEmer", "Graft_Type",
    "max_CIT", "early_uROR", "MV_Duration", "ECLS", "AMR", "ACR",
    "BP_1y", "MP_1y", "VP_1y", "CLAD", "Time_to_Death",
]
TEMPORAL_GROUPS = {
    "Pre-operative": [
        "Age", "Sex", "Height", "CMV_rs", "BMI", "FEV1", "FVC",
        "TLC", "SMWD", "RV_TLC", "NIV", "WLD", "SupEmer",
    ],
    "Peri-operative": ["Graft_Type", "max_CIT", "early_uROR"],
    "Post-operative": [
        "MV_Duration", "ECLS", "AMR", "ACR", "BP_1y", "MP_1y",
        "VP_1y", "CLAD", "Time_to_Death",
    ],
}


def read_dag(path: Path, column_names: list[str]):
    """Parse X0, X1, ... identifiers without changing column order."""
    if not path.is_file():
        raise FileNotFoundError(path)
    source = path.read_text(encoding="utf-8").strip()

    def node_name(match: re.Match) -> str:
        index = int(match.group(1))
        if index >= len(column_names):
            raise ValueError(f"DAG node X{index} is outside the dataset schema")
        return column_names[index]

    return gum.fastBN(re.sub(r"\bX(\d+)\b", node_name, source))


def to_cpdag(bn):
    """Apply the original mixed.create_cpdag and Meek rules."""
    graph = mixed.create_cpdag(bn, [], max(bn.nodes()))
    return gum.MeekRules().propagateToCPDAG(graph)


def pair(u: int, v: int) -> tuple[int, int]:
    return (min(int(u), int(v)), max(int(u), int(v)))


def links_in_graph(graph) -> set[tuple[int, int]]:
    """Count each pair once regardless of whether it is an arc or an edge."""
    return {pair(*edge) for edge in graph.edges()} | {pair(*arc) for arc in graph.arcs()}


def count_links(dag_paths: list[Path], names: list[str]) -> Counter:
    """Count the number of bootstrap CPDAG skeletons containing each link."""
    counts: Counter = Counter()
    for dag_path in dag_paths:
        counts.update(links_in_graph(to_cpdag(read_dag(dag_path, names))))
    return counts


def v_structures(graph) -> set[tuple[int, int, int]]:
    """Extract unshielded colliders parent -> child <- parent."""
    structures: set[tuple[int, int, int]] = set()
    for child in graph.nodes():
        for left, right in itertools.combinations(sorted(graph.parents(child)), 2):
            if pair(left, right) not in links_in_graph(graph):
                structures.add((left, child, right))
    return structures


def consolidate(baseline, confident_links: set[tuple[int, int]]):
    """Prune baseline skeleton, preserve supported colliders, orient by Meek."""
    skeleton = gum.MixedGraph(baseline)
    for parent, child in list(skeleton.arcs()):
        skeleton.eraseArc(parent, child)
        skeleton.addEdge(parent, child)
    for u, v in list(skeleton.edges()):
        if pair(u, v) not in confident_links:
            skeleton.eraseEdge(u, v)

    for left, child, right in v_structures(baseline):
        if pair(left, child) in confident_links and pair(right, child) in confident_links:
            skeleton.eraseEdge(left, child)
            skeleton.eraseEdge(right, child)
            skeleton.addArc(left, child)
            skeleton.addArc(right, child)
    return gum.MeekRules().propagateToCPDAG(skeleton)


def read_scores(path: Path) -> dict[int, dict[tuple[int, ...], float]]:
    """Read the node/parent-set scores used in the Shapley script."""
    result: dict[int, dict[tuple[int, ...], float]] = {}
    child = None
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        parts = line.split()
        if not parts or index == 0:
            continue
        if len(parts) == 2 and parts[0].isdigit() and parts != ["0", "0"]:
            child = int(parts[0])
            result[child] = {}
            continue
        if child is not None:
            score, parent_count, *parents = parts
            parent_ids = tuple(sorted(map(int, parents)))
            if len(parent_ids) != int(parent_count):
                raise ValueError(f"Unexpected parent count in {path}: {line}")
            result[child][parent_ids] = float(score)
    return result


def shapley_widths(graph, scores: dict) -> dict[tuple[int, int], float]:
    """Original factorial Shapley weighting, then per-child width normalization."""
    widths = {}
    for child in graph.nodes():
        parents = sorted(int(p) for p in graph.parents(child))
        if not parents:
            continue
        scores_for_child = scores.get(child, {})
        contributions = {}
        for parent in parents:
            other = [p for p in parents if p != parent]
            value = 0.0
            for subset_size in range(len(other) + 1):
                for subset in itertools.combinations(other, subset_size):
                    with_parent = tuple(sorted((*subset, parent)))
                    coeff = (math.factorial(subset_size) * math.factorial(
                        len(parents) - subset_size - 1
                    ) / math.factorial(len(parents)))
                    if subset not in scores_for_child or with_parent not in scores_for_child:
                        raise ValueError(f"Missing Shapley score for child {child}, parents {with_parent}")
                    value += coeff * (scores_for_child[with_parent] - scores_for_child[subset])
            contributions[parent] = abs(round(value, 2))

        if len(contributions) == 1:
            widths[(parents[0], child)] = 1.0
        else:
            minimum, maximum = min(contributions.values()), max(contributions.values())
            ratio = maximum / minimum if minimum else math.inf
            scale = (1 / minimum) if ratio <= 7 and minimum else (7 / maximum if maximum else 1)
            widths.update({(parent, child): value * scale for parent, value in contributions.items()})
    return widths


def dot_graph(graph, names: list[str], widths: dict[tuple[int, int], float]) -> str:
    """Create an inspectable Graphviz DOT graph with temporal groups and arc widths."""
    index = {name: i for i, name in enumerate(names)}
    display_index = {name: i for i, name in enumerate(MANUSCRIPT_ORDER)}
    lines = ['digraph BayesianNetwork {', '  rankdir=TB;', '  graph [fontname="Helvetica"];',
             '  node [shape=ellipse, fontname="Helvetica"];']
    for group_id, (group_name, members) in enumerate(TEMPORAL_GROUPS.items()):
        lines.append(f'  subgraph cluster_{group_id} {{')
        lines.append(f'    label="{group_name}"; color="gray75";')
        for name in members:
            if name in index:
                lines.append(f'    n{index[name]} [label="{DISPLAY_NAMES.get(name, name)} ({display_index[name]})"];')
        lines.append('  }')
    for parent, child in sorted(graph.arcs()):
        weight = widths.get((parent, child), 1.0)
        # Fixed palette for deterministic plotting; arrows with the same child share a color.
        color = ["#365f89", "#237b72", "#98522c", "#6b5ca5"][child % 4]
        lines.append(f'  n{parent} -> n{child} [penwidth={weight:.3f}, color="{color}"];')
    for left, right in sorted(graph.edges()):
        lines.append(f'  n{left} -> n{right} [dir=none, color="gray50"];')
    lines.append('}')
    return "\n".join(lines) + "\n"


def save_confidence_tables(counts: Counter, names: list[str], n_bootstrap: int, out: Path) -> None:
    """Write pairwise frequencies in flat and manuscript-compatible matrix form."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "link_confidence.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "target", "stability_percent", "retained_gt_60_percent"])
        for (u, v), count in sorted(counts.items()):
            percent = round(100 * count / n_bootstrap, 1)
            writer.writerow([names[u], names[v], percent, percent > THRESHOLD])

    stable = {pair_: round(100 * count / n_bootstrap, 1) for pair_, count in counts.items()}
    index = [name for name in MANUSCRIPT_ORDER if name in names]
    matrix = pd.DataFrame(0.0, index=index, columns=index)
    for (u, v), value in stable.items():
        row, col = names[u], names[v]
        matrix.loc[row, col] = matrix.loc[col, row] = value
    matrix.rename(index=DISPLAY_NAMES, columns=DISPLAY_NAMES).to_csv(out / "complete_table.csv")
    matrix.where(matrix > THRESHOLD).rename(index=DISPLAY_NAMES, columns=DISPLAY_NAMES).to_csv(
        out / "confidence_table.csv"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dag", type=Path, required=True,
                        help="The unbootstrapped final CPT DAG produced by a separate structural-EM run")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--dag-root", type=Path, default=DAG_ROOT)
    parser.add_argument("--analysis-input", type=Path, default=ANALYSIS_INPUT)
    parser.add_argument("--shapley-scores", type=Path, default=None,
                        help="Optional output of scripts/aggregate_shapley.py")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()

    names = pd.read_csv(args.analysis_input, nrows=0).columns.tolist()
    if names != pd.read_csv(ANALYSIS_INPUT, nrows=0).columns.tolist():
        raise ValueError("Unexpected analysis column order; original DAG IDs must not be remapped")
    bootstrap_files = [line.strip() for line in args.manifest.read_text().splitlines()]
    if len(bootstrap_files) != EXPECTED_BOOTSTRAPS or any(not n or n == "None" for n in bootstrap_files):
        raise ValueError("The configured analysis requires 1,000 named bootstrap DAG files")
    paths = [args.dag_root / f"DAG_AIC_boot_{i}" / name
             for i, name in enumerate(bootstrap_files, 1)]
    link_counts = count_links(paths, names)
    confident = {key for key, count in link_counts.items()
                 if round(100 * count / len(paths), 1) > THRESHOLD}

    baseline = to_cpdag(read_dag(args.baseline_dag, names))
    final = consolidate(baseline, confident)
    widths = shapley_widths(final, read_scores(args.shapley_scores)) if args.shapley_scores else {}

    out = args.output_dir
    save_confidence_tables(link_counts, names, len(paths), out)
    (out / "initial_graph.dot").write_text(dot_graph(baseline, names, {}), encoding="utf-8")
    (out / "final_graph.dot").write_text(dot_graph(final, names, widths), encoding="utf-8")
    print(f"Wrote link confidence tables and two DOT graphs to: {out}")
    print(f"Baseline: {len(baseline.arcs())} arcs, {len(baseline.edges())} edges")
    print(f"Automatically pruned: {len(final.arcs())} arcs, {len(final.edges())} edges")


if __name__ == "__main__":
    main()
