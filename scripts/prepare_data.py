# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Prepare the 25-variable analysis dataset from the de-identified source tables.

By default this script starts with the archived stage-3 dataset, because it is
the verified input for the supplementary-variable merge. Pass --rebuild-stage3
to reconstruct the stage-3 data from the primary source, including the historical
graft recoding.

"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SOURCE = PROJECT_ROOT / "data/raw/cohort_primary_deidentified.csv"
SUPPLEMENTARY_SOURCE = PROJECT_ROOT / "data/raw/cohort_supplementary_deidentified.csv"
STAGE3_REFERENCE = PROJECT_ROOT / "data/reference/stage3_reference.csv"
FINAL_REFERENCE = PROJECT_ROOT / "data/processed/analysis_input.csv"

STAGE3_COLUMNS = (
    "Age", "Sex", "Height", "BMI", "FEV1", "FVC", "TLC", "Graft_Type",
    "Graft_Listing_Duration", "SupEmer", "NIV", "O2", "Time_to_Death",
    "MV_Duration", "ECLS", "AMR", "CLAD", "BP_1y", "MP_1y", "VP_1y",
)
FINAL_COLUMNS = (
    "Age", "Sex", "Height", "BMI", "FEV1", "FVC", "TLC", "Graft_Type",
    "WLD", "SupEmer", "NIV", "Time_to_Death", "MV_Duration", "ECLS",
    "AMR", "CLAD", "BP_1y", "MP_1y", "VP_1y", "CMV_rs", "SMWD",
    "RV_TLC", "max_CIT", "early_uROR", "ACR",
)

# These historical boundaries were proposed by medical experts.
DISCRETIZATION_BINS = {
    "Age_R": [0, 60, np.inf],
    "Taille_R": [0, 174, np.inf],
    "bmi": [0, 18.5, 25, np.inf],
    "VEMS": [0, 50, 70, np.inf],
    "CVF": [0, 50, 80, np.inf],
    "CPT": [0, 50, 70, np.inf],
    "Time_Listing_Greffe": [0, 90, 600, np.inf],
    "Time_DC": [0, 182, 365, np.inf],
    "Duree_VM": [0, 7, 21, np.inf],
}

PRIMARY_RENAMES = {
    "Age_R": "Age", "Sexe": "Sex", "Taille_R": "Height", "bmi": "BMI",
    "VEMS": "FEV1", "CVF": "FVC", "CPT": "TLC",
    "Greffe_type": "Graft_Type", "Time_Listing_Greffe": "Graft_Listing_Duration",
    "SU": "SupEmer", "VNI_pre": "NIV", "O2_pre": "O2",
    "Time_DC": "Time_to_Death", "Duree_VM": "MV_Duration",
    "ECLS_post": "ECLS", "AMR_early": "AMR", "Bacterie_1an": "BP_1y",
    "Mycose_1an": "MP_1y", "CMV_1an": "VP_1y",
}


def _normalize(value: object) -> str:
    """Normalize non-missing category labels without translating their meaning."""
    return unicodedata.normalize("NFKD", str(value)).encode(
        "ascii", "ignore"
    ).decode("ascii").strip().lower()


def _map_binary(series: pd.Series) -> pd.Series:
    """Encode the historical French yes/no and positive/negative categories."""
    mapping = {
        "oui": 1, "non": 0, "yes": 1, "no": 0,
        "positive": 1, "negative": 0, "negatif": 0,
        "y": 1, "n": 0, "1": 1, "0": 0,
    }
    return series.map(lambda v: mapping.get(_normalize(v)) if pd.notna(v) else np.nan)


def reconstruct_stage3(primary_source: Path = PRIMARY_SOURCE) -> pd.DataFrame:
    """Apply early discretization and the confirmed v2-to-v3 graft-type recode.

    In the historical v2 dataset, left/right/bilateral grafts were 0/1/2.
    In v3, left and right were combined into category 0 and bilateral into 1.
    The archived v2 and v3 tables differed in 264 Graft_Type entries and in the
    spelling FVI1/FEV1; no other cell-level changes were found in static review.
    """
    df = pd.read_csv(primary_source)
    for name, boundaries in DISCRETIZATION_BINS.items():
        numeric = pd.to_numeric(df[name], errors="coerce")
        df[name] = pd.cut(
            numeric, bins=boundaries, labels=range(len(boundaries) - 1),
            include_lowest=True,
        )

    # Original analysis assigned the 'beyond 12 months' category to missing TTD.
    df["Time_DC"] = df["Time_DC"].astype(float).fillna(2)
    df["Sexe"] = df["Sexe"].map(lambda v: {"feminin": 0, "masculin": 1}.get(_normalize(v)) if pd.notna(v) else np.nan)
    df["Greffe_type"] = df["Greffe_type"].map(
        lambda v: {"gauche": 0, "droite": 0, "bi-pulmonaire": 1}.get(_normalize(v))
        if pd.notna(v) else np.nan
    )
    binary_columns = (
        "SU", "VNI_pre", "O2_pre", "ECLS_post", "AMR_early",
        "CLAD", "Bacterie_1an", "Mycose_1an", "CMV_1an",
    )
    for col in binary_columns:
        df[col] = _map_binary(df[col])
    df = df.rename(columns=PRIMARY_RENAMES)
    return df.loc[:, STAGE3_COLUMNS].copy()


def merge_supplementary(
    stage3: pd.DataFrame,
    supplementary_source: Path = SUPPLEMENTARY_SOURCE,
) -> pd.DataFrame:
    """Append six columns, rename WLD and omit O2.

    The historical merge used positional concatenation without a patient key.
    Since IDs are removed from this private handoff, that matching assumption is
    explicitly retained and must be confirmed against the source cohort.
    """
    supplementary = pd.read_csv(supplementary_source)
    supplementary = supplementary.rename(columns={
        "VR/CPT": "RV/TLC", "CMV_R": "CMV_rs", "TM6": "6MWD",
        "Ischemie_max": "max_CIT", "Reprise_chir": "early_uROR",
    })
    supplementary["ACR"] = supplementary["ACR"].fillna("Non")
    supplementary["RV/TLC"] = pd.to_numeric(supplementary["RV/TLC"], errors="coerce")
    supplementary.loc[supplementary["RV/TLC"].eq(0), "RV/TLC"] = np.nan
    for col in ("ACR", "CMV_rs", "early_uROR"):
        supplementary[col] = _map_binary(supplementary[col])
    for raw, target in (
        ("6MWD", "SMWD"), ("RV/TLC", "RV_TLC"), ("max_CIT", "max_CIT")
    ):
        values = pd.to_numeric(supplementary[raw], errors="coerce")
        median = values.median(skipna=True)
        supplementary[target] = values.map(
            lambda v: 0 if v < median else 1 if pd.notna(v) else np.nan
        )

    if len(stage3) != len(supplementary):
        raise ValueError("The source tables have different row counts; do not merge by position.")
    additional = supplementary[["CMV_rs", "SMWD", "RV_TLC", "max_CIT", "early_uROR", "ACR"]]
    merged = pd.concat(
        [stage3.reset_index(drop=True), additional.reset_index(drop=True)], axis=1
    ).rename(columns={"Graft_Listing_Duration": "WLD"})
    # The original v5 was obtained by dropping O2 from v4 with no other edits.
    merged = merged.drop(columns=["O2"])
    return merged.loc[:, FINAL_COLUMNS].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-stage3", action="store_true",
                        help="Reconstruct stage3 from de-identified primary raw data.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/analysis_input_rebuilt.csv",
                        help="Destination; historical reference input is never overwritten by default.")
    args = parser.parse_args()
    stage3 = reconstruct_stage3() if args.rebuild_stage3 else pd.read_csv(STAGE3_REFERENCE)
    prepared = merge_supplementary(stage3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output, index=False)
    print(f"Prepared {len(prepared)} rows and {len(prepared.columns)} columns: {args.output}")
    print(f"Historical reference for independent review: {FINAL_REFERENCE}")


if __name__ == "__main__":
    main()
