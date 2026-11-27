# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Optional descriptive statistical analysis from the manuscript.

Run from the project root. These analyses are separate from bootstrap structure learning.
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import unicodedata
import os

###############################################################################
# 1. Read and Clean Data
###############################################################################
df = pd.read_csv("data/raw/cohort_supplementary_deidentified.csv", encoding='utf-8')

# Fix minor data inconsistency in 'VNI_pre' column ("Non " -> "Non")
df.loc[df['VNI_pre'] == 'Non ', 'VNI_pre'] = 'Non'

# ACR: missing -> "Non/0"  (exception)
df["ACR"] = df["ACR"].fillna("Non")

# Rename columns to English
df.rename(columns={
    "Age_R": "Age",
    "Sexe": "Sex",
    "Greffe_type": "Graft_Type",
    "Taille_R": "Height",
    "bmi": "BMI",
    "VEMS": "FEV1",
    "CVF": "FVC",
    "CPT": "TLC",
    "Time_Listing_Greffe": "WLD",
    "SU": "SupEmer",
    "VNI_pre": "NIV",
    "Duree_VM": "MV_Duration",
    "Time_DC": "Time_to_Death",
    "ECLS_post": "ECLS",
    "AMR_early": "AMR",
    "Bacterie_1an": "BP_1y",
    "Mycose_1an": "MP_1y",
    "CMV_1an": "VP_1y",
    "VR/CPT": "RV/TLC",
    "CMV_R": "CMV_rs",
    "TM6": "6MWD",
    "Ischemie_max": "max_CIT",
    "Reprise_chir": "early_uROR",
}, inplace=True)

# RV/TLC: 0, div-by-0 artifacts -> missing
# (safe numeric conversion; anything non-numeric becomes NaN)
df["RV/TLC"] = pd.to_numeric(df["RV/TLC"], errors="coerce")
df.loc[df["RV/TLC"].eq(0), "RV/TLC"] = np.nan

# Categorical -> {0,1} (handle spelling variants) with robust normalization
def _norm_text(x):
    """Normalize text: remove accents, strip spaces, lowercase."""
    x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode("ascii")
    return x.strip().lower()

bin_map_norm = {
    "positive": "Positive",
    "negative": "Negative", "negatif": "Negative"
}

s = df["CMV_rs"].copy()

# Keep NaN as NaN, normalize only non-missing
mask = s.notna()
s = s.astype("object")
s.loc[mask] = s.loc[mask].astype(str).map(_norm_text)

df["CMV_rs"] = s.map(bin_map_norm)

###############################################################################
# 2. Categorize 'Time_to_Death'
###############################################################################
# 'Time_to_Death' is in days. We define 3 categories:
#   <6 months   (0 - 182 days)
#   6-12 months (182 - 365 days)
#   >12 months  (365+ days)
#
# If 'Time_to_Death' is NaN, we treat the patient as being in the >12 months category.

df["Time_to_Death"] = pd.to_numeric(df["Time_to_Death"], errors='coerce')  # ensure numeric
df.loc[df["Time_to_Death"].isna(), "Time_to_Death"] = 999999  # placeholder for "alive >12 months"

bins = [0, 182, 365, np.inf]
labels = ["<6 months", "6-12 months", ">12 months"]
df["Time_to_Death_cat"] = pd.cut(df["Time_to_Death"], bins=bins, labels=labels, include_lowest=True)

###############################################################################
# 3. Helper Functions to Summarize and Compare
###############################################################################


def describe_numeric(series):
    """
    Return a string with mean ± SD for the entire series (after dropping NaN).
    Example: "50.5 ± 13.8"
    """
    valid = series.dropna()
    if len(valid) == 0:
        return "NaN"
    return f"{valid.mean():.1f} ± {valid.std():.1f}"


def describe_numeric_by_group(series, group_series):
    """
    Return a dict of group_label -> "mean ± SD" for each group_label in group_series.
    """
    result = {}
    for grp in group_series.unique():
        subset = series[group_series == grp].dropna()
        if len(subset) == 0:
            result[grp] = "NaN"
        else:
            result[grp] = f"{subset.mean():.1f} ± {subset.std():.1f}"
    return result


def describe_categorical(series):
    """
    Return a string with counts/percent for the entire series, e.g. "31/60 (34/66%)" if 2 levels.
    For multiple levels, produce a condensed summary or just the largest categories.
    """
    valid = series.dropna()
    counts = valid.value_counts()
    total = counts.sum()
    # Example: for a series with 2 categories:
    #  "Yes: 31 (34%), No: 60 (66%)"
    desc_parts = []
    for cat_val, cnt in counts.items():
        perc = (cnt / total) * 100
        desc_parts.append(f"{cat_val}: {cnt} ({perc:.0f}%)")
    return "; ".join(desc_parts) if desc_parts else "NaN"


def describe_categorical_by_group(series, group_series):
    """
    Return a dict of group_label -> "counts (percent)" for each group_label in group_series.
    Percentages are calculated based on the entire dataset.
    """
    result = {}
    total_count = len(series.dropna())  # Total valid entries across all groups

    for grp in group_series.dropna().unique():
        subset = series[group_series == grp].dropna()
        counts = subset.value_counts()
        parts = []
        for cat_val, cnt in counts.items():
            perc = (cnt / total_count) * 100
            parts.append(f"{cat_val}: {cnt} ({perc:.0f}%)")
        result[grp] = "; ".join(parts) if parts else "NaN"
    return result


def kruskal_wallis_test(series, group_series):
    """
    Perform Kruskal-Wallis test for a numeric variable across multiple groups.
    Returns (statistic, dof, pval).
    """
    groups = []
    for grp in group_series.dropna().unique():
        groups.append(series[group_series == grp].dropna())
    if any(len(g) == 0 for g in groups):
        return np.nan, np.nan, np.nan  # at least one group is empty
    stat, pval = stats.kruskal(*groups)
    df_approx = len(groups) - 1  # degrees of freedom for K-W
    return stat, df_approx, pval


def chi_square_or_fisher_test(cat_series, group_series):
    """
    Perform Chi-square test or Fisher's exact test depending on minimum expected counts.
    Returns (test_used, stat, dof, pval).
    """
    contingency = pd.crosstab(cat_series, group_series)
    # Check expected frequencies for each cell
    chi2, pval_chi2, dof, expected = stats.chi2_contingency(contingency)
    if (expected < 5).any():
        # fallback to Fisher exact (works best for 2x2, but in Python we can do extended)
        # For multi-way, we can do 'fisher_exact' only for 2x2. For bigger tables, there's a more advanced approach.
        # We'll do 2x2 check first. If it's bigger, revert to chi-square or use an approximate approach.
        if contingency.shape == (2, 2):
            # exact Fisher for 2x2
            _, pval_fisher = stats.fisher_exact(contingency)
            return "Fisher (2x2)", np.nan, np.nan, pval_fisher
        else:
            # For multi-category we typically stay with Chi-square if it's not 2x2
            return "Chi2 (warning: low expected freq)", chi2, dof, pval_chi2
    else:
        return "Chi2", chi2, dof, pval_chi2


# A small helper to get a short name for the test statistic
def stat_name(test_used):
    if "Chi2" in test_used:
        return "Chi2"
    elif "Fisher" in test_used:
        return "Fisher"
    elif "Kruskal" in test_used:
        return "H"
    else:
        return "Stat"

###############################################################################
# 4. Main Loop: Compare Each Variable vs. 'Time_to_Death_cat'
###############################################################################

# variables_to_compare = [col for col in df.columns if col not in ["Time_to_Death", "Time_to_Death_cat"]]

temporal_order = [
    'Age', 'Sex', 'Height', 'CMV_rs',                   # 1st Temporal Order
    'BMI',                                              # 2nd Temporal Order
    'FEV1', 'FVC', 'TLC', '6MWD', 'RV/TLC',             # 3rd Temporal Order
    'NIV',                                              # 4th Temporal Order
    'WLD', 'SupEmer',                                   # 5th Temporal Order
    'Graft_Type', 'max_CIT', 'early_uROR',              # 6th Temporal Order
    'MV_Duration', 'ECLS',                              # 7th Temporal Order
    'AMR', 'ACR', 'BP_1y', 'MP_1y', 'VP_1y',            # 8th Temporal Order
    'CLAD'                                              # 9th Temporal Order
]


variables_to_compare = [
    var for var in temporal_order
    if var in df.columns  # Ensure it exists in the dataframe
    and var not in ["Time_to_Death", "Time_to_Death_cat"]  # Exclude these variables
]


results = []
for var in variables_to_compare:
    # Drop rows where var or Time_to_Death_cat is NaN
    data_sub = df[[var, "Time_to_Death_cat"]].dropna(subset=[var, "Time_to_Death_cat"])
    n_all = len(data_sub)

    # Summaries for "All"
    if data_sub[var].dtype.kind in ['i','f']:  # numeric
        all_descr = describe_numeric(data_sub[var])
        group_descr = describe_numeric_by_group(data_sub[var], data_sub["Time_to_Death_cat"])
        # Kruskal-Wallis
        stat, df_approx, pval_raw = kruskal_wallis_test(data_sub[var], data_sub["Time_to_Death_cat"])
        test_name = "Kruskal–Wallis"
        stat_str = f"H={stat:.3f}, df={df_approx}" if not np.isnan(stat) else "NaN"
    else:
        # Categorical
        all_descr = describe_categorical(data_sub[var])
        group_descr = describe_categorical_by_group(data_sub[var], data_sub["Time_to_Death_cat"])
        test_used, stat, dof, pval_raw = chi_square_or_fisher_test(data_sub[var], data_sub["Time_to_Death_cat"])
        test_name = test_used
        if pd.isna(stat):
            stat_str = "N/A"
        else:
            stat_str = f"{stat_name(test_used)}={stat:.3f}, df={dof}"

    # Build descriptive columns for each Time_to_Death_cat
    cat_labels = df["Time_to_Death_cat"].cat.categories  # <6 months, 6-12 months, >12 months
    cat_values = []
    for lbl in cat_labels:
        # e.g. "50.5 ± 13.8" or "Yes: 5(50%);No:5(50%)"
        cat_values.append(group_descr.get(lbl, "NaN"))

    results.append({
        "Variable": var,
        "N (All)": n_all,
        "All": all_descr,
        "<6 months": cat_values[0],
        "6-12 months": cat_values[1],
        ">12 months": cat_values[2],
        "Test": test_name,
        "Statistic(df)": stat_str,
        "Raw p": pval_raw
    })

###############################################################################
# 5. Multiple Comparisons Correction (FDR/BH)
###############################################################################
raw_pvals = [r["Raw p"] for r in results if pd.notna(r["Raw p"])]
adjusted_pvals = [np.nan]*len(results)

if len(raw_pvals) > 0:
    _, pvals_corrected, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')
    idx_corrected = 0
    for i, r in enumerate(results):
        if pd.notna(r["Raw p"]):
            adjusted_pvals[i] = pvals_corrected[idx_corrected]
            idx_corrected += 1

# Insert the corrected p-values back
for i, r in enumerate(results):
    r["Adj p"] = adjusted_pvals[i]

###############################################################################
# 6. Convert to DataFrame and Save
###############################################################################
final_df = pd.DataFrame(results, columns=[
    "Variable",
    "N (All)",
    "All",
    "<6 months",
    "6-12 months",
    ">12 months",
    "Test",
    "Statistic(df)",
    "Raw p",
    "Adj p"
])

final_df.to_csv("results/comparison_by_Time_to_Death_cat.csv", index=False, encoding='utf-8-sig')

print("Done! See 'results/comparison_by_Time_to_Death_cat.csv' for the results.")



#-----------------------------------------------------------------
# 1) Pick candidate variables from univariate results.
#    After checking the table, we found that these were significant (or clinically relevant):
candidate_vars = ["FEV1", "FVC", "WLD", "MV_Duration",
                  "ECLS", "BP_1y", "MP_1y", "VP_1y", "CLAD"]

# 2) Convert your 3-level category (labeled "<6 months", etc.)
#    into integer codes 0,1,2.  Keep track of which code
#    corresponds to which category!
df["Time_to_Death_cat_code"] = df["Time_to_Death_cat"].cat.codes
# By default, .cat.codes uses the alphabetical order of labels.
# If you want <6 months=0, 6-12 months=1, >12 months=2,
# first reorder them explicitly:
df["Time_to_Death_cat"] = df["Time_to_Death_cat"].cat.reorder_categories(
    ["<6 months", "6-12 months", ">12 months"]
)
df["Time_to_Death_cat_code"] = df["Time_to_Death_cat"].cat.codes
# Now "Time_to_Death_cat_code" should be 0,1,2 in that order.

# 3) Build a formula using the numeric-coded variable as endog of the form:
# #    Time_to_Death_cat ~ var1 + var2 + var3 + ...
formula_str = "Time_to_Death_cat_code ~ " + " + ".join(candidate_vars)

# 4) Fit the multinomial logistic model
#    Make sure there are no missing values in candidate vars or outcome:
df_model = df.dropna(subset=["Time_to_Death_cat_code"] + candidate_vars)
model = smf.mnlogit(formula_str, data=df_model).fit(maxiter=200)

# 6) Inspect the results
# print(model.summary())
# print(model.summary2())

script_dir = os.path.dirname(os.path.abspath(__file__))  # directory of the running script

result = model.summary2()  # model is your fitted mnlogit instance

# "result.tables" is a list of tables from the summary

# A) Table 0: Basic model stats, info
table0 = result.tables[0]  # Usually the top summary info
df_table0 = pd.DataFrame(table0)
# df_table0.to_csv("results/mnlogit_model_info.csv", index=False)
output_file1 = "results/mnlogit_model_info.csv"
df_table0.to_csv(output_file1, index=False)

# B) Table 1: Coefficients, StdErr, z, p-values, [95% Conf Int]
table1 = result.tables[1]  # Usually the parameter estimates
df_table1 = pd.DataFrame(table1)
# df_table1.to_csv("results/mnlogit_coefficients.csv", index=False)
output_file2 = "results/mnlogit_coefficients.csv"
df_table1.to_csv(output_file2, index=False)

print("Tables successfully written to:")
print(output_file1)
print(output_file2)