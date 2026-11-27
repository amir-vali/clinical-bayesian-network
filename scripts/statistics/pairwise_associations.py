# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Optional descriptive statistical analysis from the manuscript.

Run from the project root. These analyses are separate from bootstrap structure learning.
"""

"""
Title: Data Preparation and Pairwise Association Computation Script
Description:
    1. Reads the CSV file "BDD1.csv" into a pandas DataFrame.
    2. Performs minor data cleaning (e.g., fixing inconsistent entries).
    3. Renames columns for clarity and standardization.
    4. Reorders columns based on a predefined temporal sequence.
    5. Defines functions to compute different correlation/association measures:
       - Pearson correlation (numeric vs numeric)
       - Point-biserial correlation (numeric vs binary)
       - Phi coefficient (binary vs binary)
       - ANOVA + partial eta-squared (numeric vs multi-categorical)
    6. Iterates over all pairs of variables to compute pairwise associations,
       storing them in matrices for correlation/effect size and p-values.
    7. Applies Benjamini-Hochberg correction for multiple comparisons.
    8. Outputs CSV files with the raw correlation, adjusted p-values, and
       a normalized correlation matrix (absolute values).
    9. Visualizes the correlation matrix in a half-heatmap, annotating the
       upper triangle with numeric values and p-values.
"""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype
import seaborn as sns
import matplotlib.pyplot as plt
import unicodedata

from scipy import stats
from statsmodels.stats.multitest import multipletests

###############################################################################
# Step 1: Data Reading and Preliminary Cleaning
###############################################################################

# Load data from CSV
df = pd.read_csv('data/raw/cohort_supplementary_deidentified.csv')

# debugging
# print("=== DF SHAPE ===", df.shape)
# print("=== DTYPES ===")
# print(df.dtypes.astype(str).sort_values())
# print("=== NA COUNTS (top 30) ===")
# print(df.isna().sum().sort_values(ascending=False).head(30))

# Fix minor data inconsistency in 'VNI_pre' column ("Non " -> "Non")
df.loc[df['VNI_pre'] == 'Non ', 'VNI_pre'] = 'Non'

# ACR: missing -> "Non/0"  (exception)
df["ACR"] = df["ACR"].fillna("Non")

# Rename columns for clarity
df.rename(columns={
    'Age_R': 'Age',
    'Sexe': 'Sex',
    'Taille_R': 'Height',
    'bmi': 'BMI',
    'VEMS': 'FEV1',
    'CVF': 'FVC',
    'CPT': 'TLC',
    'Greffe_type': 'Graft_Type',
    'Time_Listing_Greffe': 'WLD',
    'SU': 'SupEmer',
    'VNI_pre': 'NIV',
    'O2_pre': 'O2',
    'Time_DC': 'Time_to_Death',
    'Duree_VM': 'MV_Duration',
    'ECLS_post': 'ECLS',
    'AMR_early': 'AMR',
    'Bacterie_1an': 'BP_1y',
    'Mycose_1an': 'MP_1y',
    'CMV_1an': 'VP_1y',
    'VR/CPT': 'RV/TLC',
    'CMV_R': 'CMV_rs',
    'TM6': '6MWD',
    'Ischemie_max': 'max_CIT',
    'Reprise_chir': 'early_uROR',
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
# Step 2: Reordering Columns (Temporal Order)
###############################################################################
temporal_order = [
    'Age', 'Sex', 'Height', 'CMV_rs',                   # 1st Temporal Order
    'BMI',                                              # 2nd Temporal Order
    'FEV1', 'FVC', 'TLC', '6MWD', 'RV/TLC',             # 3rd Temporal Order
    'NIV',                                       # 4th Temporal Order
    'WLD', 'SupEmer',                                   # 5th Temporal Order
    'Graft_Type', 'max_CIT', 'early_uROR',              # 6th Temporal Order
    'MV_Duration', 'ECLS',                              # 7th Temporal Order
    'AMR', 'ACR', 'BP_1y', 'MP_1y', 'VP_1y',            # 8th Temporal Order
    'CLAD',                                             # 9th Temporal Order
    'Time_to_Death'                                     # 10th Temporal Order
]

report_column_order = ['Age', 'Sex', 'Height', 'BMI', 'CMV_rs', 'FEV1', 'FVC', 'TLC', 'RV/TLC',
'6MWD', 'NIV', 'SupEmer', 'WLD', 'max_CIT', 'Graft_Type', 'early_uROR', 'ECLS',
'MV_Duration', 'ACR', 'AMR', 'BP_1y', 'MP_1y', 'VP_1y', 'CLAD', 'Time_to_Death']

# Restrict the DataFrame to the listed columns (if they exist) and reorder
df = df[report_column_order]

def rename_column_if_needed(df, old_name, new_name):
    # Check if the column exists and hasn't already been renamed
    if old_name in df.columns and new_name not in df.columns:
        df.rename(columns={old_name: new_name}, inplace=True)

name_pairs = [('Graft_Type', 'GType'), ('SupEmer', 'SEm'), ('MV_Duration', 'MVD'), ('Time_to_Death', 'TTD')]
for name_pair in name_pairs:
    rename_column_if_needed(df, name_pair[0], name_pair[1])

# debugging
# print("\n=== AFTER RENAME/REORDER ===")
# print("shape:", df.shape)
# print(df.dtypes.astype(str).sort_values())
# print(df.isna().sum().sort_values(ascending=False).head(30))
###############################################################################
# Step 3: Define Helper Functions for Pairwise Association
###############################################################################

def pearson_corr(x, y, data):
    """
    Compute the Pearson correlation coefficient for two numeric variables.

    Parameters
    ----------
    x : str
        Column name for the first numeric variable.
    y : str
        Column name for the second numeric variable.
    data : pd.DataFrame
        The main DataFrame containing the data.

    Returns
    -------
    corr : float
        Pearson correlation coefficient (range: -1 to 1).
    pval : float
        Two-tailed p-value for testing non-correlation.
    """
    valid_data = data[[x, y]].dropna()
    if len(valid_data) > 1:
        corr, pval = stats.pearsonr(valid_data[x], valid_data[y])
        return corr, pval
    return np.nan, np.nan


def point_biserial_corr(x, y, data, debug=False):
    """
    Compute the point-biserial correlation for one numeric and one binary variable.

    Parameters
    ----------
    x : str
        Column name for the numeric variable.
    y : str
        Column name for the categorical/binary variable.
    data : pd.DataFrame
        The main DataFrame containing the data.

    Returns
    -------
    corr : float
        Point-biserial correlation coefficient (range: -1 to 1).
    pval : float
        Two-tailed p-value associated with this correlation.
    """
    valid_data = data[[x, y]].copy()

    # x must be numeric
    valid_data[x] = pd.to_numeric(valid_data[x], errors="coerce")

    # y -> binary codes, but KEEP NaNs as NaN
    if is_bool_dtype(valid_data[y]):
        valid_data[y] = valid_data[y].astype("float")  # so we can keep NaN
    elif not is_numeric_dtype(valid_data[y]):
        y_raw = valid_data[y]
        mask = y_raw.notna()
        codes = pd.Series(np.nan, index=y_raw.index, dtype="float")
        codes.loc[mask] = pd.factorize(y_raw.loc[mask], sort=True)[0].astype(float)
        valid_data[y] = codes
    else:
        valid_data[y] = pd.to_numeric(valid_data[y], errors="coerce").astype("float")

    n0 = valid_data[[x, y]].dropna().shape[0]
    valid_data = valid_data.dropna(subset=[x, y])
    n1 = len(valid_data)

    if debug:
        print(f"[DEBUG PB] {x} vs {y} | dropna after cleaning={n1}")

    # ensure binary AFTER cleaning
    if valid_data[y].nunique() != 2:
        return np.nan, np.nan

    if n1 > 1:
        corr, pval = stats.pointbiserialr(
            valid_data[x].astype(float).to_numpy(),
            valid_data[y].astype(int).to_numpy()
        )
        return corr, pval

    return np.nan, np.nan

def phi_coefficient(x, y, data):
    """
    Compute the Phi coefficient for two binary variables (2x2 contingency table).

    Parameters
    ----------
    x : str
        Column name for the first binary variable.
    y : str
        Column name for the second binary variable.
    data : pd.DataFrame
        The main DataFrame containing the data.

    Returns
    -------
    phi : float
        Phi coefficient (range: -1 to 1).
    pval : float
        p-value from the chi-square test used in this computation.
    """
    valid_data = data[[x, y]].dropna()
    if len(valid_data) <= 1:
        return np.nan, np.nan

    tab = pd.crosstab(valid_data[x], valid_data[y])
    if tab.shape != (2, 2):
        return np.nan, np.nan  # phi only for 2 x 2

    chi2, pval, _, _ = stats.chi2_contingency(tab, correction=False)

    a, b = tab.iloc[0, 0], tab.iloc[0, 1]
    c, d = tab.iloc[1, 0], tab.iloc[1, 1]
    denom = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom == 0:
        return np.nan, np.nan

    phi = (a * d - b * c) / denom
    return phi, pval


def anova_numeric_cat(numeric_var, cat_var, data):
    """
    Perform a one-way ANOVA for a numeric vs. multi-categorical variable.
    Compute partial eta-squared as an effect size.

    This is used to measure how much the numeric variable differs across
    the categories of the other variable.

    Parameters
    ----------
    numeric_var : str
        Column name for the numeric variable (float64).
    cat_var : str
        Column name for the categorical variable (object type, >2 categories).
    data : pd.DataFrame
        The main DataFrame containing the data.

    Returns
    -------
    effect_size : float
        Partial eta-squared in [0, 1]. Higher indicates stronger group differences.
    pval : float
        p-value from the ANOVA test (testing if means are equal across categories).
    """
    valid_data = data[[numeric_var, cat_var]].dropna()

    # Identify unique categories
    categories = valid_data[cat_var].unique()

    # We need at least 2 categories for a valid ANOVA
    if len(categories) < 2:
        return np.nan, np.nan

    # Split numeric data by category
    groups = [valid_data[valid_data[cat_var] == cat][numeric_var].values
              for cat in categories]

    # Perform one-way ANOVA
    F_stat, pval = stats.f_oneway(*groups)

    # If F_stat is NaN (can happen if groups are identical), return NaN
    if np.isnan(F_stat):
        return np.nan, np.nan

    # Compute partial eta-squared
    df_effect = len(categories) - 1
    df_error = len(valid_data) - len(categories)
    if df_error <= 0:
        # Not enough data for a proper error term
        return np.nan, np.nan

    # partial eta-squared = (F * df_effect) / ((F * df_effect) + df_error)
    partial_eta_sq = (F_stat * df_effect) / ((F_stat * df_effect) + df_error)

    return partial_eta_sq, pval


def cramers_v(x, y, data):
    """
    Compute Cramér's V for association between two categorical variables.

    Parameters
    ----------
    x : str
        The column name for the first categorical variable.
    y : str
        The column name for the second categorical variable.
    data : pd.DataFrame
        The DataFrame containing the columns x and y.

    Returns
    -------
    v : float
        Cramér's V statistic, ranging from 0 (no association) to 1 (perfect association).
    pval : float
        p-value from the chi-square test of independence. If p < 0.05 (after correction),
        one can reject the null hypothesis of independence.

    Notes
    -----
    - Cramér's V is computed as:

        V = sqrt( chi2 / ( n * (min(r, c) - 1) ) )

      where
        chi2 is the chi-square statistic,
        n is the total number of observations,
        r and c are the dimensions of the contingency table.
    - This measure is valid for both 2x2 tables and larger contingency tables.
    """
    # Drop rows with missing values in either variable
    valid_data = data[[x, y]].dropna()

    # If there's insufficient data to form a valid table, return NaN
    if len(valid_data) < 2:
        return np.nan, np.nan

    # Create the contingency table
    confusion_matrix = pd.crosstab(valid_data[x], valid_data[y])

    # Chi-square test of independence
    chi2, pval, _, _ = stats.chi2_contingency(confusion_matrix)

    # Compute total observations
    n = confusion_matrix.sum().sum()

    # If the minimum dimension is 1, can't compute Cramér's V properly
    # (this would happen if there's only 1 category in x or y after dropping NaNs)
    if min(confusion_matrix.shape) < 2:
        return np.nan, np.nan

    # Compute Cramér's V
    v = np.sqrt(chi2 / (n * (min(confusion_matrix.shape) - 1)))
    return v, pval

###############################################################################
# Step 4: Create DataFrames to Store Pairwise Results
###############################################################################
corr_matrix = pd.DataFrame(index=df.columns, columns=df.columns, dtype=float)
pval_matrix = pd.DataFrame(index=df.columns, columns=df.columns, dtype=float)

###############################################################################
# Step 5: Compute Pairwise Associations
###############################################################################
# debugging
# print("=== VARIABLES USED FOR CORR ===", len(df.columns))
# print(df.columns)
for i in df.columns:
    for j in df.columns:
        if i == j:
            # Same variable: perfect correlation/effect size = 1, p-value = 0
            corr_matrix.loc[i, j] = 1.0
            pval_matrix.loc[i, j] = 0.0
        else:
            # Case A: Both columns have exactly 2 unique values (binary vs binary)
            if df[i].nunique() == 2 and df[j].nunique() == 2:
                corr, pval = phi_coefficient(i, j, df)

            # Case B: Both columns are float64 (numeric vs numeric)
            elif is_numeric_dtype(df[i]) and is_numeric_dtype(df[j]):
                corr, pval = pearson_corr(i, j, df)

            # Case C: One numeric, one binary (point-biserial)
            elif is_numeric_dtype(df[i]) and df[j].nunique() == 2:
                corr, pval = point_biserial_corr(i, j, df)
                # debugging
                # if pd.isna(corr):
                #     _ = point_biserial_corr(i, j, df, debug=True)
            elif df[i].nunique() == 2 and is_numeric_dtype(df[j]):
                corr, pval = point_biserial_corr(j, i, df)  # reverse order
                # debugging
                # if pd.isna(corr):
                #     _ = point_biserial_corr(j, i, df, debug=True)

            # Case D: Numeric vs multi-categorical (use ANOVA + partial eta-squared)
            elif is_numeric_dtype(df[i]) and (not is_numeric_dtype(df[j])) and df[j].nunique() > 2:
                corr, pval = anova_numeric_cat(i, j, df)
            elif is_numeric_dtype(df[j]) and (not is_numeric_dtype(df[i])) and df[i].nunique() > 2:
                corr, pval = anova_numeric_cat(j, i, df)  # reverse order

            # Case E: Both categorical (Cramér's V)
            elif (not is_numeric_dtype(df[i])) and (not is_numeric_dtype(df[j])):
                corr, pval = cramers_v(i, j, df)
            else:
                corr, pval = np.nan, np.nan

            corr_matrix.loc[i, j] = corr
            pval_matrix.loc[i, j] = pval

###############################################################################
# Step 6: Apply Benjamini-Hochberg Correction
###############################################################################
flat_pvals = pval_matrix.values.flatten()
flat_pvals = flat_pvals[~np.isnan(flat_pvals)]  # Exclude NaNs

if len(flat_pvals) > 0:
    _, corrected_pvals, _, _ = multipletests(flat_pvals, alpha=0.05, method='fdr_bh')

    # Replace adjusted p-values back into the matrix
    pvals_iter = iter(corrected_pvals)
    for row_i in range(pval_matrix.shape[0]):
        for col_j in range(pval_matrix.shape[1]):
            if not np.isnan(pval_matrix.iat[row_i, col_j]):
                pval_matrix.iat[row_i, col_j] = next(pvals_iter)

alpha = 0.05
sig_corr_matrix = corr_matrix.copy()

# For each pair, if p >= alpha, set the correlation to NaN, so it won’t show
for i in range(len(sig_corr_matrix)):
    for j in range(len(sig_corr_matrix)):
        if pval_matrix.iloc[i, j] >= alpha:
            sig_corr_matrix.iloc[i, j] = np.nan
###############################################################################
# Step 7: Normalize Correlation/Effect Size (Optional)
###############################################################################
# For Pearson and point-biserial, range is [-1, +1].
# For phi, Cramér's V, and partial eta-squared, range is [0, 1].
# We'll take absolute values so everything shows up in [0, 1].
corr_matrix_normalized = corr_matrix.abs()

###############################################################################
# Step 8: Save Results to CSV
###############################################################################
corr_matrix.to_csv('results/correlation_matrix_raw.csv')
pval_matrix.to_csv('results/correlation_matrix_pvalues.csv')
corr_matrix_normalized.to_csv('results/correlation_matrix_normalized.csv')

###############################################################################
# Step 9: Visualization (Heatmap + Upper Triangle Annotations)
###############################################################################
annot_mat = corr_matrix.copy().astype(float)  # ensure it's float

for i in range(annot_mat.shape[0]):
    for j in range(annot_mat.shape[1]):
        pval = pval_matrix.iloc[i, j]
        if pval >= alpha:
            # Not significant => store NaN so no numeric text will be shown
            annot_mat.iat[i, j] = np.nan
        else:
            # Significant => keep the original correlation numeric
            # (already in corr_matrix)
            pass

ann_str = annot_mat.copy().astype(object)  # allows strings
for i in range(ann_str.shape[0]):
    for j in range(ann_str.shape[1]):
        val = ann_str.iat[i, j]
        if pd.isna(val):
            ann_str.iat[i, j] = ""  # no text for NaN
        else:
            ann_str.iat[i, j] = f"{val:.2f}"  # format floats to 2 decimals


n = corr_matrix.shape[0]
cell = 0.60
plt.figure(figsize=(cell * n, cell * n))

# plt.figure(figsize=(12, 10))

# Create a mask for the upper triangle, so the heatmap only shows the lower triangle
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

# Draw a heatmap of the lower triangle
sns.heatmap(
    corr_matrix,        # color shading from actual correlations (including non-sig)
    mask=mask,
    annot=ann_str,    # only place numeric text in cells that are significant
    fmt="",
    cmap="coolwarm",
    center=0
)

# Annotate the upper triangle with the normalized correlation/effect size and p-values
for i in range(len(corr_matrix)):
    for j in range(len(corr_matrix)):
        if i < j:  # upper triangle
            # Show normalized value (0 to 1) and adjusted p-value
            plt.text(
                x=j + 0.5,
                y=i + 0.5,
                s=f"{corr_matrix_normalized.iloc[i, j]:.2f}\np={pval_matrix.iloc[i, j]:.2f}",
                ha='center',
                va='center',
                fontsize=7,
                color='black'
            )

# plt.title("Correlation / Association Matrix\n(Lower Triangle: Color-coded, Upper Triangle: Values & Adjusted p-values)")
# plt.savefig("correlation_matrix_visualization.png", dpi=150, bbox_inches='tight')
plt.savefig("sig_correlation_matrix_visualization.png", dpi=150, bbox_inches='tight')
plt.savefig(
    "sig_correlation_matrix_visualization.pdf",
    bbox_inches="tight",
    format="pdf"
)
plt.show()
