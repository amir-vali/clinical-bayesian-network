# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Two-stage structural EM and BN structure learning.

Run from the project root.

Terminology:
    In historical variable names and filenames, "CPT" refers to the
    French term "Capacité Pulmonaire Totale", equivalent to
    "Total Lung Capacity" (TLC) in English.

    This should not be confused with "Conditional Probability Table",
    which is also abbreviated as CPT in Bayesian networks.

    The dataset uses "TLC" as the column name, while some historical
    filenames retain the abbreviation "cpt".
"""

import os
import re
import subprocess
import numpy as np
import pandas as pd
import pyAgrum as gum
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'engine'))
import mixed
import shutil


# Use command-line argument for the input filename
if len(sys.argv) > 4:
    input_filename = sys.argv[1]
    EXE_DIR_0 = sys.argv[2]
    score = sys.argv[3]
    graph = sys.argv[4]
else:
    input_filename = "data/processed/analysis_input.csv"  # Default filename if not provided
    EXE_DIR_0 = "default_EXE_DIR"  # Default EXE_DIR if not provided
    score = "AIC"  # Default score
    graph = "DAG"  # Convergence criterion can also be CPDAG

# create the dataframe without CPT
primary_df = pd.read_csv(input_filename)
df_without_cpt = primary_df.drop(columns=['TLC'])

DAG_DIR = "CPBayes_DAG"
CSV_DIR = "data"
cpbayes_file = "scripts/cpbayes.py"
csv2cpbayes_cpt = "scripts/csv2cpbayes.py"
csv2cpbayes_no_cpt = "scripts/csv2cpbayes_no_cpt.py"

if not os.path.isdir("outputs"):
    os.mkdir("outputs")

# Assign values to the variables based on the suffixes
EXE_DIR = f"{graph.upper()}_{score.upper()}" + EXE_DIR_0
TEMP_DIR = f"{EXE_DIR}_raw"
output_filename1 = f"outputs/output_no_cpt_{EXE_DIR.lower()}.csv"
output_filename2 = f"outputs/output_with_cpt_{EXE_DIR.lower()}.csv"
param_file = f"bin/learnParams_{score.lower()}.exe"

# Historical zero-indexed convergence cutoff; see perform_imputation().
convergence_limit = 10


# Function to check and create the directory if it does not exist
def check_and_create(directory, subdirectory):
    full_path = os.path.join(directory, subdirectory)
    if not os.path.isdir(full_path):
        os.makedirs(full_path)


def get_python_command():
    """Determine the correct python command for the environment."""
    if shutil.which('python'):
        return 'python'  # 'python' exists in the path
    elif shutil.which('python3'):
        return 'python3'  # 'python3' exists in the path
    else:
        raise EnvironmentError("No suitable Python version found.")


# Checking and creating directories
check_and_create(CSV_DIR, EXE_DIR)
check_and_create(CSV_DIR, TEMP_DIR)

# Get the correct Python command
python_cmd = get_python_command()


# Function to create dictionaries for columns with missing values,
# without missing values, and their corresponding values
def get_missing_values(df, target_columns_limit=11):
    """Record missing and observed values for each row of a weighted EM input."""
    target_df = df.iloc[:, :target_columns_limit]  # Selecting first 'target_columns_limit' columns for missing values
    full_df = df  # Using the full dataframe for not missing values and nested dict
    missing_dict = {}
    not_missing_dict = {}
    nested_dict = {}
    for i, row in target_df.iterrows():
        # Check if the row index exists in the full dataframe
        if i in full_df.index:
            if row.isnull().any():
                missing_cols = row[row.isnull()].index.tolist()
                missing_dict[i] = missing_cols
            full_not_missing_cols = full_df.columns[full_df.loc[i].notnull()].tolist()
            not_missing_dict[i] = full_not_missing_cols
            nested_dict[i] = {col: int(full_df.at[i, col]) for col in full_not_missing_cols if
                              not pd.isnull(full_df.at[i, col])}
    return missing_dict, not_missing_dict, nested_dict


# Import the learned graph by CPBayes
# filename_dag = "CPBayes_DAG/test.dag"
def learn_bn_structure(data_filename, filename_dag):
    """Load a CPBayes DAG and map its positional nodes to dataset columns."""
    # Load dataset with missing values (original_df)
    data = pd.read_csv(data_filename)
    col_dict = {f'X{i}': col for i, col in enumerate(data.columns)}
    # read the dag learned by CPBayes and create a Bayesian Netowrk from it
    f = open(filename_dag, "r")
    cpbayes_dag = f.read()
    for x, col_name in col_dict.items():
        pattern = r'\b{}\b'.format(x)
        cpbayes_dag = re.sub(pattern, col_name, cpbayes_dag)
    bn_structure = gum.fastBN(f'{cpbayes_dag}')
    return bn_structure


def convert_and_save_dag(dag_file_name, output_file_name):
    """Rewrite CPBayes DAG text into numeric edges for parameter learning."""
    def convert_dag_format(dag_content):
        # Remove any trailing newlines or whitespace
        dag_content = dag_content.strip()

        # Split the content into nodes and arcs
        parts = dag_content.split(';')
        nodes = [p for p in parts if '->' not in p]
        arcs = [p for p in parts if '->' in p]

        # Create a mapping of node names to their numeric indices
        node_indices = {node: int(node[1:]) for node in nodes}

        # Convert arcs to the new format
        converted_arcs = [(node_indices[arc.split('->')[0]], node_indices[arc.split('->')[1]]) for arc in arcs]

        # Prepare the new format content
        new_format_content = f"{len(node_indices)} {len(arcs)}\n"
        new_format_content += "\n".join([f"{arc[0]} {arc[1]}" for arc in converted_arcs])

        return new_format_content

    # Read the DAG content from the file
    with open(dag_file_name, 'r') as file:
        orig_dag_content = file.read()

    # Convert the DAG content using the modified function
    converted_dag_content = convert_dag_format(orig_dag_content)

    # Save the converted content to the specified output file
    with open(output_file_name, 'w') as file:
        file.write(converted_dag_content)


# Function to generate new samples with probabilities from a Potential object
def generate_samples_with_probabilities(P, bn, miss_dict):
    """Enumerate imputed value configurations with posterior probabilities."""
    generated_samples = []
    inst = gum.Instantiation()
    inst.addVarsFromModel(bn, miss_dict)

    while not inst.end():
        combination = inst.todict()
        prob = P[inst]
        generated_samples.append((combination, prob))
        inst.inc()

    return generated_samples


# Function to run CPBayes scripts
def run_cpbayes_pipeline(script_name=csv2cpbayes_cpt):
    try:
        subprocess.run([python_cmd, script_name, "--exe_dir", EXE_DIR, "--exe_type", f"{score.lower()}"],
                       check=True)
        subprocess.run([python_cmd, cpbayes_file, "--exe_dir", EXE_DIR], check=True)
    except subprocess.CalledProcessError as e:
        print("An error occurred while running CPBayes scripts:", e)
        raise


# Function to learn the parameters using learnParams
def run_learn_params(csv_file, dag_file, bif_file):
    """Invoke the external parameter estimator to write a BIF model."""
    try:
        # Construct the command
        command = [str(Path(param_file).resolve()), csv_file, dag_file, bif_file]

        # Execute the command
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print("An error occurred while running the learnParams command:", e)
        print(e.stdout)
        print(e.stderr)
        raise


# Function to create an input for the second loop from the output of the first loop
# primary data is the original dataset, including all columns with missing values for
# specific column (CPT)), and no missing value for red columns (dropped samples with missing values in red columns)
# previous_output and missing_dict are the outputs of the first imputation
def replace_rows(primary_data, previous_output, missing_dict):
    """Reinsert the omitted TLC column into first-pass weighted samples."""
    # Find the position of the extra column in primary_data
    extra_column = 'TLC'
    extra_column_position = primary_data.columns.get_loc(extra_column)

    # Step 1: Prepare the replacement data
    replacements = []
    # Identify the first index in final_output where the last column's value is not 1
    last_column = previous_output.columns[-1]
    start_index = previous_output[previous_output[last_column] != 1].index.min()

    for key, columns in missing_dict.items():
        # Calculate the size for the current key
        size = 1
        for column in columns:
            size *= previous_output[column].nunique()

        # Extract the relevant rows from final_output
        end_index = start_index + size
        replacement_rows = previous_output.iloc[start_index:end_index].copy()

        # Handle the extra column in primary_data
        extra_column_value = primary_data.loc[key, extra_column]
        # Convert to int64 if not NaN
        if not pd.isna(extra_column_value):
            extra_column_value = np.int64(extra_column_value)
        replacement_rows.insert(extra_column_position, extra_column, extra_column_value)

        replacements.append((key, replacement_rows))
        start_index = end_index

    # Step 2: Replace the rows in primary_data
    # To avoid index issues, first drop all the rows, then append new ones
    rows_to_drop = [key for key, _ in replacements]
    output_data = primary_data.drop(rows_to_drop)

    for _, replacement_data in replacements:
        output_data = pd.concat([output_data, replacement_data], ignore_index=True)

    return output_data


# Perform iterative missing value imputation using EM and BNs
def perform_imputation(original_df):
    """Structural EM first pass on the data excluding TLC."""
    # Drop missing values for the red columns
    original_df = original_df.dropna(subset=original_df.columns[11:], how='any').reset_index(drop=True)
    missing_dict, not_missing_dict, nested_dict = get_missing_values(original_df, 10)
    converged = False
    iteration_number = 0
    previous_dag = gum.DAG()
    previous_cpdag = gum.MixedGraph()
    # Initialize a new column in original_df for probabilities
    original_df['sample_probability'] = 1.0
    # Copy the original dataframe
    updated_df = original_df.copy()
    not_missing_df = updated_df.dropna().copy()
    while not converged:
        # dropping NA values and make dataframe's dtype int64 (to avoid error for BNlearner)
        not_missing_df = updated_df.dropna().copy()
        for column in not_missing_df.columns[:-1]:
            if not_missing_df[column].dtype == 'float64':
                not_missing_df[column] = not_missing_df[column].astype('int64')
        # Saving the updated dataframe containing the probability column in each iteration to read by csv2cpbayes
        prob_filename = os.path.join(CSV_DIR, EXE_DIR, f'updated_df_with_prob_{iteration_number}.csv')
        not_missing_df.to_csv(prob_filename, index=False)
        # Save the dataframe after dropping NA values and probability column
        # to use for creating a dag structure without a probability variable
        # and a bayesian network over the same set of variables
        csv_filename = os.path.join(CSV_DIR, TEMP_DIR, f'updated_df_no_prob_{iteration_number}.csv')
        not_missing_df.iloc[:, :-1].to_csv(csv_filename, index=False)
        # Run CPBayes pipeline
        run_cpbayes_pipeline(csv2cpbayes_no_cpt)
        # Create a BN structure from available data
        dag_filename = os.path.join(DAG_DIR, EXE_DIR, f'updated_df_with_prob_{iteration_number}.dag')
        bn_structure = learn_bn_structure(csv_filename, dag_filename)
        current_dag = bn_structure.dag()

        # Check for convergence
        if graph == "DAG":
            if previous_dag == current_dag or iteration_number == convergence_limit:
                converged = True
            else:
                previous_dag = gum.DAG(current_dag)
        elif graph == "CPDAG":
            current_cpdag = mixed.create_cpdag(bn_structure, [], max(bn_structure.nodes()))
            if previous_cpdag == current_cpdag or iteration_number == convergence_limit:
                converged = True
            else:
                previous_cpdag = gum.MixedGraph(current_cpdag)

        # Learn the parameters for the BN
        # learner = gum.BNLearner(csv_filename)
        # bn = learner.learnParameters(current_dag)

        # learn the parameters using the learnParams
        # first we convert the dag format to a readable file
        new_dag_filename = os.path.join(DAG_DIR, EXE_DIR, f'updated_df_with_prob_format_{iteration_number}.dag')
        convert_and_save_dag(dag_filename, new_dag_filename)
        bif_filename = os.path.join(DAG_DIR, EXE_DIR, f'updated_df_with_prob_format_{iteration_number}.bif')
        run_learn_params(prob_filename, new_dag_filename, bif_filename)
        bn = gum.loadBN(bif_filename)
        new_samples = []  # List to collect new samples
        updated_df2 = original_df.copy()  # copy the original df to modify
        for missing_key_at_nth_position in missing_dict.keys():
            # Create Lazy Propagation object
            lazy = gum.LazyPropagation(bn)
            lazy.eraseAllTargets()
            lazy.addJointTarget(set(missing_dict[missing_key_at_nth_position]))
            lazy.setEvidence(nested_dict[missing_key_at_nth_position])

            # Compute joint posterior for missing values
            post_prob = lazy.jointPosterior(set(missing_dict[missing_key_at_nth_position]))

            # Generate samples with probabilities from post_prob using the Instantiation method
            generated_samples = generate_samples_with_probabilities(post_prob, bn,
                                                                    missing_dict[missing_key_at_nth_position])

            # Iterate over all combinations in generated_samples
            for sampled_combination, prob in generated_samples:
                # Create a new sample with the selected combination for missing values
                new_sample = updated_df2.iloc[missing_key_at_nth_position].copy()
                for col, val in sampled_combination.items():
                    new_sample[col] = float(val)

                # Set the probability for the new sample, rounded to three decimal points
                new_sample['sample_probability'] = round(prob, 4)

                # Add the new sample to the list
                new_samples.append(new_sample)
        # Append all new samples to the DataFrame at once
        updated_df = pd.concat([updated_df2, pd.DataFrame(new_samples)], ignore_index=True)

        # Convert dictionary keys into a list for row indices to remove
        rows_to_remove = list(missing_dict.keys())

        # Remove rows from updated_df based on keys in missing_dict
        updated_df = updated_df.drop(rows_to_remove, axis=0).reset_index(drop=True)

        iteration_number += 1

    return not_missing_df, missing_dict


# Perform iterative missing value imputation using EM and BNs
# primary_filename is the original dataset including all
# variables with categorized variables
def perform_imputation_cpt(primary_filename, previous_output, previous_missing_dict):
    """Structural EM second pass after restoring TLC and previous weights."""
    # Load dataset with missing values (original_df)
    primary_df = pd.read_csv(primary_filename)
    primary_df = primary_df.dropna(subset=primary_df.columns[12:], how='any').reset_index(drop=True)
    # Initialize a new column in original_df for probabilities
    primary_df['sample_probability'] = 1.0
    # Load dataset with missing values (original_df)
    original_df = replace_rows(primary_df, previous_output, previous_missing_dict)
    last_column = original_df.columns[-1]
    # Drop the last column
    missing_df = original_df.drop(last_column, axis=1)
    missing_dict, not_missing_dict, nested_dict = get_missing_values(missing_df)
    converged = False
    iteration_number = 0
    previous_dag = gum.DAG()
    previous_cpdag = gum.MixedGraph()
    # Initialize a new column in original_df for probabilities
    # original_df['sample_probability'] = 1.0
    # Copy the original dataframe
    updated_df = original_df.copy()
    not_missing_df = updated_df.dropna().copy()
    while not converged:
        # dropping NA values and make dataframe's dtype int64 (to avoid error for BNlearner)
        not_missing_df = updated_df.dropna().copy()
        for column in not_missing_df.columns[:-1]:
            if not_missing_df[column].dtype == 'float64':
                not_missing_df[column] = not_missing_df[column].astype('int64')
        # Saving the updated dataframe containing the probability column in each iteration to read by csv2cpbayes
        prob_filename = os.path.join(CSV_DIR, EXE_DIR, f'updated_df_with_prob_cpt_{iteration_number}.csv')
        not_missing_df.to_csv(prob_filename, index=False)
        # Save the dataframe after dropping NA values and probability column
        # to use for creating a dag structure without a probability variable
        # and a bayesian network over the same set of variables
        csv_filename = os.path.join(CSV_DIR, TEMP_DIR, f'updated_df_no_prob_cpt_{iteration_number}.csv')
        not_missing_df.iloc[:, :-1].to_csv(csv_filename, index=False)
        # Run CPBayes pipeline
        run_cpbayes_pipeline()
        # Create a BN structure from available data
        dag_filename = os.path.join(DAG_DIR, EXE_DIR, f'updated_df_with_prob_cpt_{iteration_number}.dag')
        bn_structure = learn_bn_structure(csv_filename, dag_filename)
        current_dag = bn_structure.dag()

        # Check for convergence
        if graph == "DAG":
            if previous_dag == current_dag or iteration_number == convergence_limit:
                converged = True
            else:
                previous_dag = gum.DAG(current_dag)
        elif graph == "CPDAG":
            current_cpdag = mixed.create_cpdag(bn_structure, [], max(bn_structure.nodes()))
            if previous_cpdag == current_cpdag or iteration_number == convergence_limit:
                converged = True
            else:
                previous_cpdag = gum.MixedGraph(current_cpdag)

        # Learn the parameters for the BN
        # learner = gum.BNLearner(csv_filename)
        # bn = learner.learnParameters(current_dag)

        # learn the parameters using the learnParams
        # first we convert the dag format to a readable file
        new_dag_filename = os.path.join(DAG_DIR, EXE_DIR, f'updated_df_with_prob_format_cpt_{iteration_number}.dag')
        convert_and_save_dag(dag_filename, new_dag_filename)
        bif_filename = os.path.join(DAG_DIR, EXE_DIR, f'updated_df_with_prob_format_cpt_{iteration_number}.bif')
        run_learn_params(prob_filename, new_dag_filename, bif_filename)
        bn = gum.loadBN(bif_filename)
        new_samples = []  # List to collect new samples
        updated_df2 = original_df.copy()  # copy the original df to modify
        for missing_key_at_nth_position in missing_dict.keys():
            # Create Lazy Propagation object
            lazy = gum.LazyPropagation(bn)
            lazy.eraseAllTargets()
            lazy.addJointTarget(set(missing_dict[missing_key_at_nth_position]))
            lazy.setEvidence(nested_dict[missing_key_at_nth_position])

            # Compute joint posterior for missing values
            post_prob = lazy.jointPosterior(set(missing_dict[missing_key_at_nth_position]))

            # Generate samples with probabilities from post_prob using the Instantiation method
            generated_samples = generate_samples_with_probabilities(post_prob, bn,
                                                                    missing_dict[missing_key_at_nth_position])

            # Iterate over all combinations in generated_samples
            for sampled_combination, prob in generated_samples:
                # Create a new sample with the selected combination for missing values
                new_sample = updated_df2.iloc[missing_key_at_nth_position].copy()
                for col, val in sampled_combination.items():
                    new_sample[col] = float(val)

                # Define old_prob as the value in the last column of new_sample
                # since the last column contains the old probability from the previous imputation
                old_prob = new_sample.iloc[-1]

                # Define new_prob as the product of prob and old_prob
                new_prob = prob * old_prob

                # Set the probability for the new sample, rounded to three decimal points
                new_sample['sample_probability'] = round(new_prob, 4)

                # Add the new sample to the list
                new_samples.append(new_sample)
        # Append all new samples to the DataFrame at once
        updated_df = pd.concat([updated_df2, pd.DataFrame(new_samples)], ignore_index=True)

        # Convert dictionary keys into a list for row indices to remove
        rows_to_remove = list(missing_dict.keys())

        # Remove rows from updated_df based on keys in missing_dict
        updated_df = updated_df.drop(rows_to_remove, axis=0).reset_index(drop=True)

        iteration_number += 1

    return not_missing_df


if __name__ == "__main__":
    # Phase 1: structural EM on the subset without TLC.
    first_output, first_missing_dict = perform_imputation(df_without_cpt)
    first_output.to_csv(output_filename1, index=False)

    # Phase 2: restore TLC and re-estimate the weighted CPT/DAG model.
    second_output = perform_imputation_cpt(
        input_filename, first_output, first_missing_dict
    )
    second_output.to_csv(output_filename2, index=False)
