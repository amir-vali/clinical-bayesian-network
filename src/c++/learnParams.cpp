// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#include <iostream>
#include <fstream>
#include <string>

#include <agrum/tools/database/DBInitializerFromCSV.h>
#include <agrum/BN/learning/scores_and_tests/scoreBIC.h>
#include <agrum/BN/learning/BNLearner.h>
#include <agrum/BN/BayesNet.h>
#include <agrum/BN/io/BIF/BIFWriter.h>

#define SET_SCORE learner.useScoreAIC();

/// get the dag for which we learn the parameters
gum::DAG createDag(const std::string& dag_filename) {
  gum::DAG dag;

  std::ifstream myfile;
  myfile.open(dag_filename);
  if (myfile.is_open()) {
    int nb_nodes, nb_arcs;
    gum::NodeId tail, head;

    myfile >> nb_nodes >> nb_arcs;
    for (int i = 0; i < nb_nodes; ++i) {
      dag.addNode();
    }

    for (int i = 0; i < nb_arcs; ++i) {
      myfile >> tail >> head;
      dag.addArc(tail, head);
    }
  }
  return dag;
}


/// create the database
gum::learning::DatabaseTable databaseFromCSV(const std::string& csv_filename,
                                             const bool has_weight) {
  // read the database from a csv file
  gum::learning::DBInitializerFromCSV initializer(csv_filename);

  const auto& var_names = initializer.variableNames();
  std::size_t nb_vars = var_names.size();
  if (has_weight) nb_vars--;

  std::vector< std::string > missing_values = {""};
  gum::learning::DBTranslatorSet translator_set;
  gum::learning::DBTranslator4LabelizedVariable translator (missing_values);
  for (std::size_t i = 0; i < nb_vars; ++i) {
    translator_set.insertTranslator(translator, i);
  }

  // if there is a weight, add a column to capture it
  gum::learning::DBTranslator4ContinuousVariable cont_translator;
  if (has_weight) {
    translator_set.insertTranslator(cont_translator, nb_vars);
  }

  // finalize the reading from the csv file
  gum::learning::DatabaseTable database(translator_set);
  database.setVariableNames(initializer.variableNames());
  initializer.fillDatabase(database);

  // if there is a weight, update the weight of all the rows and remove
  // the weight column
  if (has_weight) {
    // assign the correct weight
    for (const auto& dbrow: database) {
      auto& row = const_cast<gum::learning::DBRow <gum::learning::DBTranslatedValue>&>(dbrow);
      const double weight = std::stod(cont_translator.translateBack(row.row()[nb_vars]));
      row.weight() = weight;
    }
    database.eraseTranslators(nb_vars); // remove the weight column
  }

  return database;
}


/// learn the parameters from the dataset and the dag
void learnParameters(const std::string& bn_filename,
                     const gum::DAG& dag,
                     const gum::learning::DatabaseTable& database,
                     const double epsilon) {
  gum::learning::BNLearner< double > learner(database);
  SET_SCORE
  learner.useSmoothingPrior(0.1);
  learner.useEM(epsilon);
  gum::BayesNet< double > bn = learner.learnParameters(dag);

  std::ofstream myfile;
  myfile.open(bn_filename);
  gum::BIFWriter< double > writer;
  writer.write(myfile, bn);
}


void usage(const std::string& msg) {
  std::cout << msg << std::endl;
  std::cout << "Usage: learnParameters csv_filename dag_filename output_bn_filename [EM_epsilon=10^-2]" << std::endl;
  exit(1);
}


int main(int argc, char **argv) {
  // parse the arguments
  if ((argc < 4) or (argc > 5)) usage("invalid number of arguments");
  double epsilon = 1e-2;
  if (argc == 5) {
    epsilon = std::stod(argv[4]);
  }

  auto dag = createDag(argv[2]);
  auto database = databaseFromCSV(argv[1], true);
  learnParameters(argv[3], dag, database, epsilon);
  
  return 0;
}
