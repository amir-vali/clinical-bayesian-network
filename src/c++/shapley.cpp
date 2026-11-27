// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#include <iostream>
#include <fstream>
#include <string>
#include <sstream>

#include <subsets.h>
#include <parentsFinder.h>
#include <agrum/tools/core/exceptions.h>
#include <agrum/tools/database/DBInitializerFromCSV.h>
#include <agrum/BN/learning/scores_and_tests/scoreAIC.h>
#include <agrum/BN/learning/scores_and_tests/scoreBIC.h>
#include <agrum/BN/learning/scores_and_tests/scoreLog2Likelihood.h>


/// create the score
gum::learning::Score* scoreFromDatabase(gum::learning::DatabaseTable& database,
                                        const std::string& score_type) {
  // create the parser
  gum::learning::DBRowGeneratorSet genset;
  gum::learning::DBRowGeneratorParser parser(database.handler(), genset);

  gum::learning::NoPrior prior(database);
  gum::learning::Score* score = nullptr;
  if (score_type == "AIC")
    score = new gum::learning::ScoreAIC(parser, prior);
  else if (score_type == "BIC")
    score = new gum::learning::ScoreBIC(parser, prior);
  else if (score_type == "Log2Likelihood")
    score = new gum::learning::ScoreLog2Likelihood(parser, prior);
  else
    throw gum::NotImplementedYet("score type should be AIC or BIC or Log2Likelihood");

  score->useCache(false);
  return score;
}


/// create the database
gum::learning::DatabaseTable databaseFromCSV(const std::string& csv_filename,
                                             const bool has_weight) {
  // read the database from a csv file
  gum::learning::DBInitializerFromCSV initializer(csv_filename);

  const auto& var_names = initializer.variableNames();
  std::size_t nb_vars   = var_names.size();
  if (has_weight) nb_vars--;

  gum::learning::DBTranslatorSet                translator_set;
  gum::learning::DBTranslator4LabelizedVariable translator;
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
      auto& row = const_cast<gum::learning::DBRow<gum::learning::DBTranslatedValue>&>(dbrow);
      const double weight = std::stod(cont_translator.translateBack(row.row()[nb_vars]));
      row.weight() = weight;
    }
    database.eraseTranslators(nb_vars); // remove the weight column
  }

  return database;
}


/// get all the parents and save the results into a file
void saveParentsToFile(const std::string& csv_filename,
                       const std::string& output_filename,
                       std::size_t        max_nb_parents,
                       const bool         has_weight,
                       const std::string& score_type) {
  // create the parents finder
  auto database = databaseFromCSV(csv_filename, has_weight);
  auto score    = scoreFromDatabase(database, score_type);
  const gum::NodeProperty<int> partial_order;
  csv2bayes::ParentsFinder finder(database, *score, partial_order, false);

  // open the output file
  std::ofstream output_file(output_filename);

  // write the number of variables
  const auto nb_vars = database.nbVariables();
  output_file << nb_vars << "\n";

  // parse all the nodes
  csv2bayes::Subsets subsets;
  for (std::size_t node = 0; node < nb_vars; ++node) {
    // get the optimal parents set
    const auto parents = finder.parents(node, max_nb_parents);
    output_file << node << ' ' << parents.size() << "\n";

    // write the parents
    for (const auto& set: parents) {
      const auto parent_vect = subsets.gumIdVectFromSubSet(set.first);
      const std::size_t vect_size = parent_vect.size();
      output_file << set.second << ' ' << vect_size;
      for (std::size_t idx = 0; idx < vect_size; ++idx) {
        output_file << ' ' << parent_vect[idx];
      }
      output_file << "\n";
    }
  }

  // close the file
  output_file.close();
}


csv2bayes::Subsets::SubSet vect2set(const std::vector< int >& vect) {
  csv2bayes::Subsets subsets;
  csv2bayes::Subsets::SubSet set = 0;
  for (const auto x : vect) set |= subsets.subIdFromGumId(x);
  return set;
}


void usage(const std::string& msg) {
  std::cout << msg << std::endl;
  std::cout << "Usage: shapley csv_filename output_filename max_nb_parents score_type [has_weight=0/1]" << std::endl;
  exit(1);
}


int main(int argc, char **argv) {
  // parse the arguments
  if ((argc < 5) or (argc > 6)) usage("invalid number of arguments");

  // check that we use a valid score
  const std::string score_type{argv[4]};
  if ((score_type != "AIC") && (score_type != "Log2Likelihood") && (score_type != "BIC"))
    usage("score should be either AIC or BIC or Log2Likelihood");

  // get the value of the max parent parameter
  std::size_t max_parents;
  try {
    max_parents = (std::size_t) std::stoul(argv[3]);
  } catch (...) {
    usage("invalid max parents");
  }

  bool has_weight = false;
  if (argc == 6) {
    has_weight = bool(std::stoi(argv[5]));
  }

  saveParentsToFile(argv[1], argv[2], max_parents, has_weight, score_type);

  return 0;
}
