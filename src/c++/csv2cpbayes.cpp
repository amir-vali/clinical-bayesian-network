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
#include <agrum/tools/database/DBInitializerFromCSV.h>
#include <agrum/BN/learning/scores_and_tests/scoreAIC.h>
#include <agrum/BN/learning/scores_and_tests/scoreBIC.h>

#define GET_SCORE new gum::learning::ScoreAIC(parser, prior);

/// create the score
gum::learning::Score* scoreFromDatabase(gum::learning::DatabaseTable& database) {
  // create the parser
  gum::learning::DBRowGeneratorSet genset;
  gum::learning::DBRowGeneratorParser parser(database.handler(), genset);

  gum::learning::NoPrior prior(database);
  auto score = GET_SCORE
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
void saveParentsToFile(const std::string&            csv_filename,
                       const std::string&            output_filename,
                       std::size_t                   max_nb_parents,
                       const bool                    has_weight,
                       const gum::NodeProperty<int>& partial_order) {
  // create the parents finder
  auto database = databaseFromCSV(csv_filename, has_weight);
  auto score    = scoreFromDatabase(database);
  csv2bayes::ParentsFinder finder(database, *score, partial_order);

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


gum::NodeProperty<int> getPartialOrder(const std::string& str) {
  gum::NodeProperty<int> res;
  int reached_end = 0;
  std::string::size_type pipe_idx = str.find('|');
  if (pipe_idx == std::string::npos) reached_end = 1;
  std::string::size_type start = 0;
  int level = 0;

  while (reached_end != 2) {
    std::string same_level = str.substr(start, pipe_idx - start);
    std::stringstream stream(same_level);
    gum::NodeId node;
    while (stream >> node) {
      res.insert(node, level);
    }

    if (reached_end == 1)
      reached_end = 2;
    else {
      level++;
      start = pipe_idx + 1;
      pipe_idx = str.find('|', start);
      if (pipe_idx == std::string::npos) reached_end = 1;
    }
  }

  return res;
}

void usage(const std::string& msg) {
  std::cout << msg << std::endl;
  std::cout << "Usage: csv2bayes csv_filename output_filename max_nb_parents partial_order [has_weight=0/1]" << std::endl;
  exit(1);
}

int main(int argc, char **argv) {
  // parse the arguments
  if ((argc < 5) or (argc > 6)) usage("invalid number of arguments");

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

  const auto partial_order = getPartialOrder(argv[4]);

  saveParentsToFile(argv[1], argv[2], max_parents, has_weight, partial_order);

  return 0;
}
