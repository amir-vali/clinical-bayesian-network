// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#include <parentsFinder.h>
#include <algorithm>
#include <ranges>

namespace csv2bayes {

  /// default constructor
  ParentsFinder::ParentsFinder(gum::learning::DatabaseTable& database,
                               gum::learning::Score&         score,
                               const gum::NodeProperty<int>& partial_order,
                               const bool                    filter_dominated) :
  _database_(database), _score_(score), _partial_order_(partial_order),
  _filter_dominated_(filter_dominated) {}


  /// purge the vector of undominated sets
  void ParentsFinder::_purgeScores_(std::vector< std::pair< ParentsFinder::SubSet, double > >& vect) const {
    std::vector<std::size_t> dominated_idx;
    dominated_idx.reserve(1024);
    const std::size_t size = vect.size();
    for (std::size_t i = 0; i < size; ++i) {
      const auto set = vect[i].first;
      const double score = vect[i].second;

      // check if there is a set inserted later on that is included in 'set' and
      // whose score is better. In this case, we should remove set
      for (std::size_t idx = i + 1; idx < size; ++idx) {
        if ((score <= vect[idx].second) && _subsets_.isSubSetIncluded(vect[idx].first, set)) {
          dominated_idx.push_back(i);
          break;
        }
      }
    }

    // remove all the sets whose indices are in dominated_set
    std::size_t last_idx = size - 1;
    for (unsigned long idx : std::ranges::reverse_view(dominated_idx)) {
      std::swap(vect[idx], vect[last_idx]);
      vect.pop_back();
      --last_idx;
    }
  }


  /// returns a Boolean indicating whether a set of parents has indices greater than
  /// or equal to that of node in the partial ordering
  bool ParentsFinder::_isPartialOrderOK_(gum::NodeId node,
                                         const std::vector< GumId >& parents) {
    int node_idx;
    try {
      node_idx = _partial_order_[node];
    } catch(gum::NotFound&) {
      return true;
    }

    for (const auto par: parents) {
      try {
        auto par_idx = _partial_order_[par];
        if (par_idx > node_idx)
          return false;
      } catch (gum::NotFound&) {}
    }

    return true;
  }


  /// computes the set of optimal parents
  std::vector< std::pair< ParentsFinder::SubSet, double > >
      ParentsFinder::parents(gum::NodeId node,
                             std::size_t max_size) {

    // create the vector that will contain the results
    std::vector< std::pair< ParentsFinder::SubSet, double > > res;
    res.reserve(256);

    gum::HashTable< SubSet, double > scores_computed;
    scores_computed.resize(16384);

    // get the id of the last possible parent column
    gum::NodeId db_last_node = _database_.nbVariables() - 1;
    if (db_last_node == node) --db_last_node;

    // parse all the subsets of Size max_size
    for (std::size_t last_node = max_size-1; last_node <= db_last_node; ++last_node) {
      // do not take into account the sets that end with last node if this one is
      // equal to node: this case has already been examined or will be examined later
      // for another value of last_node
      if (last_node != node) {
        // here we get all the sets of size max_size whose last node is last_node
        const auto max_sets = _subsets_.getSets(max_size, last_node, node);
        for (const auto max_set: max_sets) {
          // first, compute the score of max_set. This will enable to recompute
          // the scores of the subset without having to read the dataset again
          const auto max_parents = _subsets_.gumIdVectFromSubSet(max_set);
          double max_score = _score_.score(node, max_parents);

          // compute the score without parents
          _insertScore_(res, 0, _score_.score(node));

          // insert all the nonempty subsets of max_set
          for (std::size_t size = 1; size < max_size; ++size) {
            const auto subsets = _subsets_.getSubsetsOf(size, max_set);
            for (auto subset: subsets) {
              if (!scores_computed.exists(subset)) {
                const auto parents = _subsets_.gumIdVectFromSubSet(subset);
                if (_isPartialOrderOK_(node, parents)) {
                  double score = _score_.score(node, parents);
                  _insertScore_(res, subset, score);
                  scores_computed.insert(subset, score);
                }
              }
            }
          }

          // finally, insert the max score
          if (_isPartialOrderOK_(node, max_parents)) {
            _insertScore_(res, max_set, max_score);
            scores_computed.insert(max_set, max_score);
          }
        }
      }
    }

    return res;
  }

} // namespace csv2bayes
