// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#include <parentsFinder.h>

namespace csv2bayes {

  /// insert into a vector of set of sets that are undominated by the existing sets
  inline void ParentsFinder::_insertScore_(std::vector< std::pair< ParentsFinder::SubSet, double > >& vect,
                                           ParentsFinder::SubSet set,
                                           double score) const {
    if (_filter_dominated_) {
      // if we can find a set (iter.first) that belongs to vect such that iter.first is
      // included in set and its score is higher than or equal to 'score'. Then this set is
      // better than 'set' and 'set' cannot be optimal. So we should not add it to vect.
      for (auto iter = vect.begin(), end = vect.end(); iter < end; ++iter) {
        if ((score <= iter->second) && _subsets_.isSubSetIncluded(iter->first, set))
          return;
      }
    }
    else {
      // if vect already contains set, do not add it
      for (auto iter = vect.begin(), end = vect.end(); iter < end; ++iter) {
        if (iter->first == set)
          return;
      }
    }

    // here, the score seems better than what already exist
    vect.emplace_back(set, score);
  }

} // namespace csv2bayes
