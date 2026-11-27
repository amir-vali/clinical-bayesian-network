// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#ifndef CSV2CPBAYES_PARENTSFINDER_H
#define CSV2CPBAYES_PARENTSFINDER_H

#include <vector>
#include <utility>

#include <agrum/agrum.h>
#include <agrum/tools/database/databaseTable.h>
#include <agrum/tools/database/DBTranslator4LabelizedVariable.h>
#include <agrum/tools/database/DBTranslatorSet.h>
#include <agrum/BN/learning/priors/smoothingPrior.h>
#include <agrum/BN/learning/scores_and_tests/score.h>

#include <subsets.h>

namespace csv2bayes {

  class ParentsFinder {
  public:
    using GumId     = gum::NodeId;  // a node in aGrUM
    using GumSet    = gum::NodeSet; // a set of nodes in aGrUM
    using SubId     = uint64_t;     // a node in Subset
    using SubSet    = uint64_t;     // a set of nodes in Subsets
    using SubSetSet = std::vector< SubSet >; // a set of sets of nodes in Subsets
    using SubKey    = std::pair< std::size_t, GumId >;

    /// =============================================================================
    /// @name constructors / destructors
    /// =============================================================================

    /// @{

    ParentsFinder(gum::learning::DatabaseTable& database,
                  gum::learning::Score&         score,
                  const gum::NodeProperty<int>& partial_order,
                  const bool                    filter_dominated = true);
    ParentsFinder(const ParentsFinder&) = delete;
    ParentsFinder(ParentsFinder&&) = delete;
    ~ParentsFinder() = default;
    ParentsFinder& operator=(const ParentsFinder&) = delete;
    ParentsFinder& operator=(ParentsFinder&&) = delete;

    /// @}

    /// =============================================================================
    /// @name accessors
    /// =============================================================================

    /// @{

    /// computes the set of optimal parents
    std::vector< std::pair< SubSet, double > > parents(gum::NodeId node,
                                                       std::size_t max_parents);

    /// @}

  private:
    Subsets _subsets_;

    gum::learning::DatabaseTable& _database_;

    gum::learning::Score& _score_;

    const gum::NodeProperty<int>& _partial_order_;

    const bool _filter_dominated_;

    /// insert into a vector of sets set that are undominated by the existing sets
    /** @warning if _filter_undominated_ is true, then only undominated sets are added
     * to the set of score, else all sets are added, i.e., they are all considered as
     * undominated */
    void _insertScore_(std::vector< std::pair< SubSet, double > >& vect,
                       SubSet set,
                       double score) const;

    /** @brief purge the vector of undominated sets
     *
     * The way the undominated set has been constructed. It may still contain dominated
     * sets: those that are dominated by sets inserted after them */
     void _purgeScores_(std::vector< std::pair< SubSet, double > >& vect) const;

    /** @brief returns a Boolean indicating whether a set of parents has indices greater
     * than or equal to that of node in the partial ordering
     */
    bool _isPartialOrderOK_(gum::NodeId node,
                            const std::vector< GumId >& parents);

 };

} // namespace csv2bayes

// always include the inline functions
#include <pathFinder_inl.h>

#endif //CSV2CPBAYES_PARENTSFINDER_H
