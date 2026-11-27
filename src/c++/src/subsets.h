// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#ifndef CSV2CPBAYES_SUBSETS_H
#define CSV2CPBAYES_SUBSETS_H

#include <vector>
#include <utility>

#include <agrum/agrum.h>
#include <agrum/tools/core/hashTable.h>
#include <agrum/tools/core/bijection.h>
#include <agrum/tools/graphs/DAG.h>

#define DEFAULT_CACHE_SIZE 1000000

namespace csv2bayes {

  class Subsets {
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
    Subsets();
    Subsets(const Subsets&) = delete;
    Subsets(Subsets&&) = delete;
    ~Subsets() = default;
    Subsets& operator=(const Subsets&) = delete;
    Subsets& operator=(Subsets&&) = delete;


    /// =============================================================================
    /// @name Sets manipulations
    /// =============================================================================

    /// @{

    /// returns the number of sets of Size size whose last node is last_node
    std::size_t getNumberOfSets(const SubKey& size_last_node);

    /** @brief returns a vector containing the sets of Size size containing last_node
     *
     * The Set returned is actually a vector of uint64_t. Each uint64_t represents an
     * encoding with booleans of a set of gum::NodeId.
     */
    const SubSetSet& getSets(std::size_t size,
                             gum::NodeId last_node);

    /** @brief returns a vector containing the sets of Size size containing last_node
     * but not containing except_node
     *
     * The Set returned is actually a vector of uint64_t. Each uint64_t represents an
     * encoding with booleans of a set of gum::NodeId.
     */
    SubSetSet getSets(std::size_t size,
                      gum::NodeId last_node,
                      gum::NodeId except_node);

    /// returns the number of subsets of Size size of a given set
    std::size_t getNumberOfSubsetsOf(std::size_t size, const std::size_t size_superset) const;

    /// returns the subsets of Size size of a given set
    SubSetSet getSubsetsOf(std::size_t size, const SubSet& set);

    /// indicates if Set needle is included into Set haystack
    bool isSubSetIncluded(SubSet needle, SubSet haystack) const;

    /// @}

    /// =============================================================================
    /// @name Conversion Gum <-> Subsets
    /// =============================================================================

    /// @{

    /// returns the Subsets::Node corresponding to a given gum::NodeId
    SubId subIdFromGumId(GumId node_id) const;

    /// returns the gum::NodeId corresponding to a given Subsets::Node
    GumId gumIdFromSubId(SubId node_id) const;

    /// returns a gum::NodeSet from a Subsets::Set
    std::vector< GumId > gumIdVectFromSubSet(SubSet set) const;

    /// returns a Subsets::Set from a gum::NodeSet
    SubSet subSetFromGumIdVect(const std::vector< gum::NodeId >& vect) const;

    /// @}

    /// computes for each size, the set of subsets
    const std::vector< char >& _computesSubsets_(std::size_t size_subset,
                                                 std::size_t size_superset);


  private:
    /// store the set of sets that are of a given size and have a given last node
    gum::HashTable< SubKey, SubSetSet > _cache_;

    /// the number of sets that are of a given size and contain a given last node
    gum::HashTable< SubKey, std::size_t > _sizes_;

    /// a mapping Subsets::Node -> gum::NodeId
    gum::HashTable< SubId, GumId > _subId2gumId_;

    /// the subsets of a given size of a superset of another size
    gum::HashTable< std::pair< std::size_t, std::size_t >,
                    std::vector< char > > _size2subsets_;

    /// the empty set of nodes
    SubSetSet _empty_set_;

    /// the empty vector of chars
    std::vector< char > _empty_vector_;

  };

} // csv2bayes



// include the inline functions
#include <subsets_inl.h>

#endif //CSV2CPBAYES_SUBSETS_H
