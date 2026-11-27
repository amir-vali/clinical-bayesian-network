// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#include <subsets.h>

namespace csv2bayes {

  /// returns the Subsets::Node corresponding to a given gum::NodeId
  inline Subsets::SubId Subsets::subIdFromGumId(Subsets::GumId node_id) const {
    return SubId(1) << node_id;
  }

  /// returns the gum::NodeId corresponding to a given Subsets::Node
  inline Subsets::GumId Subsets::gumIdFromSubId(Subsets::SubId node_id) const {
    return _subId2gumId_[node_id];
  }

  /// returns a gum::NodeSet from a Subsets::Set
  inline std::vector< Subsets::GumId > Subsets::gumIdVectFromSubSet(Subsets::SubSet set) const {
    std::vector< gum::NodeId > res;
    for (Subsets::GumId id = 0; set != 0; set >>= 1, ++id ) {
      if (set % 2) res.push_back(id);
    }
    return res;
  }

  /// returns a Subsets::Set from a gum::NodeSet
  inline Subsets::SubSet Subsets::subSetFromGumIdVect(const std::vector< Subsets::GumId >& vect) const {
    SubSet res = 0;
    for (const auto id: vect) res |= subIdFromGumId(id);
    return res;
  }

  /// indicates if Set needle is included into Set haystack
  inline bool Subsets::isSubSetIncluded(Subsets::SubSet needle, Subsets::SubSet haystack) const {
    return (needle & haystack) == needle;
  }



} //namespace csv2bayes
