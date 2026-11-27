// Copyright (c) 2026 Christophe Gonzales
//
// This file is licensed under the MIT License.
// See the LICENSE file in the project root for details.
//
// SPDX-License-Identifier: MIT


#include <cstring>
#include <subsets.h>

namespace csv2bayes {

  /// constructor
  Subsets::Subsets() : _cache_(DEFAULT_CACHE_SIZE), _sizes_(DEFAULT_CACHE_SIZE) {
    // compute the uint64_t equivalent of a node
    SubId node = 1;
    for (unsigned long i = 0; i < sizeof(SubSet) * 8; ++i, node <<= 1) {
      _subId2gumId_.insert(node, gum::NodeId(i));
    }

    // store the subsets of sizes 1 from sets of size 1 to 5
    std::vector< char > sub(1, (char)0);
    sub.reserve(16);
    for (std::size_t i = 1; i <= 5; ++i) {
      _size2subsets_.insert({1,i}, sub);
      sub.push_back((char)i);
    }
  }


  /// returns the number of sets of Size size whose last node is last_node
  std::size_t Subsets::getNumberOfSets(const Subsets::SubKey& size_last_node) {
    // if the number is in the cache, use it
    if (_sizes_.exists(size_last_node))
      return _sizes_[size_last_node];

    const std::size_t size      = size_last_node.first;
    const gum::NodeId last_node = size_last_node.second;
    if (size == 1)
      return size;

    // the set with the smallest ids is {0, 1, ..., size-1}. Hence, if size-1 is strictly
    // greater than last_node, there is no set of Size size containing this node.
    if (size - 1 > last_node)
      return 0;

    // the number of sets is equal to the number of sets of Size (size-1) whose
    // last node (which is called last_id in the for loop below) is lower than last_node.
    // Clearly, the last element of such sets cannot be smaller than size-2
    std::size_t number = 0;
    SubKey new_size_last_node {size-1, last_node};
    for (gum::NodeId last_id = size-2; last_id < last_node; ++last_id) {
      new_size_last_node.second = last_id;
      number += getNumberOfSets(new_size_last_node);
    }

    _sizes_.insert(size_last_node, number);
    return number;
  }


  /// returns a vector containing the sets of Size size containing last_node
  const Subsets::SubSetSet& Subsets::getSets(std::size_t size,
                                             gum::NodeId last_node) {
    // if this is in the cache, use it
    SubKey size_last_node {size, last_node};
    if (_cache_.exists(size_last_node))
      return _cache_[size_last_node];

    // if the size is equal to 1, return the set itself
    if (size == 1) {
      const auto& elt = _cache_.insert(size_last_node, {subIdFromGumId(last_node)});
      return elt.second;
    }

    // the set with the smallest ids is {0, 1, ..., size-1}. Hence, if size-1 is strictly
    // greater than last_node, there is no set of size Size containing this node.
    if (size - 1 > last_node)
      return _empty_set_;

    // create the output vector
    const std::size_t nb_sets = getNumberOfSets(size_last_node);
    SubSetSet res(nb_sets);
    std::size_t res_idx = 0;
    const auto new_last_id = subIdFromGumId(last_node);

    // the number of sets is equal to the number of sets of Size (size-1) whose
    // last node (which is called last_id in the for loop below) is lower than last_node.
    // Clearly, the last element of such sets cannot be smaller than size-2
    const std::size_t new_size = size - 1;
    for (gum::NodeId new_last_node = size-2; new_last_node < last_node; ++new_last_node) {
      const auto& vect = getSets(new_size, new_last_node);
      const auto nb_sets = vect.size();
      for (std::size_t vect_idx = 0; vect_idx < nb_sets; ++vect_idx, ++res_idx) {
        res[res_idx] = vect[vect_idx] | new_last_id;
      }
    }

    const auto& elt = _cache_.insert(std::move(size_last_node), std::move(res));
    return elt.second;
  }


  /// returns a vector containing the sets of Size size containing last_node but not
  /// containing except_node
  Subsets::SubSetSet Subsets::getSets(std::size_t size,
                                      gum::NodeId last_node,
                                      gum::NodeId except_node) {
    const SubSetSet& sets = getSets(size, last_node);
    SubSetSet res;
    res.reserve(sets.size());
    SubId except_id = subIdFromGumId(except_node);

    for (auto set: sets) {
      if ((set & except_id) == 0) res.push_back(set);
    }

    return res;
  }


  /// returns the number of subsets of a given size in a set
  std::size_t Subsets::getNumberOfSubsetsOf(std::size_t size_subset,
                                            const std::size_t size_superset) const {
    if (size_subset > size_superset) return 0;

    std::size_t n   = size_superset;
    std::size_t k   = size_subset;
    std::size_t n_k = size_superset - size_subset;
    if (n_k < k) { std::swap(k,n_k); }

    std::size_t fact = 1;
    for (std::size_t x = 2; x <= k; ++x) fact *= x;
    const auto fact_k = fact;
    for (std::size_t x = k+1; x <= n_k; ++x) fact *= x;
    const auto fact_n_k = fact;
    for (std::size_t x = n_k + 1; x <= n; ++x) fact *= x;
    const auto fact_n = fact;

    return fact_n / (fact_k * fact_n_k);
  }


  /// computes for each size, the set of subsets
  const std::vector< char >& Subsets::_computesSubsets_(std::size_t size_subset,
                                                        std::size_t size_superset) {
    // check if this is already in the cache
    std::pair<std::size_t, std::size_t> key{size_subset, size_superset};
    if (_size2subsets_.exists(key)) return _size2subsets_[key];

    if ((size_subset == 1) || (size_subset == size_superset)) {
      std::vector<char> sub(size_superset);
      for (std::size_t i = 0; i < size_superset; ++i) sub[i] = (char) i;
      const auto& elt = _size2subsets_.insert({size_subset, size_superset}, std::move(sub));
      return elt.second;
    }

    if (size_subset > size_superset) return _empty_vector_;

    // the output is either the subsets of size_superset-1 that have Size size_subset,
    // or the subsets of size_superset-1 that have Size size_subset-1 but to which
    // we add a last element equal to size_superset-1
    const std::size_t size_subset1 = size_subset - 1;
    const std::size_t size_superset1 = size_superset - 1;
    const auto& set0 = _computesSubsets_(size_subset, size_superset - 1);
    const auto& set1 = _computesSubsets_(size_subset - 1, size_superset - 1);
    const std::size_t nb_set1 = set1.size() / size_subset1;

    const std::size_t size_res = set0.size() + nb_set1 * size_subset;
    std::vector<char> res(size_res);
    char* res_data = res.data();

    // copy set0 into res
    std::memcpy(res_data, set0.data(), set0.size());
    res_data += set0.size();

    // now, copy set1 into res
    const char* set1_data = set1.data();
    for (std::size_t idx = 0; idx < nb_set1; ++idx) {
      std::memcpy(res_data, set1_data, size_subset1);
      set1_data += size_subset1;
      res_data  += size_subset1;
      *res_data = size_superset1;
      ++res_data;
    }

    const auto& elt = _size2subsets_.insert({size_subset, size_superset}, std::move(res));
    return elt.second;
  }


  /// returns the subsets of Size x of a given set
  Subsets::SubSetSet Subsets::getSubsetsOf(std::size_t subset_size, const Subsets::SubSet& set) {
    // get the gum nodes of the set
    const auto node_vect = gumIdVectFromSubSet(set);
    const std::size_t set_size = node_vect.size();

    if (subset_size == 1) {
      SubSetSet res(set_size);
      for (std::size_t i = 0; i < set_size; ++i)
        res[i] = subIdFromGumId(node_vect[i]);
      return res;
    }
    if (subset_size == set_size) return {set};
    if ((subset_size > set_size) || (subset_size == 0)) return _empty_set_;

    // get the subsets of {0,1,...,set_size-1} as a vector of char
    const auto subsets = _computesSubsets_(subset_size, set_size);
    const std::size_t nb_subsets = subsets.size() / subset_size;
    SubSetSet res(nb_subsets);

    // generate all the subsets of set (instead of those of {0,1,...,set_size-1}
    for (std::size_t nset = 0, idx = 0; nset < nb_subsets; ++nset) {
      SubSet new_set = 0;
      for (std::size_t size = 0; size < subset_size; ++size, ++idx) {
        new_set |= subIdFromGumId(node_vect[subsets[idx]]);
      }
      res[nset] = new_set;
    }

    return res;
  }
  
} // namespace csv2bayes
