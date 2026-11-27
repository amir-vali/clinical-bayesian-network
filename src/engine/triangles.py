# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Triangle and latent-structure utilities used by graph helpers.

"""

from itertools import permutations


# Finding the list of triangles in BN
# For each node in bn, this function finds the set of children (c), and for each child in this set,
# finds the set of parents (p) if c & p have common nodes, then these three nodes create a triangle and,
# the function will add this triple to the list of triangles
def find_triangles(bn):
    """Enumerate triangular structures in the Bayesian-network graph."""
    nodes = bn.nodes()
    triangles = []
    for node in nodes:
        children = bn.children(node)
        for child in children:
            parents = bn.parents(child)
            # check if c & p have any common nodes and for each common, create a triangle
            if children & parents:
                commons = children & parents
                for common in commons:
                    triple = {node, child}
                    triple.add(common)
                    if triple not in triangles:
                        triangles.append(triple)
    return triangles


# Creating a list of arcs with labels representing the number of triangles the arcs are involved in.
# Each member of this list is a tuple: [arc, label], and the arc is the tuple: [tail, head]
# To create the returning list: first add a new element for each arc in the bn with 0 as the initial label
# Then for each triangle, increase the label of its 3 sides (arcs) by 1.
def labeled_arcs(bn):
    triangles = find_triangles(bn)
    arcs = list(bn.arcs())
    arcs.sort()
    arcs_labels = []
    for i in range(len(arcs)):
        arcs_labels.append([arcs[i], 0])
    for triangle in triangles:
        for pair in permutations(list(triangle), 2):
            if pair in arcs:
                arcs_labels[arcs.index(pair)][1] += 1
    return arcs_labels


# Sorting the triples of nodes (of a triangle) in the desired order (top, bottom, middle)
# For given 3 nodes, this function first checks if they are among the triangles.
# Then it checks different combinations of pairs created by these 3 nodes in the arcs set, to find their correct order
def ordered_triple(node_id1, node_id2, node_id3, bn, triangles):
    """Return the appropriate ordering for a candidate triangle."""
    arcs = bn.arcs()
    # check if the triple create a triangle
    if {node_id1, node_id2, node_id3} not in triangles:
        print(f'{node_id1, node_id2, node_id3} is not a triangle.')
    # finding top, bottom and middle nodes among the triple
    elif (node_id1, node_id2) in arcs:
        if (node_id3, node_id2) in arcs:
            if (node_id1, node_id3) in arcs:
                top = node_id1
                bottom = node_id2
                middle = node_id3
            else:
                top = node_id3
                bottom = node_id2
                middle = node_id1
        else:
            top = node_id1
            bottom = node_id3
            middle = node_id2
    else:
        if (node_id3, node_id1) in arcs:
            if (node_id2, node_id3) in arcs:
                top = node_id2
                bottom = node_id1
                middle = node_id3
            else:
                top = node_id3
                bottom = node_id1
                middle = node_id2
        else:
            top = node_id2
            bottom = node_id3
            middle = node_id1
    return top, bottom, middle


# Finding the list of triangles which has no unexamined triangle in higher topological order
# This function checks the labels of the ancestor arcs of the triangle, if the labels are 0, then the triangle
# will be added to the list of top triangles.
def top_triangles(bn, triangles, arcs, arcs_labeled, max_node_id):
    top_triangle = []
    # check triangles one by one to see if they are on top or not
    for triangle in triangles:
        # find the arcs of the triangle
        triangle = list(triangle)
        triangle.sort()
        # arcs = list(bn.arcs())
        # arcs.sort()
        arcs_triangle = set()
        for pair in permutations(triangle, 2):
            if pair in arcs:
                arcs_triangle.add(pair)
        arcs_triangle_l = list(arcs_triangle)
        # find the order of the nodes in the triangle
        top, bottom, middle = ordered_triple(triangle[0], triangle[1], triangle[2], bn, triangles)
        # temporary list for the ancestors to check (initiate with the parents of the middle node of the triangle)
        temp = list(bn.parents(middle))
        temp.sort()
        # residual list for saving the ancestors list
        res = []
        # residual list of arcs created by ancestors
        res_arcs = set()
        # check = 1 : the triangle is a top triangle unless it is changed to 0
        check = 1
        # add the first ancestral arcs of the middle node by its incoming arcs
        for t in temp:
            res_arcs.add((t, middle))
        # go forward through the ancestral arcs to see if any of them belongs to any other triangle
        # if yes we disregard that triangle, if not we will add that to the top list
        while temp:
            current = temp[0]
            temp.remove(current)
            res.extend([current])
            for parent in bn.parents(current):
                # just consider the observable variables (not latent) in the parents set.
                # (latent IDs are greater than max_node_id)
                if parent <= max_node_id:
                    new_arc = (parent, current)
                    if (arcs_labeled[arcs.index(new_arc)][1] == 0) or (new_arc in arcs_triangle):
                        res_arcs.add(new_arc)
                        if parent not in temp and parent not in res:
                            temp.extend([parent])
                    else:
                        check = 0
                        break
            if check == 0:
                break
        if check == 1:
            if ((arcs_labeled[arcs.index(arcs_triangle_l[0])][1] != 0)
                    and (arcs_labeled[arcs.index(arcs_triangle_l[1])][1] != 0)
                    and (arcs_labeled[arcs.index(arcs_triangle_l[2])][1] != 0)):
                top_triangle.append(triangle)
    return top_triangle


# check if a triangle including the latent variables is created
def latent_triangle(triangles, latents):
    check = []
    for pair in latents:
        c = 0
        for triangle in triangles:
            if pair[0] in triangle and pair[1] in triangle:
                c = 1
                break
        if c == 1:
            check.append(1)
        else:
            check.append(0)
    return check

# check if a specific triangle include the correct pair
def latent_single_triangle(pairs, triangle, latents, latent_indices):
    latent_index = 0
    for latent_pair in latents:
        latent_pair_reversed = list(latent_pair).copy()
        latent_pair_reversed.reverse()
        latent_pair_reversed = tuple(latent_pair_reversed)
        if latent_pair[0] in triangle and latent_pair[1] in triangle:
            if len(pairs) > 1:
                latent_indices[latent_index] = 1
            elif pairs[0] != latent_pair and pairs[0] != latent_pair_reversed:
                latent_indices[latent_index] = 1
        latent_index += 1
