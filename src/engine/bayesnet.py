# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Bayesian-network helpers used by mixed.py.

"""

import os
import random
from itertools import combinations

import numpy as np
import pyAgrum as gum
import triangles as tri


def graph_creator():
    # create a graph without latent variables
    bn = gum.fastBN("X0;X1;X2;X3;X4;X5;X6;X7;X8;X9;X10;X11;X12;X13;X14;X15;X16;X17;X18;"
                    "X3->X11;X4->X2->X0<-X1<-X3<-X5<-X7<-X8->X6->X4;X5;X1->X2->X17->X16->X18<-X0;"
                    "X2->X15;X16->X13<-X14<-X15;X14->X12<-X13;X12<-X11;X10<-X9<-X8;X7->X9")
    return bn


# Add some new variables to the graph and consider them as the latent variables
def add_latents(bn, latent_counts, dif_values, max_nb_parents=2):
    child_nodes = []
    latent_positions = []
    latent_nodes = []
    # create a copy of bn0
    bn0 = gum.BayesNet(bn)

    # check which nodes have no parents
    for n_id in range(bn0.size()):
        nb_parents = len(bn0.parents(n_id))
        if 0 < nb_parents <= max_nb_parents:
            child_nodes.append(n_id)
    nb_child_nodes = len(child_nodes) - 1

    if len(child_nodes) > 2 * latent_counts:  # don't want variables to have multiple latent vars
        for i in range(latent_counts):
            latent_id = bn0.add("L{}".format(i + 1), dif_values)
            finding_nodes = 1
            while finding_nodes == 1:
                idx1 = random.randint(0, nb_child_nodes)
                idx2 = random.randint(0, nb_child_nodes)
                node1 = child_nodes[idx1]
                node2 = child_nodes[idx2]
                if node2 != node1 and \
                        node2 not in bn0.parents(node1) and node1 not in bn0.parents(node2) and \
                        bn0.parents(node1) & bn0.parents(node2) == set():
                    del child_nodes[max(idx1, idx2)]
                    del child_nodes[min(idx1, idx2)]
                    nb_child_nodes -= 2

                    bn0.addArc(latent_id, node1)
                    bn0.addArc(latent_id, node2)
                    latent_pair = [node1, node2]
                    latent_pair.sort()
                    latent_positions.append((latent_pair[0], latent_pair[1]))
                    latent_nodes.append(node1)
                    latent_nodes.append(node2)
                    latent_nodes.sort()
                    real_count = len(latent_positions)
                    finding_nodes = 0
    else:
        raise Exception("impossible to add latent variables")

    return bn0, latent_nodes, latent_positions


# find the latent positions using the graph which include them
def real_finder(full_bn, max_node_id, max_latent_id):
    real_positions = []
    real_nodes = set()
    for i in range(max_node_id + 1, max_latent_id + 1):
        pair = tuple(sorted(full_bn.children(i)))
        real_positions.append(pair)
        real_nodes.add(pair[0])
        real_nodes.add(pair[1])
    real_nodes = list(real_nodes)
    real_nodes.sort()
    return real_nodes, real_positions


# Generate CPT randomly
def generate_random_CPT(bn):
    for node in bn.nodes():
        var = bn.variable(node).name()
        cpt_node = bn.cpt(var)
        cpt_list = [random.random() for i in range(cpt_node.domainSize())]
        cpt_node.fillWith(cpt_list)
        cpt_node.normalizeAsCPT()


def randomLatentNode(bn, node):
    var = bn.variable(node)
    node_size = var.domainSize()
    new_cpt = [1.0 / node_size] * node_size
    cpt = bn.cpt(node)
    cpt.fillWith(new_cpt)
    cpt.normalizeAsCPT()


def randomLatentChild(bn, node):
    var = bn.variable(node)
    node_size = var.domainSize()
    cpt = bn.cpt(node)
    cpt_size = cpt.domainSize()
    qi = int(cpt_size / node_size)

    # basic dirichlet assignment to all the cells in the CPT
    new_cpt = []
    for i in range(qi):
        new_cpt.extend(np.random.dirichlet([4] * node_size).tolist())

    # create peaks to avoid the central-limit theorem
    p_peaks = np.random.dirichlet([1] * node_size)
    p_peaks /= np.sum(p_peaks)  # distribution of the peaks among node's values
    nb_peaks = np.array([int(x * qi) for x in p_peaks])
    remainder = qi - np.sum(nb_peaks)
    for i in range(remainder):
        nb_peaks[random.randint(0, node_size - 1)] += 1
    peaks = []
    for i in range(node_size):
        peaks.extend([i] * nb_peaks[i])
    np.random.shuffle(peaks)

    # add the peaks to the CPT to avoid the central-limit theorem
    for i in range(qi):
        j = i * node_size + peaks[i]
        new_cpt[j] += random.uniform(5, 10)
    cpt.fillWith(new_cpt)
    cpt.normalizeAsCPT()


def randomLatentCPTs(bn, smallest_latent_id):
    dag = bn.dag()
    for latent_node in range(smallest_latent_id, bn.size()):
        randomLatentNode(bn, latent_node)
        for child in dag.children(latent_node):
            randomLatentChild(bn, child)


# Create a BN (BNLearner: GHC, NoPrior, ScoreBDeU), calculate the triangles in the bn, and return them with the
# Learner (to calculate the minSep and Scores)
def bn_creator(filename):
    learner = gum.BNLearner(filename)
    learner.useGreedyHillClimbing()
    learner.useNoPrior()
    learner.useScoreBDeu()
    learner.useSmoothingPrior(0.5)
    bn = learner.learnBN()
    triangles = tri.find_triangles(bn)
    return learner, bn, triangles


def bn_creator_extendedGHC_noOrder(filename):
    learner = gum.BNLearner(filename)
    learner.useExtendedGreedyHillClimbing()
    learner.useNoPrior()
    learner.useScorefNML()
    # learner.useScoreLog2Likelihood()
    learner.useSmoothingPrior(0.5)
    bn = learner.learnBN()
    triangles = tri.find_triangles(bn)
    return learner, bn, triangles


def cpbayes_bn_preparation(filename_dag, filename_obervable):
    f = open(filename_dag, "r")
    cpbayes_dag = f.read()
    bn = gum.fastBN(f'{cpbayes_dag}')
    triangles = tri.find_triangles(bn)
    learner = gum.BNLearner(filename_obervable)
    learner.useNoPrior()
    learner.useSmoothingPrior(0.5)
    return learner, bn, triangles


# Learn the BN from the csv file by MIIC
def learn_miic(filename):
    learner = gum.BNLearner(filename)
    learner.useMIIC()
    bn = learner.learnBN()
    return learner, bn


# Checking the possible collision of 3 nodes (tail1 -> head <- tail2)
def is_collider(head_id, tail_id1, tail_id2, bn):
    arcs = bn.arcs()
    # if the tails have the same ID then it can not be a collider
    if tail_id1 == tail_id2:
        return False
    # checking presence of tail1->head<-tail2 in BN
    elif (tail_id1, head_id) in arcs:
        if (tail_id2, head_id) in arcs:
            return True
        else:
            return False
    else:
        return False


# Finding all the reachable nodes from a node X on a path which all
# non-colliders are not in Z (observables) and restricted to nodes in A (ancestors)
def reachable(node_id, bn, ancestors, observables):
    # find all the neighbours of the node X (node_id)
    parents_id = list(bn.parents(node_id))
    parents_id.sort()
    children_id = list(bn.children(node_id))
    children_id.sort()
    neighbours_id = sorted(parents_id + children_id)
    # initiate Q with the pairs (=edges, not necessarily the arcs) created with all the neighbours = (neighbour, X)
    q_pairs = []
    for neighbour in neighbours_id:
        q_pairs.append([neighbour, node_id])
    # P will save defined Q and add to it recently checked edges in each while loop
    p_pairs = q_pairs.copy()
    # find all reachable nodes from X by checking each (neighbour, X) pair in Q until Q = empty
    while q_pairs:
        # in each iteration consider the first pair (precedent, current) in Q
        current = q_pairs[0][1]
        precedent = q_pairs[0][0]
        del q_pairs[0]
        # find all the neighbours (subsequents) of the current node
        # then check if subsequent is in the ancestors set
        # then check if precedent-current-subsequent can pass or not
        # if current node is (un)observable then it needs a (non-)collider to pass otherwise it won't pass
        parents = bn.parents(current)
        children = bn.children(current)
        if parents != set():
            for subsequent in parents:
                if [current, subsequent] not in p_pairs:
                    if subsequent in ancestors:
                        if current in observables:
                            if is_collider(current, precedent, subsequent, bn):
                                q_pairs.append([current, subsequent])
                                p_pairs.append([current, subsequent])
                        else:
                            if not is_collider(current, precedent, subsequent, bn):
                                q_pairs.append([current, subsequent])
                                p_pairs.append([current, subsequent])
        # if subsequent is a child (current -> subsequent) it cannot create a collider, so it doesn't need to check
        if children != set():
            for subsequent in children:
                if [current, subsequent] not in p_pairs:
                    if subsequent in ancestors:
                        if current not in observables:
                            q_pairs.append([current, subsequent])
                            p_pairs.append([current, subsequent])
    # W (reachable_nodes) = every second members of pairs in P (which are subsequents that are reachable from X)
    reachable_nodes = []
    for pair in p_pairs:
        if pair[1] not in reachable_nodes:
            reachable_nodes.append(pair[1])
    if node_id in reachable_nodes:
        reachable_nodes.remove(node_id)
    return set(reachable_nodes)


# Find the minimal separating set of a triangle in bn
def min_sep(node_id1, node_id2, node_id3, bn, triangles, max_node_id):
    top, bottom, middle = tri.ordered_triple(node_id1, node_id2, node_id3, bn, triangles)
    # Find ancestors set for X & Y &  A = An(X ∪ Y)
    x = top
    y = bottom
    an_x = bn.ancestors(x)
    an_y = bn.ancestors(y)
    ans = an_x.union(an_y)
    # R = Set of observable nodes
    nodes_size = len(bn.nodes())
    r_obs = {i for i in range(nodes_size)}
    # r = third node of triangle (which is considered as unobservable)
    r = middle
    r_obs = r_obs.difference({r})
    # A = (A \ (X ∪ Y))
    xuy = {x}.union({y})
    ans = ans.difference(xuy)
    # Choose a separator Z0 = R ∩ (A \ (X ∪ Y))
    z0 = r_obs.intersection(ans)
    # Calculate X* using separator Z0
    x_star = reachable(x, bn, ans, z0)
    # Zx = Z0 ∩ X*
    z_x = z0.intersection(x_star)
    # Calculate Y* using separator Zx
    y_star = reachable(y, bn, ans, z_x)
    # Z = Zx ∩ Y*
    z = z_x.intersection(y_star)
    z_list = list(z)
    for k in z_list:
        if k > max_node_id:
            z.remove(k)
    return z


# Find the minimal separating set of any triple
def min_sep_tp(node_id1, node_id2, node_id3, bn, max_node_id):
    tp = bn.topologicalOrder()
    [top, middle, bottom] = sorted([node_id1, node_id2, node_id3], key=tp.index)
    # Find ancestors set for X & Y &  A = An(X ∪ Y)
    x = top
    y = bottom
    an_x = bn.ancestors(x)
    an_y = bn.ancestors(y)
    ans = an_x.union(an_y)
    # R = Set of observable nodes
    nodes_size = len(bn.nodes())
    r_obs = {i for i in range(max_node_id)}
    # r = third node of triangle (which is considered as unobservable)
    r = middle
    r_obs = r_obs.difference({r})
    # A = (A \ (X ∪ Y))
    xuy = {x}.union({y})
    ans = ans.difference(xuy)
    # Choose a separator Z0 = R ∩ (A \ (X ∪ Y))
    z0 = r_obs.intersection(ans)
    # Calculate X* using separator Z0
    x_star = reachable(x, bn, ans, z0)
    # Zx = Z0 ∩ X*
    z_x = z0.intersection(x_star)
    # Calculate Y* using separator Zx
    y_star = reachable(y, bn, ans, z_x)
    # Z = Zx ∩ Y*
    z = z_x.intersection(y_star)
    z_list = list(z)
    for k in z_list:
        if k > max_node_id:
            z.remove(k)
    return z


# Find the minimal separating set of a triangle in bn
def min_sep_2nodes(node_id1, node_id2, node_id3, bn, max_node_id):
    # Find ancestors set for X & Y &  A = An(X ∪ Y)
    x = node_id1
    y = node_id2
    an_x = bn.ancestors(x)
    an_y = bn.ancestors(y)
    ans = an_x.union(an_y)
    # R = Set of observable nodes
    nodes_size = len(bn.nodes())
    r_obs = {i for i in range(max_node_id)}
    # r = third node of triangle (which is considered as unobservable)
    r = node_id3
    r_obs = r_obs.difference({r})
    # A = (A \ (X ∪ Y))
    xuy = {x}.union({y})
    ans = ans.difference(xuy)
    # Choose a separator Z0 = R ∩ (A \ (X ∪ Y))
    z0 = r_obs.intersection(ans)
    # Calculate X* using separator Z0
    x_star = reachable(x, bn, ans, z0)
    # Zx = Z0 ∩ X*
    z_x = z0.intersection(x_star)
    # Calculate Y* using separator Zx
    y_star = reachable(y, bn, ans, z_x)
    # Z = Zx ∩ Y*
    z = z_x.intersection(y_star)
    z_list = list(z)
    for k in z_list:
        if k > max_node_id:
            z.remove(k)
    return z


# find the edges that may be removable from the triangle because of the
# presence of a latent variable in other edges, and return them as a list of pairs
def pair_finder(node_id1, node_id2, node_id3, learner, bn, triangles, chi2_threshold, log_threshold, max_node_id, chi2):
    """Evaluate candidate triangle pairs using the legacy BN scoring tests."""
    # find the conditioning set (minimal d-sep) of the triangle
    condition = list(min_sep(node_id1, node_id2, node_id3, bn, triangles, max_node_id))
    # convert the condition set to the acceptable form for the score calculator
    if condition:
        nodes2add = []
        for node in condition:
            if node <= max_node_id:
                nodes2add.append(bn.variable(node).name())
        condition = nodes2add
    if chi2:
        # calculate the chi2(node1, node2 | condition)
        score12 = learner.chi2(bn.variable(node_id1).name(), bn.variable(node_id2).name(), condition)
        # calculate the chi2(node2, node3 | condition)
        score23 = learner.chi2(bn.variable(node_id2).name(), bn.variable(node_id3).name(), condition)
        # calculate the chi2(node3, node1 | condition)
        score31 = learner.chi2(bn.variable(node_id3).name(), bn.variable(node_id1).name(), condition)
        # find the edges that may be removable from the triangle because of the
        # presence of a latent variable in other edges, and add them into the pairs list
        pairs = []
        if score12[1] > chi2_threshold:
            pairs.append((node_id1, node_id2))

        if score23[1] > chi2_threshold:
            pairs.append((node_id2, node_id3))

        if score31[1] > chi2_threshold:
            pairs.append((node_id3, node_id1))
    else:
        # calculate the score1 = score(node1) & score12 = score(node1|node2)
        score1 = learner.score(bn.variable(node_id1).name(), condition)
        condition.append(bn.variable(node_id2).name())
        score12 = learner.score(bn.variable(node_id1).name(), condition)
        condition.remove(bn.variable(node_id2).name())

        # calculate the score2 = score(node2) & score23 = score(node2|node3)
        score2 = learner.score(bn.variable(node_id2).name(), condition)
        condition.append(bn.variable(node_id3).name())
        score23 = learner.score(bn.variable(node_id2).name(), condition)
        condition.remove(bn.variable(node_id3).name())

        # calculate the score3 = score(node3) & score31 = score(node3|node1)
        score3 = learner.score(bn.variable(node_id3).name(), condition)
        condition.append(bn.variable(node_id1).name())
        score31 = learner.score(bn.variable(node_id3).name(), condition)

        # find the edges that may be removable from the triangle because of the
        # presence of a latent variable in other edges, and add them into the pairs list
        pairs = []
        dif1 = abs(score1 - score12)
        if dif1 < log_threshold:
            pairs.append((node_id1, node_id2))
        dif2 = abs(score2 - score23)
        if dif2 < log_threshold:
            pairs.append((node_id2, node_id3))
        dif3 = abs(score3 - score31)
        if dif3 < log_threshold:
            pairs.append((node_id3, node_id1))
    return pairs


# modified pair function for using the graphs of CPBayes
def pair_finder_c(node_id1, node_id2, node_id3, learner, bn, columns,
                  triangles, chi2_threshold, log_threshold, max_node_id, chi2):
    # find the conditioning set (minimal d-sep) of the triangle
    condition = list(min_sep(node_id1, node_id2, node_id3, bn, triangles, max_node_id))
    # convert the condition set to the acceptable form for the score calculator
    if condition:
        nodes2add = []
        for node in condition:
            if node <= max_node_id:
                nodes2add.append(columns[node])
        condition = nodes2add
    if chi2:
        # calculate the chi2(node1, node2 | condition)
        score12 = learner.chi2(columns[node_id1], columns[node_id2], condition)
        # calculate the chi2(node2, node3 | condition)
        score23 = learner.chi2(columns[node_id2], columns[node_id3], condition)
        # calculate the chi2(node3, node1 | condition)
        score31 = learner.chi2(columns[node_id3], columns[node_id1], condition)
        # find the edges that may be removable from the triangle because of the
        # presence of a latent variable in other edges, and add them into the pairs list
        pairs = []
        if score12[1] > chi2_threshold:
            pairs.append((node_id1, node_id2))

        if score23[1] > chi2_threshold:
            pairs.append((node_id2, node_id3))

        if score31[1] > chi2_threshold:
            pairs.append((node_id3, node_id1))
    else:
        # calculate the score1 = score(node1) & score12 = score(node1|node2)
        score1 = learner.score(columns[node_id1], condition)
        condition.append(columns[node_id2])
        score12 = learner.score(columns[node_id1], condition)
        condition.remove(columns[node_id2])

        # calculate the score2 = score(node2) & score23 = score(node2|node3)
        score2 = learner.score(columns[node_id2], condition)
        condition.append(columns[node_id3])
        score23 = learner.score(columns[node_id2], condition)
        condition.remove(columns[node_id3])

        # calculate the score3 = score(node3) & score31 = score(node3|node1)
        score3 = learner.score(columns[node_id3], condition)
        condition.append(columns[node_id1])
        score31 = learner.score(columns[node_id3], condition)

        # find the edges that may be removable from the triangle because of the
        # presence of a latent variable in other edges, and add them into the pairs list
        pairs = []
        dif1 = abs(score1 - score12)
        if dif1 < log_threshold:
            pairs.append((node_id1, node_id2))
        dif2 = abs(score2 - score23)
        if dif2 < log_threshold:
            pairs.append((node_id2, node_id3))
        dif3 = abs(score3 - score31)
        if dif3 < log_threshold:
            pairs.append((node_id3, node_id1))
    return pairs

# modified pair function for using the graphs of CPBayes
def pair_finder_stats(node_id1, node_id2, node_id3, learner, bn, columns,
                  triangles, chi2_threshold, log_threshold, max_node_id, chi2):
    # find the conditioning set (minimal d-sep) of the triangle
    condition = list(min_sep(node_id1, node_id2, node_id3, bn, triangles, max_node_id))
    # convert the condition set to the acceptable form for the score calculator
    if condition:
        nodes2add = []
        for node in condition:
            if node <= max_node_id:
                nodes2add.append(columns[node])
        condition = nodes2add
    if chi2:
        # calculate the chi2(node1, node2 | condition)
        score12 = learner.chi2(columns[node_id1], columns[node_id2], condition)
        # calculate the chi2(node2, node3 | condition)
        score23 = learner.chi2(columns[node_id2], columns[node_id3], condition)
        # calculate the chi2(node3, node1 | condition)
        score31 = learner.chi2(columns[node_id3], columns[node_id1], condition)
        # find the edges that may be removable from the triangle because of the
        # presence of a latent variable in other edges, and add them into the pairs list
        pairs = []
        stats = []

        if score12[1] > chi2_threshold:
            pairs.append((node_id1, node_id2))
            stats.append(score23[0])
            stats.append(score31[0])
        if score23[1] > chi2_threshold:
            pairs.append((node_id2, node_id3))
            stats.append(score12[0])
            stats.append(score31[0])
        if score31[1] > chi2_threshold:
            pairs.append((node_id3, node_id1))
            stats.append(score12[0])
            stats.append(score23[0])
        if len(pairs)==1:
            stats.sort()
            if (stats[1]/stats[0])<2.7:
                pairs = []
    else:
        # calculate the score1 = score(node1) & score12 = score(node1|node2)
        score1 = learner.score(columns[node_id1], condition)
        condition.append(columns[node_id2])
        score12 = learner.score(columns[node_id1], condition)
        condition.remove(columns[node_id2])

        # calculate the score2 = score(node2) & score23 = score(node2|node3)
        score2 = learner.score(columns[node_id2], condition)
        condition.append(columns[node_id3])
        score23 = learner.score(columns[node_id2], condition)
        condition.remove(columns[node_id3])

        # calculate the score3 = score(node3) & score31 = score(node3|node1)
        score3 = learner.score(columns[node_id3], condition)
        condition.append(columns[node_id1])
        score31 = learner.score(columns[node_id3], condition)

        # find the edges that may be removable from the triangle because of the
        # presence of a latent variable in other edges, and add them into the pairs list
        pairs = []
        dif1 = abs(score1 - score12)
        if dif1 < log_threshold:
            pairs.append((node_id1, node_id2))
        dif2 = abs(score2 - score23)
        if dif2 < log_threshold:
            pairs.append((node_id2, node_id3))
        dif3 = abs(score3 - score31)
        if dif3 < log_threshold:
            pairs.append((node_id3, node_id1))
    return pairs


# modified pair function for using the graphs of CPBayes
def pair_finder_2nodes(node_id1, node_id2, node_id3, learner, bn, columns, chi2_threshold, max_node_id):
    # find the conditioning set (minimal d-sep) of the triangle
    condition12 = list(min_sep_2nodes(node_id1, node_id2, bn, max_node_id))
    condition23 = list(min_sep_2nodes(node_id2, node_id3, bn, max_node_id))
    condition31 = list(min_sep_2nodes(node_id3, node_id1, bn, max_node_id))
    # convert the condition set to the acceptable form for the score calculator
    for condition in [condition12, condition23, condition31]:
        if condition:
            nodes2add = []
            for node in condition:
                if node <= max_node_id:
                    nodes2add.append(columns[node])
            condition = nodes2add
    # calculate the chi2(node1, node2 | condition)
    score12 = learner.chi2(columns[node_id1], columns[node_id2], condition12)
    # calculate the chi2(node2, node3 | condition)
    score23 = learner.chi2(columns[node_id2], columns[node_id3], condition23)
    # calculate the chi2(node3, node1 | condition)
    score31 = learner.chi2(columns[node_id3], columns[node_id1], condition31)
    # find the edges that may be removable from the triangle because of the
    # presence of a latent variable in other edges, and add them into the pairs list
    pairs = []
    if score12[1] > chi2_threshold:
        pairs.append((node_id1, node_id2))

    if score23[1] > chi2_threshold:
        pairs.append((node_id2, node_id3))

    if score31[1] > chi2_threshold:
        pairs.append((node_id3, node_id1))
    return pairs


# modified pair function for using the graphs of CPBayes and manual d-separating set
def pair_finder_dsept(node_id1, node_id2, node_id3, learner, columns, chi2_threshold):

    # find d-separating set of node1 & node2
    try:
        score12_test = 1
        condition12 = getDSep(learner, columns, node_id1, node_id2, [], [node_id3])
        for i in range(len(condition12)):
            condition12[i] = columns[condition12[i]]
        # calculate the chi2(node1, node2 | condition)
        score12 = learner.chi2(columns[node_id1], columns[node_id2], condition12)
    except:
        score12_test = 0

    # find d-separating set of node2 & node3
    try:
        score23_test = 1
        condition23 = getDSep(learner, columns, node_id2, node_id3, [], [node_id1])
        for i in range(len(condition23)):
            condition23[i] = columns[condition23[i]]
        # calculate the chi2(node2, node3 | condition)
        score23 = learner.chi2(columns[node_id2], columns[node_id3], condition23)
    except:
        score23_test = 0

    # find d-separating set of node3 & node1
    try:
        score31_test = 1
        condition31 = getDSep(learner, columns, node_id3, node_id1, [], [node_id2])
        for i in range(len(condition31)):
            condition31[i] = columns[condition31[i]]
        # calculate the chi2(node3, node1 | condition)
        score31 = learner.chi2(columns[node_id3], columns[node_id1], condition31)
    except:
        score31_test = 0

    # find the edges that may be removable from the triangle because of the
    # presence of a latent variable in other edges, and add them into the pairs list
    pairs = []
    if score12_test == 1:
        if score12[1] > chi2_threshold:
            pairs.append((node_id1, node_id2))

    if score23_test == 1:
        if score23[1] > chi2_threshold:
            pairs.append((node_id2, node_id3))

    if score31_test == 1:
        if score31[1] > chi2_threshold:
            pairs.append((node_id3, node_id1))

    return pairs


# modified pair function for using the graphs of CPBayes and manual d-separating set
def pair_finder_dsept1(node_id1, node_id2, node_id3, learner, columns, chi2_threshold):
    # find d-separating set of node1 & node2
    try:
        score12_test = 1
        condition12 = getDSep(learner, columns, node_id1, node_id2, [], [])
        for i in range(len(condition12)):
            condition12[i] = columns[condition12[i]]
        # calculate the chi2(node1, node2 | condition)
        score12 = learner.chi2(columns[node_id1], columns[node_id2], condition12)
    except:
        score12_test = 0

    # find d-separating set of node2 & node3
    try:
        score23_test = 1
        condition23 = getDSep(learner, columns, node_id2, node_id3, [], [])
        for i in range(len(condition23)):
            condition23[i] = columns[condition23[i]]
        # calculate the chi2(node2, node3 | condition)
        score23 = learner.chi2(columns[node_id2], columns[node_id3], condition23)
    except:
        score23_test = 0

    # find d-separating set of node3 & node1
    try:
        score31_test = 1
        condition31 = getDSep(learner, columns, node_id3, node_id1, [], [])
        for i in range(len(condition31)):
            condition31[i] = columns[condition31[i]]
        # calculate the chi2(node3, node1 | condition)
        score31 = learner.chi2(columns[node_id3], columns[node_id1], condition31)
    except:
        score31_test = 0

    # find the edges that may be removable from the triangle because of the
    # presence of a latent variable in other edges, and add them into the pairs list
    pairs = []
    max_value = 0
    if score12_test == 1:
        if score12[1] > chi2_threshold:
            pairs = [(node_id1, node_id2)]
            max_value = score12[1]

    if score23_test == 1:
        if score23[1] > max(chi2_threshold, max_value):
            pairs = [(node_id2, node_id3)]
            max_value = score23[1]

    if score31_test == 1:
        if score31[1] > max(chi2_threshold, max_value):
            pairs = [(node_id3, node_id1)]

    return pairs


# find the list of v-structures in the bayesian network (bn)
def find_vstructures(bn, max_node_id):
    """Find the BN v-structures required to initialize a CPDAG."""
    arcs = list(bn.arcs())
    arcs.sort()
    nodes = bn.nodes()
    vstructures = []
    for node in nodes:
        parents = list(bn.parents(node))
        parents.sort()
        if len(parents) > 1:
            pairs = list(combinations(parents, 2))
            for pair in pairs:
                if (pair[0] <= max_node_id) and (pair[1] <= max_node_id):
                    if (pair[0] not in bn.parents(pair[1])) and (pair[1] not in bn.parents(pair[0])):
                        vs = [(pair[0], node), (pair[1], node)]
                        vstructures.append(vs)
    return vstructures


# find d-separating set manually
def getDSep(learner, names, node1, node2, initial_dsep, forbidden_dsep, max_parents=10):
    if len(initial_dsep) > max_parents:
        raise Exception("not found")

    dsep = initial_dsep
    dsep_names = [names[node] for node in initial_dsep]

    # check that the size of the contingency table is not too big
    domain_size = learner.domainSize(node1) * learner.domainSize(node2)
    for node in dsep:
        domain_size *= learner.domainSize(node)
    if 10 * domain_size > learner.nbRows():
        raise Exception("not found")

    # check whether the initial_dsep is sufficient to d-separate node1 and node2
    node1_name = names[node1]
    node2_name = names[node2]
    stats, pvalue = learner.G2(node1_name, node2_name, dsep_names)
    if pvalue >= 0.05:
        return dsep

    # try to add new nodes to d-separate node1 and node2
    while True:
        if len(dsep) + 1 > max_parents:
            raise Exception("not found")
        to_add = []
        for node in range(len(names)):
            # try to add node to dsep only if the contingency table is not too big:
            if 10 * domain_size * learner.domainSize(node) <= learner.nbRows():
                if node != node1 and node != node2 and node not in dsep and node not in forbidden_dsep:
                    node_name = names[node]
                    dsep_names.append(node_name)
                    node_stats, node_pvalue = learner.G2(node1_name, node2_name,
                                                         dsep_names)
                    dsep_names.pop()
                    to_add.append((node, node_pvalue))
        to_add.sort(key=lambda x: x[1], reverse=True)

        if len(to_add) == 0:
            raise Exception("not found")
        node, node_pvalue = to_add[0]
        if node_pvalue < pvalue:
            raise Exception("not found")
        dsep.append(node)
        dsep_names.append(names[node])
        pvalue = node_pvalue
        domain_size *= learner.domainSize(node)

        if node_pvalue >= 0.05:
            return dsep
