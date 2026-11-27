# Copyright (c) 2026 Amir-Hosein Valizadeh
#
# This file is licensed under the MIT License.
# See the LICENSE file in the project root for details.
#
# SPDX-License-Identifier: MIT


"""Legacy partially directed graph, collider and orientation algorithms.

"""

from itertools import combinations
import pyAgrum as gum
import bayesnet
import triangles as tri


# find the list of v-structures in the CPDAG (mixed graph)
def find_vstructures_mixed(bn, max_node_id):
    """Identify unshielded colliders in a partially directed graph."""
    nodes = bn.nodes()
    vstructures = []
    for node in nodes:
        parents = list(bn.parents(node))
        parents.sort()
        if len(parents) > 1:
            pairs = list(combinations(parents, 2))
            for pair in pairs:
                if (pair[0] <= max_node_id) and (pair[1] <= max_node_id):
                    if pair[0] not in bn.neighbours(pair[1]):
                        vs = [(pair[0], node), (pair[1], node)]
                        vstructures.append(vs)
    return vstructures


# create a CPDAG from the Bayesian Network (Using Meek's rules)
def create_cpdag(bn, latents, max_node_id):
    """Construct a CPDAG from a learned BN, preserving unshielded colliders.

        The legacy routine also handles latent-variable orientation when supplied.
        """
    # bn's arcs, nodes, and it's size
    arcs = list(bn.arcs())
    arcs.sort()
    nodes = list(bn.nodes())
    bn_size = len(nodes)
    # define the mixed graph (CPDAG) with same nodes as bn, and adding edges in mixed graph for each arcs in bn
    bnm = gum.MixedGraph()
    bnm.addNodes(bn_size)
    for arc in arcs:
        bnm.addEdge(arc[0], arc[1])
    # find the v-structures in bn and change the edges to arcs in CPDAG for these v-structures
    vstructures = bayesnet.find_vstructures(bn, max_node_id)
    for vs in vstructures:
        bnm.eraseEdge(vs[0][0], vs[0][1])
        bnm.eraseEdge(vs[1][0], vs[1][1])
        bnm.addArc(vs[0][0], vs[0][1])
        bnm.addArc(vs[1][0], vs[1][1])
    # directing the outgoing arcs from the latent variables (if they are not directed yet)
    # defining the list of arcs in the mixed graph
    arcs_mixed = list(bnm.arcs())
    incoming_nodes = []
    # count of latents:
    lc = len(latents)
    if lc > 0:
        # 1st latent id
        l1_id = bn_size - lc
        # find the index of outgoing arcs from latent variables in the list of arcs
        lat_idx = [x for x, y in enumerate(arcs) if y[0] >= l1_id]
        for idx in lat_idx:
            if arcs[idx] not in arcs_mixed:
                bnm.eraseEdge(arcs[idx][0], arcs[idx][1])
                bnm.addArc(arcs[idx][0], arcs[idx][1])
    # find the set of latent ids
    latent_ids = set()
    for i in range(lc):
        current_id = bn_size - (i + 1)
        latent_ids.add(current_id)
    # find the collision nodes in v-structures by refinding the list of arcs in mixed graph
    vsm = find_vstructures_mixed(bnm, max_node_id)
    for vs in vsm:
        collision_node = vs[0][1]
        if collision_node not in incoming_nodes:
            incoming_nodes.append(collision_node)
    incoming_nodes.sort()
    edges = list(bnm.edges())
    edges.sort()
    while incoming_nodes:
        # Meek's 1st Rule:
        # avoid adding new v-structure: begin with directing the edges which
        # has one endpoint in the collision points of the v-structures
        ins = set(incoming_nodes)
        edges2check = [edge for edge in edges if (set(edge) & ins)]
        incoming_nodes.clear()
        while edges2check:
            edge_temp = edges2check[0]
            del edges2check[0]
            ets = set(edge_temp)
            tail = list(ets & ins)
            if len(tail) == 1:
                head = list(ets.difference(tail))
                parents = list(bnm.parents(tail[0]))
                for p in parents:
                    pp = bnm.parents(p)
                    hp = bnm.parents(head[0])
                    cp = pp & hp
                    if (not (cp & latent_ids) and (head[0] not in bnm.neighbours(p))
                            and not bnm.hasDirectedPath(head[0], tail[0])):
                        bnm_temp = gum.MixedGraph(bnm)
                        bnm_temp.eraseEdge(edge_temp[0], edge_temp[1])
                        bnm_temp.addArc(tail[0], head[0])
                        vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                        if vs_temp == vsm:
                            bnm = gum.MixedGraph(bnm_temp)
                            edges.remove((edge_temp[0], edge_temp[1]))
                            edges2add = [edge for edge in edges if set(edge) & set(head)]
                            ins.add(head[0])
                            for edge in edges2add:
                                if edge not in edges2check:
                                    edges2check.append(edge)
                            break
            else:
                tail0 = [tail[0]]
                head0 = list(ets.difference(tail0))
                tail1 = [tail[1]]
                head1 = list(ets.difference(tail1))
                parents0 = list(bnm.parents(tail0[0]))
                parents1 = list(bnm.parents(tail1[0]))
                check = 1
                for p0 in parents0:
                    pp0 = bnm.parents(p0)
                    hp0 = bnm.parents(head0[0])
                    cp0 = pp0 & hp0
                    if (not (cp0 & latent_ids) and (head0[0] not in bnm.neighbours(p0))
                            and not bnm.hasDirectedPath(head0[0], tail0[0])):
                        bnm_temp0 = gum.MixedGraph(bnm)
                        bnm_temp0.eraseEdge(edge_temp[0], edge_temp[1])
                        bnm_temp0.addArc(tail0[0], head0[0])
                        vs_temp0 = find_vstructures_mixed(bnm_temp0, max_node_id)
                        if vs_temp0 == vsm:
                            bnm = gum.MixedGraph(bnm_temp0)
                            edges.remove((edge_temp[0], edge_temp[1]))
                            edges2add = [edge for edge in edges if set(edge) & set(head0)]
                            ins.add(head0[0])
                            for edge in edges2add:
                                if edge not in edges2check:
                                    edges2check.append(edge)
                            check = 0
                            break
                if check == 1:
                    for p1 in parents1:
                        pp1 = bnm.parents(p1)
                        hp1 = bnm.parents(head1[0])
                        cp1 = pp1 & hp1
                        if (not (cp1 & latent_ids) and (head1[0] not in bnm.neighbours(p1))
                                and not bnm.hasDirectedPath(head1[0], tail1[0])):
                            bnm_temp1 = gum.MixedGraph(bnm)
                            bnm_temp1.eraseEdge(edge_temp[0], edge_temp[1])
                            bnm_temp1.addArc(tail1[0], head1[0])
                            vs_temp1 = find_vstructures_mixed(bnm_temp1, max_node_id)
                            if vs_temp1 == vsm:
                                bnm = gum.MixedGraph(bnm_temp1)
                                edges.remove((edge_temp[0], edge_temp[1]))
                                edges2add = [edge for edge in edges if set(edge) & set(head1)]
                                ins.add(head1[0])
                                for edge in edges2add:
                                    if edge not in edges2check:
                                        edges2check.append(edge)
                                break
        # Meek's 2nd Rule:
        # Adding arcs to avoid creating Directed Cycles
        check = 1
        while check == 1:
            check = 0
            for edge in edges:
                if bnm.hasDirectedPath(edge[0], edge[1]):
                    bnm_temp = gum.MixedGraph(bnm)
                    bnm_temp.eraseEdge(edge[0], edge[1])
                    bnm_temp.addArc(edge[0], edge[1])
                    vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                    if vs_temp == vsm:
                        bnm = gum.MixedGraph(bnm_temp)
                        edges.remove((edge[0], edge[1]))
                        incoming_nodes.append(edge[1])
                        check = 1
                elif bnm.hasDirectedPath(edge[1], edge[0]):
                    bnm_temp = gum.MixedGraph(bnm)
                    bnm_temp.eraseEdge(edge[0], edge[1])
                    bnm_temp.addArc(edge[1], edge[0])
                    vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                    if vs_temp == vsm:
                        bnm = gum.MixedGraph(bnm_temp)
                        edges.remove((edge[0], edge[1]))
                        incoming_nodes.append(edge[0])
                        check = 1
        # Meek's 3rd Rule:
        # Adding arcs to avoid creating Directed Cycles and new V-structures
        for vs in vsm:
            collision_node = vs[0][1]
            tail0 = vs[0][0]
            tail1 = vs[1][0]
            neighbours = bnm.neighbours(collision_node)
            for node in neighbours:
                if (bnm.existsEdge(node, collision_node) and bnm.existsEdge(node, tail0) and
                        bnm.existsEdge(node, tail1) and not bnm.hasDirectedPath(collision_node, node)):
                    bnm_temp = gum.MixedGraph(bnm)
                    bnm_temp.eraseEdge(node, collision_node)
                    bnm_temp.addArc(node, collision_node)
                    vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                    if vs_temp == vsm:
                        bnm = gum.MixedGraph(bnm_temp)
                        edges.remove((min(node, collision_node), max(node, collision_node)))
                        if collision_node not in incoming_nodes:
                            incoming_nodes.append(collision_node)
    return bnm


# update a CPDAG after adding an arc (Using Meeks rules)
def update_cpdag(bnm, latents, arc, max_node_id):
    bnm.eraseArc(arc[1], arc[0])
    if not bnm.hasDirectedPath(arc[1], arc[0]):
        bnm = gum.MixedGraph(bnm)
        bnm.eraseEdge(arc[0], arc[1])
        bnm.addArc(arc[0], arc[1])
        arcs_list = [arc]
        # find the set of latent ids
        lc = len(latents)
        bnm_size = bnm.size()
        latent_ids = set()
        for i in range(lc):
            current_id = bnm_size - (i + 1)
            latent_ids.add(current_id)
        while arcs_list:
            arc_temp = arcs_list[0]
            del arcs_list[0]
            # find the v-structures in bnm
            vstructures = find_vstructures_mixed(bnm, max_node_id)
            # Meek's 1st Rule:
            # avoid adding new v-structure: begin with directing the edges which
            # has one endpoint in the collision points of the v-structures
            incoming_nodes = [arc_temp[1]]
            ins = set(incoming_nodes)
            edgesm = list(bnm.edges())
            edgesm.sort()
            edges2check = [edge for edge in edgesm if (set(edge) & ins)]
            incoming_nodes.clear()
            while edges2check:
                edge_temp = edges2check[0]
                del edges2check[0]
                ets = set(edge_temp)
                tail = list(ets & ins)
                if len(tail) == 1:
                    head = list(ets.difference(tail))
                    parents = list(bnm.parents(tail[0]))
                    for p in parents:
                        pp = bnm.parents(p)
                        hp = bnm.parents(head[0])
                        cp = pp & hp
                        if not (cp & latent_ids) and (head[0] not in bnm.neighbours(p)) and not bnm.hasDirectedPath(
                                head[0], tail[0]):
                            bnm_temp = gum.MixedGraph(bnm)
                            bnm_temp.eraseEdge(edge_temp[0], edge_temp[1])
                            bnm_temp.addArc(tail[0], head[0])
                            vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                            if vs_temp == vstructures:
                                bnm = gum.MixedGraph(bnm_temp)
                                edgesm.remove((edge_temp[0], edge_temp[1]))
                                edges2add = [edge for edge in edgesm if set(edge) & set(head)]
                                ins.add(head[0])
                                for edge in edges2add:
                                    if edge not in edges2check:
                                        edges2check.append(edge)
                                break
                else:
                    tail0 = [tail[0]]
                    head0 = list(ets.difference(tail0))
                    tail1 = [tail[1]]
                    head1 = list(ets.difference(tail1))
                    parents0 = list(bnm.parents(tail0[0]))
                    parents1 = list(bnm.parents(tail1[0]))
                    check = 1
                    for p0 in parents0:
                        pp0 = bnm.parents(p0)
                        hp0 = bnm.parents(head0[0])
                        cp0 = pp0 & hp0
                        if not (cp0 & latent_ids) and (head0[0] not in bnm.neighbours(p0)) and not bnm.hasDirectedPath(
                                head0[0], tail0[0]):
                            bnm_temp0 = gum.MixedGraph(bnm)
                            bnm_temp0.eraseEdge(edge_temp[0], edge_temp[1])
                            bnm_temp0.addArc(tail0[0], head0[0])
                            vs_temp0 = find_vstructures_mixed(bnm_temp0, max_node_id)
                            if vs_temp0 == vstructures:
                                bnm = gum.MixedGraph(bnm_temp0)
                                edgesm.remove((edge_temp[0], edge_temp[1]))
                                edges2add = [edge for edge in edgesm if set(edge) & set(head0)]
                                ins.add(head0[0])
                                for edge in edges2add:
                                    if edge not in edges2check:
                                        edges2check.append(edge)
                                check = 0
                                break
                    if check == 1:
                        for p1 in parents1:
                            pp1 = bnm.parents(p1)
                            hp1 = bnm.parents(head1[0])
                            cp1 = pp1 & hp1
                            if not (cp1 & latent_ids) and (
                                    head1[0] not in bnm.neighbours(p1)) and not bnm.hasDirectedPath(head1[0], tail1[0]):
                                bnm_temp1 = gum.MixedGraph(bnm)
                                bnm_temp1.eraseEdge(edge_temp[0], edge_temp[1])
                                bnm_temp1.addArc(tail1[0], head1[0])
                                vs_temp1 = find_vstructures_mixed(bnm_temp1, max_node_id)
                                if vs_temp1 == vstructures:
                                    bnm = gum.MixedGraph(bnm_temp1)
                                    edgesm.remove((edge_temp[0], edge_temp[1]))
                                    edges2add = [edge for edge in edgesm if set(edge) & set(head1)]
                                    ins.add(head1[0])
                                    for edge in edges2add:
                                        if edge not in edges2check:
                                            edges2check.append(edge)
                                    check = 0
                                    break
            # Meek's 2nd Rule:
            # Adding arcs to avoid creating Directed Cycles
            check = 1
            while check == 1:
                check = 0
                for edge in edgesm:
                    if bnm.hasDirectedPath(edge[0], edge[1]):
                        bnm_temp = gum.MixedGraph(bnm)
                        bnm_temp.eraseEdge(edge[0], edge[1])
                        bnm_temp.addArc(edge[0], edge[1])
                        vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                        if vs_temp == vstructures:
                            bnm = gum.MixedGraph(bnm_temp)
                            edgesm.remove((edge[0], edge[1]))
                            arcs_list.append([edge[0], edge[1]])
                            check = 1
                    elif bnm.hasDirectedPath(edge[1], edge[0]):
                        bnm_temp = gum.MixedGraph(bnm)
                        bnm_temp.eraseEdge(edge[0], edge[1])
                        bnm_temp.addArc(edge[1], edge[0])
                        vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                        if vs_temp == vstructures:
                            bnm = gum.MixedGraph(bnm_temp)
                            edgesm.remove((edge[0], edge[1]))
                            arcs_list.append([edge[1], edge[0]])
                            check = 1
            # Meek's 3rd Rule:
            # Adding arcs to avoid creating Directed Cycles and new V-structures
            for vs in vstructures:
                collision_node = vs[0][1]
                tail0 = vs[0][0]
                tail1 = vs[1][0]
                neighbours = bnm.neighbours(collision_node)
                for node in neighbours:
                    if (bnm.existsEdge(node, collision_node) and bnm.existsEdge(node, tail0) and
                            bnm.existsEdge(node, tail1) and not bnm.hasDirectedPath(collision_node, node)):
                        bnm_temp = gum.MixedGraph(bnm)
                        bnm_temp.eraseEdge(node, collision_node)
                        bnm_temp.addArc(node, collision_node)
                        vs_temp = find_vstructures_mixed(bnm_temp, max_node_id)
                        if vs_temp == vstructures:
                            bnm = gum.MixedGraph(bnm_temp)
                            edgesm.remove((min(node, collision_node), max(node, collision_node)))
                            arcs_list.append([node, collision_node])
    return bnm


# find the possible position of the latent variable, and the arcs need to be removed,
# and edges need to be directed based on the current CPDAG structure
def possible_structures(bnm, pairs, triangle):
    arcsm = list(bnm.arcs())
    arcsm.sort()
    # Latent variable position
    latent_position = []
    # Arcs to remove
    remove_arcs = []
    # Edges to remove
    remove_edges = []
    # Edges to direct
    direct_edges = []
    count = 0
    if len(pairs) == 1:
        pair = pairs[0]
        pair_reversed = list(pair).copy()
        pair_reversed.reverse()
        pair_reversed = tuple(pair_reversed)
        if pair in arcsm:
            third = list(set(triangle) - set(pair))
            if (third[0], pair[1]) in arcsm:
                if (pair[0], third[0]) in arcsm:
                    latent_position.append((pair[1], third[0]))
                    remove_arcs.append((third[0], pair[1]))
                    remove_arcs.append((pair[0], pair[1]))
                    count += 1
                elif (third[0], pair[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    latent_position.append((pair[1], third[0]))
                    remove_arcs.append((third[0], pair[1]))
                    remove_arcs.append((pair[0], pair[1]))
                    direct_edges.append((pair[0], third[0]))
                    count += 1
            elif (pair[1], third[0]) in arcsm:
                # Not possible to have latent variable
                pass
            else:
                if (pair[0], third[0]) in arcsm:
                    latent_position.append((pair[1], third[0]))
                    remove_edges.append((third[0], pair[1]))
                    remove_arcs.append((pair[0], pair[1]))
                    count += 1
                elif (third[0], pair[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    latent_position.append((pair[1], third[0]))
                    remove_edges.append((third[0], pair[1]))
                    remove_arcs.append((pair[0], pair[1]))
                    direct_edges.append((pair[0], third[0]))
                    count += 1
        elif pair_reversed in arcsm:
            third = list(set(triangle) - set(pair))
            if (third[0], pair_reversed[1]) in arcsm:
                if (pair_reversed[0], third[0]) in arcsm:
                    latent_position.append((pair[0], third[0]))
                    remove_arcs.append((third[0], pair[0]))
                    remove_arcs.append((pair[1], pair[0]))
                    count += 1
                elif (third[0], pair_reversed[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    latent_position.append((pair[0], third[0]))
                    remove_arcs.append((third[0], pair[0]))
                    remove_arcs.append((pair[1], pair[0]))
                    direct_edges.append((pair[1], third[0]))
                    count += 1
            elif (pair_reversed[1], third[0]) in arcsm:
                # Not possible to have latent variable
                pass
            else:
                if (pair_reversed[0], third[0]) in arcsm:
                    latent_position.append((pair[0], third[0]))
                    remove_edges.append((third[0], pair[0]))
                    remove_arcs.append((pair[1], pair[0]))
                    count += 1
                elif (third[0], pair_reversed[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    latent_position.append((pair[0], third[0]))
                    remove_edges.append((third[0], pair[0]))
                    remove_arcs.append((pair[1], pair[0]))
                    direct_edges.append((pair[1], third[0]))
                    count += 1
        else:
            third = list(set(triangle) - set(pair))
            if (pair[0], third[0]) in arcsm:
                if (third[0], pair[1]) in arcsm:
                    latent_position.append((pair[1], third[0]))
                    remove_arcs.append((third[0], pair[1]))
                    remove_edges.append((pair[0], pair[1]))
                    count += 1
                elif (pair[1], third[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    latent_position.append((pair[1], third[0]))
                    remove_edges.append((third[0], pair[1]))
                    remove_edges.append((pair[0], pair[1]))
                    count += 1
            elif (third[0], pair[0]) in arcsm:
                if (third[0], pair[1]) in arcsm:
                    # Not possible to have latent variable
                    pass
                elif (pair[1], third[0]) in arcsm:
                    latent_position.append((pair[0], third[0]))
                    remove_arcs.append((third[0], pair[0]))
                    remove_edges.append((pair[1], pair[0]))
                    count += 1
                else:
                    latent_position.append((pair[0], third[0]))
                    remove_arcs.append((third[0], pair[0]))
                    remove_edges.append((pair[1], pair[0]))
                    direct_edges.append((pair[1], third[0]))
                    count += 1
            else:
                if (third[0], pair[1]) in arcsm:
                    latent_position.append((pair[1], third[0]))
                    remove_arcs.append((third[0], pair[1]))
                    remove_edges.append((pair[0], pair[1]))
                    direct_edges.append((pair[0], third[0]))
                    count += 1
                elif (pair[1], third[0]) in arcsm:
                    latent_position.append((pair[0], third[0]))
                    remove_edges.append((third[0], pair[0]))
                    remove_edges.append((pair[1], pair[0]))
                    count += 1
                else:
                    # Not possible to have latent variable
                    count += 2
    else:
        for pair in pairs:
            pair_reversed = list(pair).copy()
            pair_reversed.reverse()
            pair_reversed = tuple(pair_reversed)
            if pair in arcsm:
                third = list(set(triangle) - set(pair))
                if (third[0], pair[1]) in arcsm:
                    if (pair[0], third[0]) in arcsm:
                        latent_position.append((pair[1], third[0]))
                        remove_arcs.append((third[0], pair[1]))
                        remove_arcs.append((pair[0], pair[1]))
                        count += 1
                    elif (third[0], pair[0]) in arcsm:
                        # Not possible to have latent variable
                        pass
                    else:
                        latent_position.append((pair[1], third[0]))
                        remove_arcs.append((third[0], pair[1]))
                        remove_arcs.append((pair[0], pair[1]))
                        direct_edges.append((pair[0], third[0]))
                        count += 1
                elif (pair[1], third[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    if (pair[0], third[0]) in arcsm:
                        latent_position.append((pair[1], third[0]))
                        remove_edges.append((third[0], pair[1]))
                        remove_arcs.append((pair[0], pair[1]))
                        count += 1
                    elif (third[0], pair[0]) in arcsm:
                        # Not possible to have latent variable
                        pass
                    else:
                        latent_position.append((pair[1], third[0]))
                        remove_edges.append((third[0], pair[1]))
                        remove_arcs.append((pair[0], pair[1]))
                        direct_edges.append((pair[0], third[0]))
                        count += 1
            elif pair_reversed in arcsm:
                third = list(set(triangle) - set(pair))
                if (third[0], pair_reversed[1]) in arcsm:
                    if (pair_reversed[0], third[0]) in arcsm:
                        latent_position.append((pair[0], third[0]))
                        remove_arcs.append((third[0], pair[0]))
                        remove_arcs.append((pair[1], pair[0]))
                        count += 1
                    elif (third[0], pair_reversed[0]) in arcsm:
                        # Not possible to have latent variable
                        pass
                    else:
                        latent_position.append((pair[0], third[0]))
                        remove_arcs.append((third[0], pair[0]))
                        remove_arcs.append((pair[1], pair[0]))
                        direct_edges.append((pair[1], third[0]))
                        count += 1
                elif (pair_reversed[1], third[0]) in arcsm:
                    # Not possible to have latent variable
                    pass
                else:
                    if (pair_reversed[0], third[0]) in arcsm:
                        latent_position.append((pair[0], third[0]))
                        remove_edges.append((third[0], pair[0]))
                        remove_arcs.append((pair[1], pair[0]))
                        count += 1
                    elif (third[0], pair_reversed[0]) in arcsm:
                        # Not possible to have latent variable
                        pass
                    else:
                        latent_position.append((pair[0], third[0]))
                        remove_edges.append((third[0], pair[0]))
                        remove_arcs.append((pair[1], pair[0]))
                        direct_edges.append((pair[1], third[0]))
                        count += 1
            else:
                third = list(set(triangle) - set(pair))
                if (pair[0], third[0]) in arcsm:
                    if (third[0], pair[1]) in arcsm:
                        latent_position.append((pair[1], third[0]))
                        remove_arcs.append((third[0], pair[1]))
                        remove_edges.append((pair[0], pair[1]))
                        count += 1
                    elif (pair[1], third[0]) in arcsm:
                        # Not possible to have latent variable
                        pass
                    else:
                        latent_position.append((pair[1], third[0]))
                        remove_edges.append((third[0], pair[1]))
                        remove_edges.append((pair[0], pair[1]))
                        count += 1
                elif (third[0], pair[0]) in arcsm:
                    if (third[0], pair[1]) in arcsm:
                        # Not possible to have latent variable
                        pass
                    elif (pair[1], third[0]) in arcsm:
                        latent_position.append((pair[0], third[0]))
                        remove_arcs.append((third[0], pair[0]))
                        remove_edges.append((pair[1], pair[0]))
                        count += 1
                    else:
                        latent_position.append((pair[0], third[0]))
                        remove_arcs.append((third[0], pair[0]))
                        remove_edges.append((pair[1], pair[0]))
                        direct_edges.append((pair[1], third[0]))
                        count += 1
                else:
                    if (third[0], pair[1]) in arcsm:
                        latent_position.append((pair[1], third[0]))
                        remove_arcs.append((third[0], pair[1]))
                        remove_edges.append((pair[0], pair[1]))
                        direct_edges.append((pair[0], third[0]))
                        count += 1
                    elif (pair[1], third[0]) in arcsm:
                        latent_position.append((pair[0], third[0]))
                        remove_edges.append((third[0], pair[0]))
                        remove_edges.append((pair[1], pair[0]))
                        count += 1
                    else:
                        count += 2
    if count == 1:
        latent_position = [tuple(sorted(x)) for x in latent_position]
        return latent_position, remove_arcs, remove_edges, direct_edges
    else:
        latent_position = []
        remove_arcs = []
        remove_edges = []
        direct_edges = []
        return latent_position, remove_arcs, remove_edges, direct_edges


# remove all arcs of a BN (to have a BN which only has nodes)
def erase_arcs(bn):
    arcs = bn.arcs()
    for arc in arcs:
        bn.eraseArc(arc[0], arc[1])


# create a BN which has the same arcs of a CPDAG
def bn_from_bnm(bn_nodes, bnm):
    arcs_mixed = list(bnm.arcs())
    arcs_mixed.sort()
    for arc in arcs_mixed:
        bn_nodes.addArc(arc[0], arc[1])


# direct all the edges in a CPDAG from top to bottom to create a bn from it
def bn_from_cpdag(bn, bnm, latents, max_node_id):
    tp = bn.topologicalOrder()
    ed = bnm.edges()
    while ed != set():
        cc = 0
        head = tp[-1:]
        for node in tp:
            for edge in ed:
                if node in edge:
                    edge = list(edge)
                    edge.remove(node)
                    if tp.index(edge[0]) <= tp.index(head[0]):
                        head = edge
                        cc = 1
            if cc == 1:
                edge2direct = [node, head[0]]
                break
        bnm = update_cpdag(bnm, latents, [edge2direct[0], edge2direct[1]], max_node_id)
        ed = bnm.edges()
        tp = bnm.topologicalOrder()
    # create a bn from the fully directed bnm
    erase_arcs(bn)
    bn_from_bnm(bn, bnm)


# update bn and bnm, based on a specific triangle and the (latent) pairs inside it
def updater(pairs, node_id1, node_id2, node_id3, bn, bnm, latents, latent_positions, triangles,
            checked_triangles, arcs, arcs_labeled, max_node_id, collision=False):
    top, bottom, middle = tri.ordered_triple(node_id1, node_id2, node_id3, bn, triangles)
    # if triangle is not made because of a latent variable
    if not pairs:
        # update the labels
        try:
            arcs_labeled[arcs.index((top, bottom))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((bottom, top))][0] = (top, bottom)
            arcs[arcs.index((bottom, top))] = (top, bottom)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((top, bottom))][1] -= 1
        try:
            arcs_labeled[arcs.index((top, middle))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((middle, top))][0] = (top, middle)
            arcs[arcs.index((middle, top))] = (top, middle)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((top, middle))][1] -= 1
        try:
            arcs_labeled[arcs.index((middle, bottom))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((bottom, middle))][0] = (middle, bottom)
            arcs[arcs.index((bottom, middle))] = (middle, bottom)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((middle, bottom))][1] -= 1
    # if the triangle is a latent triangle
    else:
        if not collision:
            latent_position, remove_arcs, remove_edges, direct_edges = possible_structures(bnm, pairs, [node_id1,
                                                                                                        node_id2,
                                                                                                        node_id3])
        else:
            latent_position, remove_arcs, remove_edges, direct_edges = structure_finder(bnm, pairs, [node_id1,
                                                                                                     node_id2,
                                                                                                     node_id3])
            if not latent_position:
                latent_position, remove_arcs, remove_edges, direct_edges = possible_structures(bnm, pairs, [node_id1,
                                                                                                            node_id2,
                                                                                                            node_id3])
        # if the latent variable can be located
        if latent_position:
            latent_positions.append(tuple(sorted(latent_position[0])))
            latents_size = len(latents)
            current_latent_number = latents_size + 1
            latents.append("L{0}".format(current_latent_number))
            # add the latent variable to BN
            bn = gum.BayesNet(bn)
            bn.add("L{0}".format(current_latent_number))
            current_latent_id = max(bn.nodes())
            # update the mixed graph
            bnm = gum.MixedGraph(bnm)
            for arc in remove_arcs:
                bnm.eraseArc(arc[0], arc[1])
            for edge in remove_edges:
                bnm.eraseEdge(edge[0], edge[1])
            bnm.addNodeWithId(current_latent_id)
            bnm.addArc(current_latent_id, latent_position[0][0])
            bnm.addArc(current_latent_id, latent_position[0][1])
            if len(direct_edges) > 0:
                bnm = update_cpdag(bnm, latents, [direct_edges[0][0], direct_edges[0][1]], max_node_id)
            # create a bn from bnm
            bn_from_cpdag(bn, bnm, latents, max_node_id)
            arcs_current = bn.arcs()
            changed_arcs = set(arcs) ^ set(arcs_current)
            changed_arcs = list(changed_arcs)
            for arc in changed_arcs:
                rev = arc[::-1]
                if rev in changed_arcs:
                    changed_arcs.remove(rev)
                    if rev in arcs:
                        arcs_labeled[arcs.index(rev)][0] = arc
                        arcs[arcs.index(rev)] = arc
                        arcs_labeled.sort()
                        arcs.sort()
                    else:
                        arcs_labeled[arcs.index(arc)][0] = rev
                        arcs[arcs.index(arc)] = rev
                        arcs_labeled.sort()
                        arcs.sort()
            # update the labels:
            # first check the triangles removed while updating the bn
            removed_triangles = []
            for item in triangles:
                if item not in tri.find_triangles(bn):
                    trial = list(item)
                    trial.sort()
                    removed_triangles.append(trial)
            # then update the labels for the arcs in the removed triangles
            for triangle in removed_triangles:
                if set(triangle) != {node_id1, node_id2, node_id3}:
                    if triangle not in checked_triangles:
                        top1, bottom1, middle1 = tri.ordered_triple(triangle[0], triangle[1], triangle[2], bn,
                                                                    triangles)
                        if (top1, bottom1) in arcs:
                            arcs_labeled[arcs.index((top1, bottom1))][1] -= 1
                        elif (bottom1, top1) in arcs:
                            arcs_labeled[arcs.index((bottom1, top1))][1] -= 1
                        if (top1, middle1) in arcs:
                            arcs_labeled[arcs.index((top1, middle1))][1] -= 1
                        elif (middle1, top1) in arcs:
                            arcs_labeled[arcs.index((middle1, top1))][1] -= 1
                        if (middle1, bottom1) in arcs:
                            arcs_labeled[arcs.index((middle1, bottom1))][1] -= 1
                        elif (bottom1, middle1) in arcs:
                            arcs_labeled[arcs.index((bottom1, middle1))][1] -= 1
            # then update the labels for the remaining arc in the latent triangle
            remove_links = remove_arcs + remove_edges
            keep_link = tuple(set(remove_links[0]) ^ set(remove_links[1]))
            if keep_link in arcs:
                if keep_link in arcs_current:
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][1] -= 1
                else:
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][1] -= 1
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][0] = (keep_link[1], keep_link[0])
                    arcs[arcs.index((keep_link[0], keep_link[1]))] = (keep_link[1], keep_link[0])
                    arcs_labeled.sort()
                    arcs.sort()
            else:
                if keep_link not in arcs_current:
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][1] -= 1
                else:
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][1] -= 1
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][0] = (keep_link[0], keep_link[1])
                    arcs[arcs.index((keep_link[1], keep_link[0]))] = (keep_link[0], keep_link[1])
                    arcs_labeled.sort()
                    arcs.sort()
            # delete the removed arcs from the arcs_labeled
            rl = []
            for link in remove_links:
                if link in arcs:
                    rl.append(link)
                else:
                    rl.append((link[1], link[0]))
            first = arcs_labeled[arcs.index((rl[0][0], rl[0][1]))]
            second = arcs_labeled[arcs.index((rl[1][0], rl[1][1]))]
            arcs_labeled.remove(first)
            arcs_labeled.remove(second)
            # update the arcs list
            arcs.remove((rl[0][0], rl[0][1]))
            arcs.remove((rl[1][0], rl[1][1]))
        else:
            # update the labels
            try:
                arcs_labeled[arcs.index((top, bottom))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((bottom, top))][0] = (top, bottom)
                arcs[arcs.index((bottom, top))] = (top, bottom)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((top, bottom))][1] -= 1
            try:
                arcs_labeled[arcs.index((top, middle))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((middle, top))][0] = (top, middle)
                arcs[arcs.index((middle, top))] = (top, middle)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((top, middle))][1] -= 1
            try:
                arcs_labeled[arcs.index((middle, bottom))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((bottom, middle))][0] = (middle, bottom)
                arcs[arcs.index((bottom, middle))] = (middle, bottom)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((middle, bottom))][1] -= 1
    checked_triangles.append([node_id1, node_id2, node_id3])
    return bn, bnm


# update bn and bnm, based on a specific triangle and the (latent) pairs inside it
def updater_one_pair(pairs, node_id1, node_id2, node_id3, bn, bnm, latents, latent_positions, triangles,
                     checked_triangles, arcs, arcs_labeled, max_node_id, collision=False):
    top, bottom, middle = tri.ordered_triple(node_id1, node_id2, node_id3, bn, triangles)
    # if triangle is not made because of a latent variable
    if not pairs:
        # update the labels
        try:
            arcs_labeled[arcs.index((top, bottom))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((bottom, top))][0] = (top, bottom)
            arcs[arcs.index((bottom, top))] = (top, bottom)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((top, bottom))][1] -= 1
        try:
            arcs_labeled[arcs.index((top, middle))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((middle, top))][0] = (top, middle)
            arcs[arcs.index((middle, top))] = (top, middle)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((top, middle))][1] -= 1
        try:
            arcs_labeled[arcs.index((middle, bottom))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((bottom, middle))][0] = (middle, bottom)
            arcs[arcs.index((bottom, middle))] = (middle, bottom)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((middle, bottom))][1] -= 1
    # if the triangle is a latent triangle
    else:
        if not collision:
            latent_position, remove_arcs, remove_edges, direct_edges = possible_structures(bnm, pairs, [node_id1,
                                                                                                        node_id2,
                                                                                                        node_id3])
        else:
            latent_position, remove_arcs, remove_edges, direct_edges = structure_finder(bnm, pairs, [node_id1,
                                                                                                     node_id2,
                                                                                                     node_id3])
            if not latent_position:
                latent_position, remove_arcs, remove_edges, direct_edges = possible_structures(bnm, pairs, [node_id1,
                                                                                                            node_id2,
                                                                                                            node_id3])
        # if the latent variable can be located
        if latent_position:
            latent_positions.append(tuple(sorted(latent_position[0])))
            latents_size = len(latents)
            current_latent_number = latents_size + 1
            latents.append("L{0}".format(current_latent_number))
            # add the latent variable to BN
            bn = gum.BayesNet(bn)
            bn.add("L{0}".format(current_latent_number))
            current_latent_id = max(bn.nodes())
            # update the mixed graph
            bnm = gum.MixedGraph(bnm)
            for arc in remove_arcs:
                bnm.eraseArc(arc[0], arc[1])
            for edge in remove_edges:
                bnm.eraseEdge(edge[0], edge[1])
            bnm.addNodeWithId(current_latent_id)
            bnm.addArc(current_latent_id, latent_position[0][0])
            bnm.addArc(current_latent_id, latent_position[0][1])
            if len(direct_edges) > 0:
                bnm = update_cpdag(bnm, latents, [direct_edges[0][0], direct_edges[0][1]], max_node_id)
            # create a bn from bnm
            bn_from_cpdag(bn, bnm, latents, max_node_id)
            arcs_current = bn.arcs()
            changed_arcs = set(arcs) ^ set(arcs_current)
            changed_arcs = list(changed_arcs)
            for arc in changed_arcs:
                rev = arc[::-1]
                if rev in changed_arcs:
                    changed_arcs.remove(rev)
                    if rev in arcs:
                        arcs_labeled[arcs.index(rev)][0] = arc
                        arcs[arcs.index(rev)] = arc
                        arcs_labeled.sort()
                        arcs.sort()
                    else:
                        arcs_labeled[arcs.index(arc)][0] = rev
                        arcs[arcs.index(arc)] = rev
                        arcs_labeled.sort()
                        arcs.sort()
            # update the labels:
            # first check the triangles removed while updating the bn
            removed_triangles = []
            for item in triangles:
                if item not in tri.find_triangles(bn):
                    trial = list(item)
                    trial.sort()
                    removed_triangles.append(trial)
            # then update the labels for the arcs in the removed triangles
            for triangle in removed_triangles:
                if set(triangle) != {node_id1, node_id2, node_id3}:
                    if triangle not in checked_triangles:
                        top1, bottom1, middle1 = tri.ordered_triple(triangle[0], triangle[1], triangle[2], bn,
                                                                    triangles)
                        if (top1, bottom1) in arcs:
                            arcs_labeled[arcs.index((top1, bottom1))][1] -= 1
                        elif (bottom1, top1) in arcs:
                            arcs_labeled[arcs.index((bottom1, top1))][1] -= 1
                        if (top1, middle1) in arcs:
                            arcs_labeled[arcs.index((top1, middle1))][1] -= 1
                        elif (middle1, top1) in arcs:
                            arcs_labeled[arcs.index((middle1, top1))][1] -= 1
                        if (middle1, bottom1) in arcs:
                            arcs_labeled[arcs.index((middle1, bottom1))][1] -= 1
                        elif (bottom1, middle1) in arcs:
                            arcs_labeled[arcs.index((bottom1, middle1))][1] -= 1
            # then update the labels for the remaining arc in the latent triangle
            remove_links = remove_arcs + remove_edges
            keep_link = tuple(set(remove_links[0]) ^ set(remove_links[1]))
            if keep_link in arcs:
                if keep_link in arcs_current:
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][1] -= 1
                else:
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][1] -= 1
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][0] = (keep_link[1], keep_link[0])
                    arcs[arcs.index((keep_link[0], keep_link[1]))] = (keep_link[1], keep_link[0])
                    arcs_labeled.sort()
                    arcs.sort()
            else:
                if keep_link not in arcs_current:
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][1] -= 1
                else:
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][1] -= 1
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][0] = (keep_link[0], keep_link[1])
                    arcs[arcs.index((keep_link[1], keep_link[0]))] = (keep_link[0], keep_link[1])
                    arcs_labeled.sort()
                    arcs.sort()
            # delete the removed arcs from the arcs_labeled
            rl = []
            for link in remove_links:
                if link in arcs:
                    rl.append(link)
                else:
                    rl.append((link[1], link[0]))
            first = arcs_labeled[arcs.index((rl[0][0], rl[0][1]))]
            second = arcs_labeled[arcs.index((rl[1][0], rl[1][1]))]
            arcs_labeled.remove(first)
            arcs_labeled.remove(second)
            # update the arcs list
            arcs.remove((rl[0][0], rl[0][1]))
            arcs.remove((rl[1][0], rl[1][1]))
        else:
            # update the labels
            try:
                arcs_labeled[arcs.index((top, bottom))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((bottom, top))][0] = (top, bottom)
                arcs[arcs.index((bottom, top))] = (top, bottom)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((top, bottom))][1] -= 1
            try:
                arcs_labeled[arcs.index((top, middle))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((middle, top))][0] = (top, middle)
                arcs[arcs.index((middle, top))] = (top, middle)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((top, middle))][1] -= 1
            try:
                arcs_labeled[arcs.index((middle, bottom))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((bottom, middle))][0] = (middle, bottom)
                arcs[arcs.index((bottom, middle))] = (middle, bottom)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((middle, bottom))][1] -= 1
    checked_triangles.append([node_id1, node_id2, node_id3])
    return bn, bnm


def updater_parental(pairs, node_id1, node_id2, node_id3, bn, bnm, chi2_threshold, log_threshold, latents,
                     latent_positions, real_positions, learner, triangles, checked_triangles, arcs, arcs_labeled,
                     max_node_id, already_checked=None, already_found=None):
    if already_found is None:
        already_found = []
    if already_checked is None:
        already_checked = []
    top, bottom, middle = tri.ordered_triple(node_id1, node_id2, node_id3, bn, triangles)
    # check if we used the parents checking method (= 1),
    # or we used the Mixed Graph structure (= 0), or none of them (= 0), to detect the latent position
    check_method = 0
    method_success = 0
    # if triangle is not made because of a latent variable
    if not pairs:
        # update the labels
        try:
            arcs_labeled[arcs.index((top, bottom))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((bottom, top))][0] = (top, bottom)
            arcs[arcs.index((bottom, top))] = (top, bottom)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((top, bottom))][1] -= 1
        try:
            arcs_labeled[arcs.index((top, middle))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((middle, top))][0] = (top, middle)
            arcs[arcs.index((middle, top))] = (top, middle)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((top, middle))][1] -= 1
        try:
            arcs_labeled[arcs.index((middle, bottom))][1] -= 1
        except ValueError:
            arcs_labeled[arcs.index((bottom, middle))][0] = (middle, bottom)
            arcs[arcs.index((bottom, middle))] = (middle, bottom)
            arcs_labeled.sort()
            arcs.sort()
            arcs_labeled[arcs.index((middle, bottom))][1] -= 1
    # if the triangle is a latent triangle
    else:
        lf = latent_finder(pairs, [node_id1, node_id2, node_id3], learner, triangles,
                           already_checked, already_found, bn, bnm, chi2_threshold, log_threshold, max_node_id)
        latent_position = lf[0]
        found_pair = lf[1]
        if latent_position:
            check_method = 1
            remove_arcs = []
            remove_edges = []
            direct_edges = []
            arcsm = bnm.arcs()
            lp = latent_position[0]
            fp = found_pair[0]
            for pp in [lp, fp]:
                if bnm.existsEdge(pp[0], pp[1]):
                    remove_edges.append(pp)
                elif pp in arcsm:
                    remove_arcs.append(pp)
                else:
                    remove_arcs.append((pp[1], pp[0]))
            bottom_node = list(set(lp) & set(fp))
            kp0 = list(fp)
            kp0.remove(bottom_node[0])
            kp1 = list(lp)
            kp1.remove(bottom_node[0])
            kp = (kp0[0], kp1[0])
            if kp in arcsm:
                pass
            else:
                direct_edges.append(kp)
                # if (kp1[0], kp0[0]) in arcsm:
                #    remove_arcs.append((kp1[0], kp0[0]))
            latent_position2, remove_arcs2, remove_edges2, direct_edges2 = possible_structures(bnm, pairs,
                                                                                               [node_id1, node_id2,
                                                                                                node_id3])
            parent_method_correct = list(set(real_positions) & set(latent_position))
            mixed_graph_correct = list(set(real_positions) & set(latent_position2))
            if len(parent_method_correct) > 0:
                if len(mixed_graph_correct) == 0:
                    method_success = 2
                else:
                    method_success = 1
            elif len(mixed_graph_correct) > 0:
                method_success = -1

        else:
            latent_position, remove_arcs, remove_edges, direct_edges = possible_structures(bnm, pairs,
                                                                                           [node_id1, node_id2,
                                                                                            node_id3])
        # if the latent variable can be located
        if latent_position:
            latent_positions.append(tuple(sorted(latent_position[0])))
            latents_size = len(latents)
            current_latent_number = latents_size + 1
            latents.append("L{0}".format(current_latent_number))
            # add the latent variable to BN
            bn = gum.BayesNet(bn)
            bn.add("L{0}".format(current_latent_number))
            current_latent_id = max(bn.nodes())
            # update the mixed graph
            bnm = gum.MixedGraph(bnm)
            for arc in remove_arcs:
                bnm.eraseArc(arc[0], arc[1])
            for edge in remove_edges:
                bnm.eraseEdge(edge[0], edge[1])
            bnm.addNodeWithId(current_latent_id)
            bnm.addArc(current_latent_id, latent_position[0][0])
            bnm.addArc(current_latent_id, latent_position[0][1])
            if len(direct_edges) > 0:
                bnm = update_cpdag(bnm, latents, [direct_edges[0][0], direct_edges[0][1]], max_node_id)
            # create a bn from bnm
            bn_from_cpdag(bn, bnm, latents, max_node_id)
            arcs_current = bn.arcs()
            changed_arcs = set(arcs) ^ set(arcs_current)
            changed_arcs = list(changed_arcs)
            for arc in changed_arcs:
                rev = arc[::-1]
                if rev in changed_arcs:
                    changed_arcs.remove(rev)
                    if rev in arcs:
                        arcs_labeled[arcs.index(rev)][0] = arc
                        arcs[arcs.index(rev)] = arc
                        arcs_labeled.sort()
                        arcs.sort()
                    else:
                        arcs_labeled[arcs.index(arc)][0] = rev
                        arcs[arcs.index(arc)] = rev
                        arcs_labeled.sort()
                        arcs.sort()
            # update the labels:
            # first check the triangles removed while updating the bn
            removed_triangles = []
            for item in triangles:
                if item not in tri.find_triangles(bn):
                    trial = list(item)
                    trial.sort()
                    removed_triangles.append(trial)
            # then update the labels for the arcs in the removed triangles
            for triangle in removed_triangles:
                if set(triangle) != {node_id1, node_id2, node_id3}:
                    if triangle not in checked_triangles:
                        top1, bottom1, middle1 = tri.ordered_triple(triangle[0], triangle[1], triangle[2], bn,
                                                                    triangles)
                        if (top1, bottom1) in arcs:
                            arcs_labeled[arcs.index((top1, bottom1))][1] -= 1
                        elif (bottom1, top1) in arcs:
                            arcs_labeled[arcs.index((bottom1, top1))][1] -= 1
                        if (top1, middle1) in arcs:
                            arcs_labeled[arcs.index((top1, middle1))][1] -= 1
                        elif (middle1, top1) in arcs:
                            arcs_labeled[arcs.index((middle1, top1))][1] -= 1
                        if (middle1, bottom1) in arcs:
                            arcs_labeled[arcs.index((middle1, bottom1))][1] -= 1
                        elif (bottom1, middle1) in arcs:
                            arcs_labeled[arcs.index((bottom1, middle1))][1] -= 1
            # then update the labels for the remaining arc in the latent triangle
            remove_links = remove_arcs + remove_edges
            keep_link = tuple(set(remove_links[0]) ^ set(remove_links[1]))
            if keep_link in arcs:
                if keep_link in arcs_current:
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][1] -= 1
                else:
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][1] -= 1
                    arcs_labeled[arcs.index((keep_link[0], keep_link[1]))][0] = (keep_link[1], keep_link[0])
                    arcs[arcs.index((keep_link[0], keep_link[1]))] = (keep_link[1], keep_link[0])
                    arcs_labeled.sort()
                    arcs.sort()
            else:
                if keep_link not in arcs_current:
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][1] -= 1
                else:
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][1] -= 1
                    arcs_labeled[arcs.index((keep_link[1], keep_link[0]))][0] = (keep_link[0], keep_link[1])
                    arcs[arcs.index((keep_link[1], keep_link[0]))] = (keep_link[0], keep_link[1])
                    arcs_labeled.sort()
                    arcs.sort()
            # delete the removed arcs from the arcs_labeled
            rl = []
            for link in remove_links:
                if link in arcs:
                    rl.append(link)
                else:
                    rl.append((link[1], link[0]))
            first = arcs_labeled[arcs.index((rl[0][0], rl[0][1]))]
            second = arcs_labeled[arcs.index((rl[1][0], rl[1][1]))]
            arcs_labeled.remove(first)
            arcs_labeled.remove(second)
            # update the arcs list
            arcs.remove((rl[0][0], rl[0][1]))
            arcs.remove((rl[1][0], rl[1][1]))
        else:
            # update the labels
            try:
                arcs_labeled[arcs.index((top, bottom))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((bottom, top))][0] = (top, bottom)
                arcs[arcs.index((bottom, top))] = (top, bottom)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((top, bottom))][1] -= 1
            try:
                arcs_labeled[arcs.index((top, middle))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((middle, top))][0] = (top, middle)
                arcs[arcs.index((middle, top))] = (top, middle)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((top, middle))][1] -= 1
            try:
                arcs_labeled[arcs.index((middle, bottom))][1] -= 1
            except ValueError:
                arcs_labeled[arcs.index((bottom, middle))][0] = (middle, bottom)
                arcs[arcs.index((bottom, middle))] = (middle, bottom)
                arcs_labeled.sort()
                arcs.sort()
                arcs_labeled[arcs.index((middle, bottom))][1] -= 1
    checked_triangles.append([node_id1, node_id2, node_id3])
    return bn, bnm, check_method, method_success


# update the checklist and the success list for the parents method
def update_method_checking_parameters(latents, triangle, method_success, check_list, success_list):
    latent_index = 0
    for latent_pair in latents:
        if latent_pair[0] in triangle and latent_pair[1] in triangle:
            check_list[latent_index] = 1
            if method_success != 0:
                success_list[latent_index] = method_success
        latent_index += 1


# update the final mixed graph with adding the latent variables in right order for the comparison section
def add_latents(bnm, real_nodes, real_positions, latent_positions_sorted, max_node_id, first_possible):
    for pair in latent_positions_sorted:
        bnm.eraseArc(pair[0], pair[1])
        bnm.eraseArc(pair[1], pair[0])
        common_nodes = list(set(pair) & set(real_nodes))
        current_nodes = list(bnm.nodes())
        if pair in real_positions:
            lat_id = real_positions.index(pair) + max_node_id + 1
            bnm.addNodeWithId(lat_id)
            bnm.addArc(lat_id, pair[0])
            bnm.addArc(lat_id, pair[1])
        elif len(common_nodes) == 1:
            real_pair = [item for item in real_positions if common_nodes[0] in item]
            if real_pair[0] in latent_positions_sorted:
                bnm.addNodeWithId(first_possible)
                bnm.addArc(first_possible, pair[0])
                bnm.addArc(first_possible, pair[1])
                first_possible += 1
            else:
                lat_id = real_positions.index(real_pair[0]) + max_node_id + 1
                if lat_id not in current_nodes:
                    bnm.addNodeWithId(lat_id)
                bnm.addArc(lat_id, pair[0])
                bnm.addArc(lat_id, pair[1])
        elif len(common_nodes) == 2:
            real_pair1 = [item for item in real_positions if common_nodes[0] in item]
            real_pair2 = [item for item in real_positions if common_nodes[1] in item]
            if real_pair1[0] in latent_positions_sorted and real_pair2[0] in latent_positions_sorted:
                bnm.addNodeWithId(first_possible)
                bnm.addArc(first_possible, pair[0])
                bnm.addArc(first_possible, pair[1])
                first_possible += 1
            elif real_pair1[0] in latent_positions_sorted and real_pair2[0] not in latent_positions_sorted:
                lat_id = real_positions.index(real_pair2[0]) + max_node_id + 1
                if lat_id not in current_nodes:
                    bnm.addNodeWithId(lat_id)
                bnm.addArc(lat_id, pair[0])
                bnm.addArc(lat_id, pair[1])
            elif real_pair1[0] not in latent_positions_sorted and real_pair2[0] in latent_positions_sorted:
                lat_id = real_positions.index(real_pair1[0]) + max_node_id + 1
                if lat_id not in current_nodes:
                    bnm.addNodeWithId(lat_id)
                bnm.addArc(lat_id, pair[0])
                bnm.addArc(lat_id, pair[1])
            else:
                lat_id1 = real_positions.index(real_pair1[0]) + max_node_id + 1
                if lat_id1 not in current_nodes:
                    bnm.addNodeWithId(lat_id1)
                bnm.addArc(lat_id1, common_nodes[0])
                lat_id2 = real_positions.index(real_pair2[0]) + max_node_id + 1
                if lat_id2 not in current_nodes:
                    bnm.addNodeWithId(lat_id2)
                bnm.addArc(lat_id2, common_nodes[1])
        else:
            bnm.addNodeWithId(first_possible)
            bnm.addArc(first_possible, pair[0])
            bnm.addArc(first_possible, pair[1])
            first_possible += 1


# find latent variable's position based on the score comparison
def latent_finder(pairs, triangle, learner, triangles, already_checked, already_found, bn, bnm, chi2_threshold,
                  log_threshold, max_node_id):
    # count of findable latent variable
    count = 0
    changed_graph = 0
    position = []
    found_pair = []
    already_checked.append(triangle)
    bn_temp = gum.BayesNet(bn)
    triangles_temp = triangles.copy()
    for pair in pairs:
        middle_node = list(set(triangle) ^ set(pair))
        parents = list(bnm.parents(middle_node[0]) - set(pair))
        if parents:
            for parent in parents:
                if parent <= max_node_id:
                    if {middle_node[0], parent, pair[0]} not in triangles_temp:
                        try:
                            bn_temp.addArc(parent, pair[0])
                            changed_graph = 1
                        except:
                            bn_temp.addArc(pair[0], parent)
                            changed_graph = 2
                        triangles_temp.append({middle_node[0], parent, pair[0]})
                    new_pairs0 = bayesnet.pair_finder(middle_node[0], parent, pair[0], learner, bn_temp,
                                                      triangles_temp, chi2_threshold, log_threshold, max_node_id)
                    if changed_graph == 1:
                        bn_temp.eraseArc(parent, pair[0])
                        changed_graph = 0
                    if changed_graph == 2:
                        bn_temp.eraseArc(pair[0], parent)
                        changed_graph = 0
                    if ((new_pairs0 == [(parent, pair[0])] or new_pairs0 == [(pair[0], parent)])
                            and (tuple(sorted((middle_node[0], pair[0]))) not in position)):
                        count += 1
                        position.append(tuple(sorted((middle_node[0], pair[0]))))
                        found_pair.append(pair)
                    # elif len(new_pairs0) > 1:
                    #     print(f'more than a pair found for the parent {parent}'
                    #           f'of middle node {middle_node[0]} and node {pair[0]}')
                    if {middle_node[0], parent, pair[1]} not in triangles_temp:
                        try:
                            bn_temp.addArc(parent, pair[1])
                            changed_graph = 1
                        except:
                            bn_temp.addArc(pair[1], parent)
                            changed_graph = 2
                        triangles_temp.append({middle_node[0], parent, pair[1]})
                    new_pairs1 = bayesnet.pair_finder(middle_node[0], parent, pair[1], learner, bn_temp, triangles_temp,
                                                      chi2_threshold, log_threshold, max_node_id)
                    if changed_graph == 1:
                        bn_temp.eraseArc(parent, pair[1])
                        changed_graph = 0
                    if changed_graph == 2:
                        bn_temp.eraseArc(pair[1], parent)
                        changed_graph = 0
                    if ((new_pairs1 == [(parent, pair[1])] or new_pairs1 == [(pair[1], parent)])
                            and (tuple(sorted((middle_node[0], pair[1]))) not in position)):
                        count += 1
                        position.append(tuple(sorted((middle_node[0], pair[1]))))
                        found_pair.append(pair)
                    # elif len(new_pairs1) > 1:
                    #     print(f'more than a pair found for the parent {parent}'
                    #           f'of middle node {middle_node[0]} and node {pair[1]}')
    if count == 1:
        return [position, found_pair]
    elif count == 2:
        new_count = 0
        new_position = []
        new_pairs = []
        already_found_positions = []
        for el in already_found:
            already_found_positions.append(el[0])
        new_p = list(set(position) & set(already_found_positions))
        if new_p:
            new_f = []
            for ele in already_found:
                if ele[0] == new_p[0]:
                    new_f.append(ele[1])
            return [new_p, new_f]
        else:
            already_found.append([position[0], found_pair[0]])
            already_found.append([position[1], found_pair[1]])
            for pos_pair in position:
                for tr in triangles:
                    trl = list(tr)
                    trl.sort()
                    if pos_pair[0] in tr and pos_pair[1] in tr and trl not in already_checked:
                        new_pairs3 = bayesnet.pair_finder(trl[0], trl[1], trl[2], learner, bn, triangles,
                                                          chi2_threshold, log_threshold, max_node_id)
                        res = latent_finder(new_pairs3, trl, learner, triangles, already_checked,
                                            already_found, bn, bnm, chi2_threshold, log_threshold, max_node_id)
                        if len(res[0]) == 1 and res[0][0] == pos_pair:
                            new_count += 1
                            new_position.append(res[0][0])
                            new_pairs.append(res[1][0])
            if new_count == 1:
                return [new_position, new_pairs]
            else:
                return [new_position, new_pairs]
    else:
        return [position, found_pair]


# check if two nodes are connected in a graph
def is_connected(graph, node_id1, node_id2):
    if node_id2 in graph.parents(node_id1) or node_id2 in graph.children(node_id1):
        return True
    else:
        return False


# check if there is a collider on the node or not?
def is_vstructure(graph, node_id):
    parents = list(graph.parents(node_id))
    parent_pairs = list(combinations(parents, 2))
    for pair in parent_pairs:
        if not is_connected(graph, pair[0], pair[1]):
            return True
    return False


# update the remove_edges and remove_arcs list for the structure_finder
def remover(pair, edges, arcs, remove_arcs, remove_edges):
    if pair in edges or (pair[1], pair[0]) in edges:
        remove_edges.append(pair)
    if pair in arcs:
        remove_arcs.append(pair)
    if (pair[1], pair[0]) in arcs:
        remove_arcs.append((pair[1], pair[0]))


# find the required changes to the graph based on the v-structures on the long pairs of the triangles
def structure_finder(graph, pairs, triangle):
    arcs = list(graph.arcs())
    edges = list(graph.edges())
    # Latent variable position
    latent_position = []
    # Arcs to remove
    remove_arcs = []
    # Edges to remove
    remove_edges = []
    # Edges to direct
    direct_edges = []
    # count of possible position for latent variable
    count = 0
    for pair in pairs:
        # create a copy of the CPDAG
        mixed_graph = gum.MixedGraph(graph)
        # remove the pair (long arc of the triangle) from the CPDAG
        mixed_graph.eraseArc(pair[0], pair[1])
        mixed_graph.eraseArc(pair[1], pair[0])
        third = list(set(triangle) - set(pair))
        # if only one node of the pair is a collider , then we distinguish the latent variable's position
        if is_vstructure(mixed_graph, pair[0]) and not is_vstructure(mixed_graph, pair[1]):
            latent_position.append((pair[0], third[0]))
            remover(pair, edges, arcs, remove_arcs, remove_edges)
            pair2 = (pair[1], third[0])
            if pair2 not in arcs:
                direct_edges.append(pair2)
            count += 1
        if is_vstructure(mixed_graph, pair[1]) and not is_vstructure(mixed_graph, pair[0]):
            latent_position.append((pair[1], third[0]))
            remover(pair, edges, arcs, remove_arcs, remove_edges)
            pair2 = (pair[0], third[0])
            if pair2 not in arcs:
                direct_edges.append(pair2)
            count += 1
    # check if we found exactly one possible position for latent variable
    if count == 1:
        latent_position = [tuple(sorted(x)) for x in latent_position]
        lp = latent_position[0]
        remover(lp, edges, arcs, remove_arcs, remove_edges)
        return latent_position, remove_arcs, remove_edges, direct_edges
    else:
        latent_position = []
        remove_arcs = []
        remove_edges = []
        direct_edges = []
        return latent_position, remove_arcs, remove_edges, direct_edges
