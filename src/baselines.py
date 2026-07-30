"""
Baseline methods for comparison:
1. Random: randomly add edges
2. Greedy-BC: greedily add edge that maximizes delta BC
3. Degree-based: add edge connecting to highest degree nodes
4. Betweenness-path heuristic: add edge to put target on new paths
"""

import networkx as nx
import numpy as np
from typing import List, Tuple, Optional
import random


def compute_bc_target(G: nx.Graph, target: int, normalized: bool = True) -> float:
    bc = nx.betweenness_centrality(G, normalized=normalized)
    return bc.get(target, 0.0)


def random_edge_addition(
    G: nx.Graph,
    target_node: int,
    budget: int,
    seed: Optional[int] = None,
) -> Tuple[nx.Graph, float, float, List]:
    """Add edges randomly (uniformly from non-edges)."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    G_opt = G.copy()
    initial_bc = compute_bc_target(G_opt, target_node)
    added_edges = []

    non_edges = list(nx.non_edges(G_opt))
    random.shuffle(non_edges)

    for i in range(min(budget, len(non_edges))):
        u, v = non_edges[i]
        G_opt.add_edge(u, v)
        added_edges.append((u, v))

    final_bc = compute_bc_target(G_opt, target_node)
    return G_opt, initial_bc, final_bc, added_edges


def greedy_bc_addition(
    G: nx.Graph,
    target_node: int,
    budget: int,
) -> Tuple[nx.Graph, float, float, List]:
    """
    Greedy: at each step, add the edge that maximally increases BC(target).
    This is the oracle greedy baseline - computationally expensive.
    """
    G_opt = G.copy()
    initial_bc = compute_bc_target(G_opt, target_node)
    added_edges = []

    for _ in range(budget):
        non_edges = list(nx.non_edges(G_opt))
        if not non_edges:
            break

        best_edge = None
        best_bc = compute_bc_target(G_opt, target_node)

        for u, v in non_edges:
            G_temp = G_opt.copy()
            G_temp.add_edge(u, v)
            bc = compute_bc_target(G_temp, target_node)
            if bc > best_bc:
                best_bc = bc
                best_edge = (u, v)

        if best_edge is None:
            # If no improvement, pick randomly
            best_edge = random.choice(non_edges)

        G_opt.add_edge(*best_edge)
        added_edges.append(best_edge)

    final_bc = compute_bc_target(G_opt, target_node)
    return G_opt, initial_bc, final_bc, added_edges


def degree_heuristic(
    G: nx.Graph,
    target_node: int,
    budget: int,
) -> Tuple[nx.Graph, float, float, List]:
    """
    Heuristic: connect target node to highest-degree non-neighbors,
    then connect high-degree nodes to each other.
    Rationale: target on more shortest paths → higher BC.
    """
    G_opt = G.copy()
    initial_bc = compute_bc_target(G_opt, target_node)
    added_edges = []
    nodes = sorted(G_opt.nodes())
    degrees = dict(G_opt.degree())

    for _ in range(budget):
        non_edges = list(nx.non_edges(G_opt))
        if not non_edges:
            break

        # Priority: edges involving target to high-degree nodes
        target_non_neighbors = [
            (u if v == target_node else v)
            for u, v in non_edges
            if target_node in (u, v)
        ]

        if target_non_neighbors:
            # Connect target to highest-degree non-neighbor
            best = max(target_non_neighbors, key=lambda x: degrees.get(x, 0))
            edge = (target_node, best)
        else:
            # Connect two high-degree non-adjacent nodes
            non_edges_sorted = sorted(
                non_edges,
                key=lambda e: degrees.get(e[0], 0) + degrees.get(e[1], 0),
                reverse=True,
            )
            edge = non_edges_sorted[0]

        G_opt.add_edge(*edge)
        added_edges.append(edge)
        degrees = dict(G_opt.degree())  # update degrees

    final_bc = compute_bc_target(G_opt, target_node)
    return G_opt, initial_bc, final_bc, added_edges


def local_bc_improvement(
    G: nx.Graph,
    target_node: int,
    budget: int,
    k_candidates: int = 20,
) -> Tuple[nx.Graph, float, float, List]:
    """
    Faster greedy: only consider k_candidates promising edges.
    Promising = edges involving nodes at distance 2 from target.
    """
    G_opt = G.copy()
    initial_bc = compute_bc_target(G_opt, target_node)
    added_edges = []

    for _ in range(budget):
        # Find nodes at distance 1-3 from target
        try:
            lengths = nx.single_source_shortest_path_length(G_opt, target_node, cutoff=3)
            nearby = set(lengths.keys())
        except Exception:
            nearby = set(G_opt.nodes())

        non_edges = [
            (u, v) for u, v in nx.non_edges(G_opt)
            if u in nearby or v in nearby
        ]

        if not non_edges:
            non_edges = list(nx.non_edges(G_opt))
        if not non_edges:
            break

        # Sample candidates
        candidates = random.sample(non_edges, min(k_candidates, len(non_edges)))

        best_edge = None
        best_bc = compute_bc_target(G_opt, target_node)

        for u, v in candidates:
            G_temp = G_opt.copy()
            G_temp.add_edge(u, v)
            bc = compute_bc_target(G_temp, target_node)
            if bc > best_bc:
                best_bc = bc
                best_edge = (u, v)

        if best_edge is None:
            best_edge = random.choice(non_edges)

        G_opt.add_edge(*best_edge)
        added_edges.append(best_edge)

    final_bc = compute_bc_target(G_opt, target_node)
    return G_opt, initial_bc, final_bc, added_edges


def run_all_baselines(
    G: nx.Graph,
    target_node: int,
    budget: int,
    seed: int = 42,
    fast: bool = False,
) -> dict:
    """
    Run all baseline methods and return results dict.
    fast=True uses local heuristic instead of exact greedy.
    """
    results = {}

    _, init_bc, final_bc, edges = random_edge_addition(G, target_node, budget, seed=seed)
    results["random"] = {
        "initial_bc": init_bc,
        "final_bc": final_bc,
        "improvement": final_bc - init_bc,
        "relative_improvement": (final_bc - init_bc) / max(init_bc, final_bc, 1e-6) if init_bc > 1e-9 else final_bc,
        "edges": edges,
    }

    _, init_bc, final_bc, edges = degree_heuristic(G, target_node, budget)
    results["degree_heuristic"] = {
        "initial_bc": init_bc,
        "final_bc": final_bc,
        "improvement": final_bc - init_bc,
        "relative_improvement": (final_bc - init_bc) / max(init_bc, final_bc, 1e-6) if init_bc > 1e-9 else final_bc,
        "edges": edges,
    }

    if fast:
        _, init_bc, final_bc, edges = local_bc_improvement(G, target_node, budget)
        results["local_greedy"] = {
            "initial_bc": init_bc,
            "final_bc": final_bc,
            "improvement": final_bc - init_bc,
            "relative_improvement": (final_bc - init_bc) / max(init_bc, final_bc, 1e-6) if init_bc > 1e-9 else final_bc,
            "edges": edges,
        }
    else:
        _, init_bc, final_bc, edges = greedy_bc_addition(G, target_node, budget)
        results["greedy_exact"] = {
            "initial_bc": init_bc,
            "final_bc": final_bc,
            "improvement": final_bc - init_bc,
            "relative_improvement": (final_bc - init_bc) / max(init_bc, final_bc, 1e-6) if init_bc > 1e-9 else final_bc,
            "edges": edges,
        }

    return results
