"""
Evaluation pipeline: compare RL agent against all baselines.
Produces structured results dict for reporting.
"""

import os
import time
import random
import numpy as np
import networkx as nx
import json
from typing import List, Tuple, Dict, Optional
import logging

from src.environment import BCMaximizationEnv, compute_bc
from src.gnn import build_model
from src.agent import PPOAgent
from src.baselines import run_all_baselines
from src.train import run_episode, set_seed

logger = logging.getLogger(__name__)


def evaluate_agent_on_graph(
    agent: PPOAgent,
    G: nx.Graph,
    target_node: int,
    budget: int,
    n_runs: int = 5,
    device: str = "cpu",
) -> Dict:
    """Evaluate RL agent on a single graph (multiple runs for variance)."""
    improvements = []
    rel_improvements = []
    final_bcs = []

    for run in range(n_runs):
        env = BCMaximizationEnv(graph=G, target_node=target_node, budget=budget)
        ep_info = run_episode(env, agent, train=False, deterministic=(run == 0))
        improvements.append(ep_info["improvement"])
        rel_improvements.append(ep_info["relative_improvement"])
        final_bcs.append(ep_info["bc_final"])

    initial_bc = compute_bc(G, target_node)
    return {
        "initial_bc": initial_bc,
        "mean_final_bc": np.mean(final_bcs),
        "best_final_bc": np.max(final_bcs),
        "mean_improvement": np.mean(improvements),
        "mean_rel_improvement": np.mean(rel_improvements),
        "std_rel_improvement": np.std(rel_improvements),
    }


def run_full_evaluation(
    agent: PPOAgent,
    test_dataset: Dict[str, List[Tuple[nx.Graph, int, str]]],
    budget: int = 5,
    n_runs_rl: int = 3,
    use_exact_greedy: bool = False,
    device: str = "cpu",
    save_path: Optional[str] = None,
) -> Dict:
    """
    Full comparative evaluation across all graph types.
    Returns nested dict: results[graph_type][method] → stats
    """
    all_results = {}

    for gtype, data in test_dataset.items():
        logger.info(f"Evaluating on {gtype} graphs ({len(data)} instances)...")
        type_results = {
            "rl_agent": [],
            "random": [],
            "degree_heuristic": [],
        }
        if use_exact_greedy:
            type_results["greedy_exact"] = []
        else:
            type_results["local_greedy"] = []

        for i, (G, target, name) in enumerate(data):
            if i % 20 == 0:
                logger.info(f"  {i}/{len(data)}")

            # RL agent
            try:
                rl_res = evaluate_agent_on_graph(
                    agent, G, target, budget, n_runs=n_runs_rl, device=device
                )
                type_results["rl_agent"].append(rl_res)
            except Exception as e:
                logger.warning(f"RL failed on {name}: {e}")

            # Baselines
            try:
                baseline_res = run_all_baselines(
                    G, target, budget,
                    fast=not use_exact_greedy
                )
                for method, res in baseline_res.items():
                    if method in type_results:
                        type_results[method].append(res)
            except Exception as e:
                logger.warning(f"Baseline failed on {name}: {e}")

        # Aggregate per graph type
        all_results[gtype] = {}
        for method, results_list in type_results.items():
            if not results_list:
                continue
            rel_imprs = []
            for r in results_list:
                key = "mean_rel_improvement" if "mean_rel_improvement" in r else "relative_improvement"
                rel_imprs.append(r.get(key, 0.0))
            init_bcs = [r.get("initial_bc", 0) for r in results_list]
            final_bcs_key = "mean_final_bc" if "mean_final_bc" in results_list[0] else "final_bc"
            final_bcs = [r.get(final_bcs_key, 0) for r in results_list]

            all_results[gtype][method] = {
                "mean_rel_improvement": float(np.mean(rel_imprs)),
                "std_rel_improvement": float(np.std(rel_imprs)),
                "median_rel_improvement": float(np.median(rel_imprs)),
                "mean_initial_bc": float(np.mean(init_bcs)),
                "mean_final_bc": float(np.mean(final_bcs)),
                "n_instances": len(results_list),
                "all_rel_improvements": [float(x) for x in rel_imprs],
            }

        logger.info(f"  Results for {gtype}:")
        for method, stats in all_results[gtype].items():
            logger.info(
                f"    {method:20s}: {stats['mean_rel_improvement']*100:+6.2f}% ± "
                f"{stats['std_rel_improvement']*100:.2f}%"
            )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        logger.info(f"Results saved to {save_path}")

    return all_results


def evaluate_scalability(
    agent: PPOAgent,
    graph_type: str = "BA",
    sizes: List[int] = [20, 30, 50, 80, 100, 150, 200],
    n_per_size: int = 10,
    budget: int = 5,
    device: str = "cpu",
    save_path: Optional[str] = None,
) -> Dict:
    """Evaluate how performance scales with graph size."""
    from src.data_utils import (
        generate_erdos_renyi, generate_barabasi_albert,
        generate_watts_strogatz, select_target_node
    )

    results = {}

    for n in sizes:
        logger.info(f"Scalability test: n={n}")
        rl_imprs = []
        greedy_imprs = []
        rl_times = []
        greedy_times = []

        for i in range(n_per_size):
            seed = 12345 + n * 100 + i
            try:
                if graph_type == "BA":
                    G = generate_barabasi_albert(n, m=2, seed=seed)
                elif graph_type == "ER":
                    G = generate_erdos_renyi(n, p=0.1, seed=seed)
                else:
                    G = generate_watts_strogatz(n, k=4, p=0.1, seed=seed)

                target = select_target_node(G, strategy="low_bc", seed=seed)

                # RL timing
                t0 = time.time()
                env = BCMaximizationEnv(graph=G, target_node=target, budget=budget)
                ep = run_episode(env, agent, train=False, deterministic=True)
                rl_times.append(time.time() - t0)
                rl_imprs.append(ep["relative_improvement"])

                # Greedy (local) timing
                from src.baselines import local_bc_improvement
                t0 = time.time()
                _, _, final_bc, _ = local_bc_improvement(G, target, budget)
                greedy_times.append(time.time() - t0)
                init_bc = compute_bc(G, target)
                greedy_imprs.append((final_bc - init_bc) / max(init_bc, 1e-9))

            except Exception as e:
                logger.warning(f"  Error at n={n}, i={i}: {e}")

        results[n] = {
            "n": n,
            "rl_mean_impr": float(np.mean(rl_imprs)) if rl_imprs else 0,
            "rl_std_impr": float(np.std(rl_imprs)) if rl_imprs else 0,
            "rl_mean_time": float(np.mean(rl_times)) if rl_times else 0,
            "greedy_mean_impr": float(np.mean(greedy_imprs)) if greedy_imprs else 0,
            "greedy_mean_time": float(np.mean(greedy_times)) if greedy_times else 0,
        }
        logger.info(
            f"  n={n}: RL {results[n]['rl_mean_impr']*100:.2f}% in {results[n]['rl_mean_time']:.3f}s | "
            f"Greedy {results[n]['greedy_mean_impr']*100:.2f}% in {results[n]['greedy_mean_time']:.3f}s"
        )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)

    return results


def load_trained_agent(
    model_path: str,
    num_node_features: int = 5,
    hidden_channels: int = 64,
    gnn_type: str = "sage",
    num_gnn_layers: int = 3,
    device: str = "auto",
) -> PPOAgent:
    """Load a trained agent from checkpoint."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(
        num_node_features=num_node_features,
        hidden_channels=hidden_channels,
        gnn_type=gnn_type,
        num_gnn_layers=num_gnn_layers,
    )
    agent = PPOAgent(model=model, device=device)
    agent.load(model_path)
    logger.info(f"Loaded agent from {model_path}")
    return agent


# Fix missing import
import torch
