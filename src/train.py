"""
Training loop for the RL agent.
Trains on a distribution of graphs, each episode uses a fresh graph.
"""

import os
import time
import random
import numpy as np
import torch
import networkx as nx
from typing import List, Tuple, Optional, Dict
import json
import logging

from src.environment import BCMaximizationEnv
from src.gnn import build_model
from src.agent import PPOAgent
from src.data_utils import build_training_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def run_episode(
    env: BCMaximizationEnv,
    agent: PPOAgent,
    train: bool = True,
    deterministic: bool = False,
) -> Dict:
    """Run one episode, collecting experience."""
    obs, _ = env.reset()
    episode_reward = 0.0
    episode_steps = 0
    transitions = []

    while True:
        nf = obs["node_features"]
        adj = obs["adj"]
        vm = obs["valid_mask"]
        ti = env.target_idx

        action, log_prob, value = agent.select_action(
            nf, adj, vm, ti, deterministic=deterministic
        )

        next_obs, reward, done, truncated, info = env.step(action)

        if train:
            agent.store(nf, adj, vm, action, log_prob, reward, value, done, ti)

        episode_reward += reward
        episode_steps += 1
        obs = next_obs

        if done or truncated:
            break

    return {
        "reward": episode_reward,
        "steps": episode_steps,
        "bc_final": env.current_bc,
        "bc_initial": env.initial_bc,
        "improvement": env.get_improvement(),
        "relative_improvement": env.get_relative_improvement(),
    }


def train(
    # Training config
    n_episodes: int = 2000,
    update_every: int = 10,   # update policy every N episodes
    budget: int = 5,
    # Graph config
    graph_sizes: List[int] = [20, 30, 40, 50],
    n_graphs_per_size: int = 50,
    # Model config
    hidden_channels: int = 64,
    num_gnn_layers: int = 3,
    gnn_type: str = "sage",
    # PPO config
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    entropy_coef: float = 0.01,
    n_epochs: int = 4,
    # Other
    seed: int = 42,
    device: str = "auto",
    save_dir: str = "results",
    log_every: int = 100,
    eval_every: int = 200,
    dense_reward: bool = True,
) -> Dict:
    """Main training function."""
    set_seed(seed)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    os.makedirs(save_dir, exist_ok=True)

    # Build training dataset
    logger.info("Building training dataset...")
    dataset = build_training_dataset(
        sizes=graph_sizes,
        n_per_config=n_graphs_per_size,
        seed_base=seed,
    )
    logger.info(f"Training dataset: {len(dataset)} graphs")

    # Build model and agent
    model = build_model(
        num_node_features=5,
        hidden_channels=hidden_channels,
        gnn_type=gnn_type,
        num_gnn_layers=num_gnn_layers,
    )
    agent = PPOAgent(
        model=model,
        lr=lr,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_epsilon=clip_epsilon,
        entropy_coef=entropy_coef,
        n_epochs=n_epochs,
        device=device,
    )

    history = {
        "episode_rewards": [],
        "improvements": [],
        "relative_improvements": [],
        "losses": [],
        "eval_scores": [],
    }

    rng = random.Random(seed)
    start_time = time.time()

    for episode in range(1, n_episodes + 1):
        # Sample a random graph from dataset
        G, target, name = rng.choice(dataset)

        env = BCMaximizationEnv(
            graph=G,
            target_node=target,
            budget=budget,
            dense_reward=dense_reward,
        )

        ep_info = run_episode(env, agent, train=True)

        history["episode_rewards"].append(ep_info["reward"])
        history["improvements"].append(ep_info["improvement"])
        history["relative_improvements"].append(ep_info["relative_improvement"])

        # Update policy
        if episode % update_every == 0:
            loss_info = agent.update()
            history["losses"].append(loss_info)

        # Logging
        if episode % log_every == 0:
            recent_rewards = history["episode_rewards"][-log_every:]
            recent_impr = history["relative_improvements"][-log_every:]
            elapsed = time.time() - start_time
            logger.info(
                f"Episode {episode}/{n_episodes} | "
                f"Reward: {np.mean(recent_rewards):.4f} ± {np.std(recent_rewards):.4f} | "
                f"Rel.Impr: {np.mean(recent_impr)*100:.2f}% | "
                f"Elapsed: {elapsed:.1f}s"
            )

        # Periodic evaluation on held-out graphs
        if episode % eval_every == 0:
            eval_score = quick_eval(agent, dataset[:50], budget, device)
            history["eval_scores"].append({"episode": episode, **eval_score})
            logger.info(
                f"  [Eval] Rel.Impr: {eval_score['mean_rel_improvement']*100:.2f}% ± "
                f"{eval_score['std_rel_improvement']*100:.2f}%"
            )

    # Save model
    model_path = os.path.join(save_dir, "model.pt")
    agent.save(model_path)
    logger.info(f"Model saved to {model_path}")

    # Save history
    history_path = os.path.join(save_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump({
            k: [float(x) if isinstance(x, (float, np.floating)) else x
                for x in v]
            for k, v in history.items()
        }, f, indent=2, default=str)

    total_time = time.time() - start_time
    logger.info(f"Training complete in {total_time:.1f}s")

    return history


def quick_eval(
    agent: PPOAgent,
    dataset: list,
    budget: int,
    device: str,
    n_samples: int = 50,
    seed: int = 0,
) -> Dict:
    """Quick evaluation on a subset of dataset."""
    rng = random.Random(seed)
    samples = rng.sample(dataset, min(n_samples, len(dataset)))

    rel_improvements = []
    for G, target, name in samples:
        env = BCMaximizationEnv(graph=G, target_node=target, budget=budget)
        ep_info = run_episode(env, agent, train=False, deterministic=True)
        rel_improvements.append(ep_info["relative_improvement"])

    return {
        "mean_rel_improvement": np.mean(rel_improvements),
        "std_rel_improvement": np.std(rel_improvements),
        "n_samples": len(samples),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=3000)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--gnn_type", type=str, default="sage", choices=["sage", "gat"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="results/train")
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 30, 40, 50])
    args = parser.parse_args()

    train(
        n_episodes=args.n_episodes,
        budget=args.budget,
        hidden_channels=args.hidden,
        gnn_type=args.gnn_type,
        lr=args.lr,
        seed=args.seed,
        save_dir=args.save_dir,
        graph_sizes=args.sizes,
    )
