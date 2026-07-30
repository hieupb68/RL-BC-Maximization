"""
Budget sensitivity: train one model per budget k, then evaluate.
Each model is trained with the matching budget so results are fair.
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def train_for_budget(budget, device, n_episodes=5000, seed=42, save_dir=None):
    """Train a dedicated model for a specific budget k."""
    import torch
    from src.train import train

    if save_dir is None:
        save_dir = f"results/budget_k{budget}"
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, "model.pt")
    if os.path.exists(model_path):
        logger.info(f"Budget k={budget}: model already exists at {model_path}, skipping training.")
        return model_path

    logger.info(f"Training model for budget k={budget} ({n_episodes} episodes)...")
    train(
        n_episodes=n_episodes,
        budget=budget,
        graph_sizes=[20, 30, 40, 50],
        n_graphs_per_size=50,
        hidden_channels=64,
        num_gnn_layers=3,
        gnn_type="sage",
        lr=3e-4,
        seed=seed,
        device=device,
        save_dir=save_dir,
        log_every=200,
        eval_every=500,
    )
    return model_path


def evaluate_budget(budget, model_path, device, n_graphs=20, seed=55555):
    """Evaluate RL + baselines at a given budget using the matched model."""
    import torch
    from src.gnn import build_model
    from src.agent import PPOAgent
    from src.evaluate import evaluate_agent_on_graph
    from src.baselines import local_bc_improvement, degree_heuristic
    from src.environment import compute_bc
    from src.data_utils import generate_barabasi_albert, select_target_node

    model = build_model(num_node_features=5, hidden_channels=64, gnn_type="sage")
    agent = PPOAgent(model=model, device=device)
    agent.load(model_path)
    agent.model.eval()

    rl_vals, greedy_vals, degree_vals = [], [], []

    for i in range(n_graphs):
        g_seed = seed + i
        G = generate_barabasi_albert(50, m=2, seed=g_seed)
        target = select_target_node(G, strategy="low_bc", seed=g_seed)
        init_bc = compute_bc(G, target)
        if init_bc < 1e-9:
            continue

        # RL
        try:
            res = evaluate_agent_on_graph(agent, G, target, budget, n_runs=3, device=device)
            rl_vals.append(res["mean_rel_improvement"] * 100)
        except Exception as e:
            logger.warning(f"RL eval failed: {e}")

        # Local Greedy
        try:
            _, _, final_bc, _ = local_bc_improvement(G, target, budget)
            greedy_vals.append((final_bc - init_bc) / init_bc * 100)
        except Exception as e:
            logger.warning(f"Greedy eval failed: {e}")

        # Degree Heuristic
        try:
            _, _, final_bc, _ = degree_heuristic(G, target, budget)
            degree_vals.append((final_bc - init_bc) / init_bc * 100)
        except Exception as e:
            logger.warning(f"Degree eval failed: {e}")

    result = {
        "rl":     {"mean": float(np.mean(rl_vals))     if rl_vals     else 0,
                   "std":  float(np.std(rl_vals))      if rl_vals     else 0},
        "greedy": {"mean": float(np.mean(greedy_vals)) if greedy_vals else 0,
                   "std":  float(np.std(greedy_vals))  if greedy_vals else 0},
        "degree": {"mean": float(np.mean(degree_vals)) if degree_vals else 0,
                   "std":  float(np.std(degree_vals))  if degree_vals else 0},
    }
    logger.info(f"Budget k={budget}: RL {result['rl']['mean']:+.1f}% ± {result['rl']['std']:.1f}% | "
                f"Greedy {result['greedy']['mean']:+.1f}% | Degree {result['degree']['mean']:+.1f}%")
    return result


def run_budget_sensitivity(
    budgets=(3, 5, 7, 10),
    device="auto",
    n_episodes=5000,
    n_graphs=20,
    seed=42,
):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    agg = {}
    for b in budgets:
        if b == 5:
            # Reuse the already-trained main model
            model_path = "results/train/model.pt"
            if not os.path.exists(model_path):
                model_path = train_for_budget(b, device, n_episodes=n_episodes, seed=seed)
        else:
            model_path = train_for_budget(b, device, n_episodes=n_episodes, seed=seed)

        agg[b] = evaluate_budget(b, model_path, device, n_graphs=n_graphs, seed=55555)

    os.makedirs("results", exist_ok=True)
    with open("results/budget_sensitivity.json", "w") as f:
        json.dump(agg, f, indent=2)
    logger.info("Saved results/budget_sensitivity.json")

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 11})

    COLORS = {"rl": "#2166ac", "greedy": "#d6604d", "degree": "#4dac26"}
    LABELS = {"rl": "RL-BCM (Ours)", "greedy": "Local Greedy", "degree": "Degree Heuristic"}

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.array(sorted(agg.keys()))
    for method in ["rl", "greedy", "degree"]:
        means = [agg[b][method]["mean"] for b in x]
        stds  = [agg[b][method]["std"]  for b in x]
        ax.plot(x, means, "o-", color=COLORS[method], label=LABELS[method], linewidth=2, markersize=7)
        ax.fill_between(x,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.15, color=COLORS[method])

    ax.set_xlabel("Budget $k$ (number of added edges)")
    ax.set_ylabel("Relative BC Improvement (%)")
    ax.set_title("Effect of Budget on BC Improvement\n(BA Graphs, $n=50$, matched training)")
    ax.set_xticks(x)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("results/figures/budget_sensitivity.pdf")
    plt.savefig("results/figures/budget_sensitivity.png")
    plt.close()
    logger.info("Budget sensitivity plot saved")

    # Also copy to paper/figures
    import shutil
    os.makedirs("paper/figures", exist_ok=True)
    shutil.copy("results/figures/budget_sensitivity.pdf", "paper/figures/budget_sensitivity.pdf")
    shutil.copy("results/figures/budget_sensitivity.png", "paper/figures/budget_sensitivity.png")
    logger.info("Figures copied to paper/figures/")

    return agg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", nargs="+", type=int, default=[3, 5, 7, 10])
    parser.add_argument("--n_episodes", type=int, default=5000)
    parser.add_argument("--n_graphs",   type=int, default=20)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    run_budget_sensitivity(
        budgets=args.budgets,
        n_episodes=args.n_episodes,
        n_graphs=args.n_graphs,
        seed=args.seed,
    )
