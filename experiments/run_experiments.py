"""
Main experiment runner.
Trains the RL agent and evaluates against all baselines.
Run from project root: python experiments/run_experiments.py
"""

import os
import sys
import json
import time
import logging
import argparse
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import train, set_seed
from src.evaluate import (
    run_full_evaluation, evaluate_scalability, load_trained_agent
)
from src.data_utils import build_test_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/experiment.log"),
    ]
)
logger = logging.getLogger(__name__)


def main(args):
    os.makedirs("results", exist_ok=True)
    set_seed(args.seed)

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    #Phase 1: Training
    if args.skip_train and os.path.exists("results/train/model.pt"):
        logger.info("Skipping training, loading existing model...")
    else:
        logger.info("=" * 60)
        logger.info("PHASE 1: Training RL Agent")
        logger.info("=" * 60)
        t0 = time.time()
        history = train(
            n_episodes=args.n_episodes,
            budget=args.budget,
            hidden_channels=args.hidden,
            gnn_type=args.gnn_type,
            num_gnn_layers=args.gnn_layers,
            lr=args.lr,
            seed=args.seed,
            save_dir="results/train",
            graph_sizes=args.train_sizes,
            n_graphs_per_size=args.n_train_graphs,
            log_every=200,
            eval_every=500,
            device=device,
        )
        logger.info(f"Training done in {time.time() - t0:.1f}s")

        # Quick training summary
        recent = history["relative_improvements"][-200:]
        logger.info(
            f"Final training performance: "
            f"{np.mean(recent)*100:.2f}% ± {np.std(recent)*100:.2f}% rel. improvement"
        )

    #Phase 2: Load model
    agent = load_trained_agent(
        "results/train/model.pt",
        hidden_channels=args.hidden,
        gnn_type=args.gnn_type,
        num_gnn_layers=args.gnn_layers,
        device=device,
    )

    #Phase 3: Build test dataset
    logger.info("=" * 60)
    logger.info("PHASE 2: Building test dataset")
    logger.info("=" * 60)
    test_dataset = build_test_dataset(
        sizes=args.test_sizes,
        n_per_config=args.n_test_graphs,
        seed_base=args.seed + 100000,
    )
    for gtype, data in test_dataset.items():
        logger.info(f"  {gtype}: {len(data)} test instances")

    #Phase 4: Main evaluation
    logger.info("=" * 60)
    logger.info("PHASE 3: Main evaluation")
    logger.info("=" * 60)
    t0 = time.time()
    main_results = run_full_evaluation(
        agent=agent,
        test_dataset=test_dataset,
        budget=args.budget,
        n_runs_rl=3,
        use_exact_greedy=args.exact_greedy,
        device=device,
        save_path="results/main_results.json",
    )
    logger.info(f"Main evaluation done in {time.time() - t0:.1f}s")

    #Phase 5: Scalability study
    logger.info("=" * 60)
    logger.info("PHASE 4: Scalability study")
    logger.info("=" * 60)
    for gtype in ["ER", "BA", "WS"]:
        scalability_results = evaluate_scalability(
            agent=agent,
            graph_type=gtype,
            sizes=args.scale_sizes,
            n_per_size=args.n_scale_graphs,
            budget=args.budget,
            device=device,
            save_path=f"results/scalability_{gtype}.json",
        )

    #Phase 6: Ablation study
    if args.run_ablation:
        logger.info("=" * 60)
        logger.info("PHASE 5: Ablation study")
        logger.info("=" * 60)
        run_ablation(args, device, test_dataset)

    #Summary
    logger.info("=" * 60)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 60)
    print_summary(main_results)


def run_ablation(args, device, test_dataset):
    """Ablation study: different GNN types and budgets."""
    ablation_results = {}

    configs = [
        {"name": "RL-SAGE-3L", "gnn_type": "sage", "gnn_layers": 3},
        {"name": "RL-GAT-3L",  "gnn_type": "gat",  "gnn_layers": 3},
        {"name": "RL-SAGE-2L", "gnn_type": "sage", "gnn_layers": 2},
    ]

    for cfg in configs:
        logger.info(f"Ablation: {cfg['name']}")
        save_dir = f"results/ablation_{cfg['name']}"

        if not os.path.exists(f"{save_dir}/model.pt"):
            train(
                n_episodes=args.n_episodes // 2,
                budget=args.budget,
                hidden_channels=args.hidden,
                gnn_type=cfg["gnn_type"],
                num_gnn_layers=cfg["gnn_layers"],
                lr=args.lr,
                seed=args.seed,
                save_dir=save_dir,
                graph_sizes=args.train_sizes,
                n_graphs_per_size=args.n_train_graphs // 2,
                log_every=500,
                device=device,
            )

        agent = load_trained_agent(
            f"{save_dir}/model.pt",
            hidden_channels=args.hidden,
            gnn_type=cfg["gnn_type"],
            num_gnn_layers=cfg["gnn_layers"],
            device=device,
        )

        # Evaluate on BA only for speed
        results = run_full_evaluation(
            agent=agent,
            test_dataset={"BA": test_dataset.get("BA", [])[:50]},
            budget=args.budget,
            n_runs_rl=1,
            device=device,
        )
        ablation_results[cfg["name"]] = results

    with open("results/ablation_results.json", "w") as f:
        json.dump(ablation_results, f, indent=2)
    logger.info("Ablation results saved to results/ablation_results.json")


def print_summary(results: dict):
    """Print a formatted summary table."""
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY: Mean Relative BC Improvement (%)")
    print("=" * 70)

    all_methods = set()
    for gtype_results in results.values():
        all_methods.update(gtype_results.keys())
    all_methods = sorted(all_methods)

    header = f"{'Graph Type':12s}" + "".join(f"{m:22s}" for m in all_methods)
    print(header)
    print("-" * len(header))

    for gtype, gtype_results in sorted(results.items()):
        row = f"{gtype:12s}"
        for method in all_methods:
            if method in gtype_results:
                s = gtype_results[method]
                row += f"{s['mean_rel_improvement']*100:+7.2f}%±{s['std_rel_improvement']*100:.2f}%  "
            else:
                row += f"{'N/A':22s}"
        print(row)

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL-BCM Experiments")

    # Training
    parser.add_argument("--n_episodes", type=int, default=5000)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--gnn_type", type=str, default="sage")
    parser.add_argument("--gnn_layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_sizes", type=int, nargs="+", default=[20, 30, 40, 50])
    parser.add_argument("--n_train_graphs", type=int, default=50)

    # Evaluation
    parser.add_argument("--test_sizes", type=int, nargs="+", default=[30, 50, 80, 100])
    parser.add_argument("--n_test_graphs", type=int, default=15)
    parser.add_argument("--scale_sizes", type=int, nargs="+", default=[20, 40, 60, 80, 100, 150])
    parser.add_argument("--n_scale_graphs", type=int, default=10)
    parser.add_argument("--exact_greedy", action="store_true")

    # Other
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--run_ablation", action="store_true")

    args = parser.parse_args()
    main(args)
