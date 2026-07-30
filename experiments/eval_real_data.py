"""
Evaluate RL-BCM on real-world SNAP subgraphs.
Run after main experiments complete.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def run_real_data_eval(
    model_path="results/train/model.pt",
    data_dir="data",
    budget=5,
    n_subgraphs=20,
    subgraph_size=80,
    device="auto",
):
    import torch
    from src.evaluate import load_trained_agent, evaluate_agent_on_graph
    from src.baselines import run_all_baselines
    from src.data_utils import load_snap_graph, extract_subgraph, select_target_node

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load agent
    agent = load_trained_agent(model_path, device=device)

    datasets = ["email-eu-core", "ca-grqc"]
    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\nEvaluating on {dataset_name}...")
        G_full = load_snap_graph(dataset_name, data_dir=data_dir)

        if G_full is None:
            logger.warning(f"Could not load {dataset_name}, skipping")
            continue

        results = {"rl_agent": [], "local_greedy": [], "degree_heuristic": [], "random": []}

        for i in range(n_subgraphs):
            seed = 42 + i * 100
            G = extract_subgraph(G_full, target_size=subgraph_size, seed=seed, method="bfs")
            if G.number_of_nodes() < 20:
                continue

            target = select_target_node(G, strategy="low_bc", seed=seed)

            try:
                rl_res = evaluate_agent_on_graph(agent, G, target, budget, n_runs=3, device=device)
                results["rl_agent"].append(rl_res["mean_rel_improvement"])
            except Exception as e:
                logger.warning(f"RL failed: {e}")

            try:
                baseline_res = run_all_baselines(G, target, budget, fast=True)
                for method in ["local_greedy", "degree_heuristic", "random"]:
                    if method in baseline_res:
                        results[method].append(baseline_res[method]["relative_improvement"])
            except Exception as e:
                logger.warning(f"Baseline failed: {e}")

            if (i + 1) % 5 == 0:
                logger.info(f"  {i+1}/{n_subgraphs} subgraphs done")

        # Aggregate
        agg = {}
        for method, vals in results.items():
            if vals:
                agg[method] = {
                    "mean_rel_improvement": float(np.mean(vals)),
                    "std_rel_improvement": float(np.std(vals)),
                    "n": len(vals),
                }

        all_results[dataset_name] = agg
        logger.info(f"Results for {dataset_name}:")
        for method, stats in agg.items():
            logger.info(f"  {method}: {stats['mean_rel_improvement']*100:+.1f}% ± {stats['std_rel_improvement']*100:.1f}%")

    with open("results/real_data_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved results/real_data_results.json")
    return all_results


def generate_real_data_table(path="results/real_data_results.json"):
    """Generate LaTeX table for real-world results."""
    if not os.path.exists(path):
        logger.warning("Real data results not found")
        return

    with open(path) as f:
        results = json.load(f)

    dataset_labels = {
        "email-eu-core": "email-Eu-core",
        "ca-grqc": "ca-GrQc",
    }
    method_order = ["rl_agent", "local_greedy", "degree_heuristic", "random"]
    method_labels = {
        "rl_agent": "\\textbf{RL-BCM}",
        "local_greedy": "Local Greedy",
        "degree_heuristic": "Degree Heuristic",
        "random": "Random",
    }

    datasets = [d for d in dataset_labels if d in results]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Relative BC improvement (\%) on real-world SNAP networks (80-node subgraphs, $k=5$).}",
        r"\label{tab:real_data}",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(datasets) + "}",
        r"\toprule",
        "Method & " + " & ".join(dataset_labels[d] for d in datasets) + r" \\",
        r"\midrule",
    ]

    for method in method_order:
        row = [method_labels.get(method, method)]
        for ds in datasets:
            if method in results.get(ds, {}):
                s = results[ds][method]
                row.append(f"${s['mean_rel_improvement']*100:+.1f}\\pm{s['std_rel_improvement']*100:.1f}$")
            else:
                row.append("--")
        lines.append(" & ".join(row) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    os.makedirs("paper", exist_ok=True)
    with open("paper/table_real_data.tex", "w") as f:
        f.write("\n".join(lines))
    logger.info("Saved paper/table_real_data.tex")
    print("\n".join(lines))


if __name__ == "__main__":
    run_real_data_eval()
    generate_real_data_table()
