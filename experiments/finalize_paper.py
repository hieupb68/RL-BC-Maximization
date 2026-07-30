"""
Finalize the paper: fill in actual results, generate figures, compile tables.
Run after run_experiments.py completes.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def generate_full_table(results_path="results/main_results.json",
                        output_path="paper/table_main.tex"):
    """Generate LaTeX table with actual numbers."""
    if not os.path.exists(results_path):
        logger.error(f"Results not found: {results_path}")
        return

    with open(results_path) as f:
        results = json.load(f)

    graph_types = sorted(results.keys())
    method_order = ["rl_agent", "local_greedy", "degree_heuristic", "random"]
    method_labels = {
        "rl_agent":         "\\textbf{RL-BCM (Ours)}",
        "local_greedy":     "Local Greedy",
        "degree_heuristic": "Degree Heuristic",
        "random":           "Random",
    }
    methods = [m for m in method_order if any(m in results.get(g, {}) for g in graph_types)]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mean relative BC improvement (\%) $\pm$ standard deviation on held-out test graphs.")
    lines.append(r"Best result per graph type in \textbf{bold}. Budget $k=5$.}")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\small")

    col_spec = "l" + "c" * len(graph_types)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    lines.append("Method & " + " & ".join(graph_types) + r" \\")
    lines.append(r"\midrule")

    for method in methods:
        row_vals = []
        for gtype in graph_types:
            if gtype in results and method in results[gtype]:
                s = results[gtype][method]
                mean = s["mean_rel_improvement"] * 100
                std = s["std_rel_improvement"] * 100
                # Determine if best
                all_means = [
                    results[gtype][m]["mean_rel_improvement"] * 100
                    for m in methods if m in results.get(gtype, {})
                ]
                is_best = abs(mean - max(all_means)) < 1e-9
                val_str = f"{mean:+.1f}\\%$\\pm${std:.1f}\\%"
                if is_best:
                    val_str = r"\textbf{" + val_str + "}"
                row_vals.append(val_str)
            else:
                row_vals.append("--")

        label = method_labels.get(method, method)
        lines.append(label + " & " + " & ".join(row_vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved main table to {output_path}")
    print("\n".join(lines))


def generate_ablation_table(ablation_path="results/ablation_results.json",
                             output_path="paper/table_ablation.tex"):
    """Generate ablation table."""
    if not os.path.exists(ablation_path):
        logger.warning("Ablation results not found, skipping")
        return

    with open(ablation_path) as f:
        results = json.load(f)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ablation study on BA graphs ($n=50$, $k=5$). RL-BCM with different GNN architectures.}")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lc}")
    lines.append(r"\toprule")
    lines.append(r"Variant & Rel.\ Improvement (\%) \\")
    lines.append(r"\midrule")

    for name, res in results.items():
        ba_res = res.get("BA", {})
        rl_res = ba_res.get("rl_agent", {})
        mean = rl_res.get("mean_rel_improvement", 0) * 100
        std = rl_res.get("std_rel_improvement", 0) * 100
        lines.append(f"{name} & ${mean:+.1f}\\pm{std:.1f}$ \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved ablation table to {output_path}")


def update_paper_numbers(results_path="results/main_results.json"):
    """Print key numbers to insert into paper text."""
    if not os.path.exists(results_path):
        return

    with open(results_path) as f:
        results = json.load(f)

    print("\n=== KEY NUMBERS FOR PAPER ===")
    for gtype, gresults in results.items():
        print(f"\n{gtype} graphs:")
        for method, stats in gresults.items():
            print(f"  {method}: {stats['mean_rel_improvement']*100:+.1f}% ± {stats['std_rel_improvement']*100:.1f}%")


def generate_scalability_table(scale_dir="results"):
    """Generate a scalability comparison table."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Scalability: BC improvement (\%) and runtime (s) vs.\ graph size $n$ on BA graphs.}")
    lines.append(r"\label{tab:scalability}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{rcccc}")
    lines.append(r"\toprule")
    lines.append(r"$n$ & RL-BCM Impr.\ & RL-BCM Time (s) & L.Greedy Impr.\ & L.Greedy Time (s) \\")
    lines.append(r"\midrule")

    path = os.path.join(scale_dir, "scalability_BA.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        for n in sorted(int(k) for k in data.keys()):
            d = data[str(n)]
            lines.append(
                f"{n} & "
                f"${d['rl_mean_impr']*100:.1f}\\%$ & "
                f"${d['rl_mean_time']:.3f}$ & "
                f"${d['greedy_mean_impr']*100:.1f}\\%$ & "
                f"${d['greedy_mean_time']:.3f}$ \\\\"
            )
    else:
        lines.append(r"-- & -- & -- & -- & -- \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    output_path = "paper/table_scalability.tex"
    os.makedirs("paper", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"Saved scalability table to {output_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    generate_full_table()
    generate_ablation_table()
    generate_scalability_table()
    update_paper_numbers()

    # Generate figures
    from experiments.plot_results import generate_all
    generate_all()

    print("\nPaper finalization complete!")
    print("Files in paper/:")
    for f in os.listdir("paper"):
        print(f"  {f}")
