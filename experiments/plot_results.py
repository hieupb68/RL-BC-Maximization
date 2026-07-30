"""
Generate publication-quality figures from experiment results.
Run after run_experiments.py completes.
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

COLORS = {
    "rl_agent":         "#2166ac",
    "greedy_exact":     "#d6604d",
    "local_greedy":     "#d6604d",
    "degree_heuristic": "#4dac26",
    "random":           "#999999",
}
LABELS = {
    "rl_agent":         "RL-BCM (Ours)",
    "greedy_exact":     "Greedy-BC",
    "local_greedy":     "Local Greedy",
    "degree_heuristic": "Degree Heuristic",
    "random":           "Random",
}
MARKERS = {
    "rl_agent": "o",
    "greedy_exact": "s",
    "local_greedy": "s",
    "degree_heuristic": "^",
    "random": "x",
}

os.makedirs("results/figures", exist_ok=True)


def plot_main_comparison(results_path: str = "results/main_results.json"):
    """Bar chart comparing methods across graph types."""
    with open(results_path) as f:
        results = json.load(f)

    graph_types = sorted(results.keys())
    all_methods = ["rl_agent", "greedy_exact", "local_greedy", "degree_heuristic", "random"]
    methods = [m for m in all_methods if any(m in results[g] for g in graph_types)]

    x = np.arange(len(graph_types))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for i, method in enumerate(methods):
        means = []
        errs = []
        for gtype in graph_types:
            if method in results[gtype]:
                s = results[gtype][method]
                means.append(s["mean_rel_improvement"] * 100)
                errs.append(s["std_rel_improvement"] * 100)
            else:
                means.append(0)
                errs.append(0)

        offset = (i - len(methods) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, means, width,
            label=LABELS.get(method, method),
            color=COLORS.get(method, "#333333"),
            alpha=0.85,
            yerr=errs,
            capsize=3,
            error_kw={"linewidth": 0.8},
        )

    ax.set_xlabel("Graph Type")
    ax.set_ylabel("Relative BC Improvement (%)")
    ax.set_title("Betweenness Centrality Improvement by Method and Graph Type")
    ax.set_xticks(x)
    ax.set_xticklabels(graph_types)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("results/figures/main_comparison.pdf")
    plt.savefig("results/figures/main_comparison.png")
    plt.close()
    print("Saved main_comparison")


def plot_scalability(
    scale_paths: dict = None,
):
    """Line plot of performance vs graph size."""
    if scale_paths is None:
        scale_paths = {
            "ER": "results/scalability_ER.json",
            "BA": "results/scalability_BA.json",
            "WS": "results/scalability_WS.json",
        }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)

    for ax, (gtype, path) in zip(axes, scale_paths.items()):
        if not os.path.exists(path):
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        with open(path) as f:
            data = json.load(f)

        sizes = sorted(int(k) for k in data.keys())
        rl_means = [data[str(n)]["rl_mean_impr"] * 100 for n in sizes]
        rl_stds = [data[str(n)]["rl_std_impr"] * 100 for n in sizes]
        gr_means = [data[str(n)]["greedy_mean_impr"] * 100 for n in sizes]

        ax.plot(sizes, rl_means, "o-", color=COLORS["rl_agent"], label="RL-BCM", linewidth=2, markersize=6)
        ax.fill_between(
            sizes,
            [m - s for m, s in zip(rl_means, rl_stds)],
            [m + s for m, s in zip(rl_means, rl_stds)],
            alpha=0.2, color=COLORS["rl_agent"]
        )
        ax.plot(sizes, gr_means, "s--", color=COLORS["local_greedy"], label="Local Greedy", linewidth=2, markersize=6)

        ax.set_title(f"{gtype} Graphs")
        ax.set_xlabel("Number of Nodes")
        ax.set_ylabel("Rel. BC Improvement (%)" if ax == axes[0] else "")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Scalability: Performance vs. Graph Size", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("results/figures/scalability.pdf")
    plt.savefig("results/figures/scalability.png")
    plt.close()
    print("Saved scalability")


def plot_training_curve(history_path: str = "results/train/training_history.json"):
    """Plot training reward curve."""
    if not os.path.exists(history_path):
        print("No training history found")
        return

    with open(history_path) as f:
        history = json.load(f)

    rel_imprs = [float(x) for x in history.get("relative_improvements", [])]
    if not rel_imprs:
        return

    # Smoothed curve
    window = 50
    smoothed = np.convolve(rel_imprs, np.ones(window) / window, mode="valid")
    episodes = np.arange(window // 2, len(rel_imprs) - window // 2 + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Raw + smoothed
    ax1.plot(rel_imprs, alpha=0.2, color=COLORS["rl_agent"], linewidth=0.5)
    ax1.plot(episodes, smoothed * 100, color=COLORS["rl_agent"], linewidth=2, label="Smoothed (w=50)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Relative BC Improvement (%)")
    ax1.set_title("Training Progress")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Eval scores
    eval_scores = history.get("eval_scores", [])
    if eval_scores and isinstance(eval_scores[0], dict):
        eval_eps = [e["episode"] for e in eval_scores]
        eval_means = [e.get("mean_rel_improvement", 0) * 100 for e in eval_scores]
        ax2.plot(eval_eps, eval_means, "o-", color=COLORS["rl_agent"], linewidth=2, markersize=6)
        ax2.set_xlabel("Episode")
        ax2.set_ylabel("Eval Relative Improvement (%)")
        ax2.set_title("Evaluation Performance")
        ax2.grid(alpha=0.3)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("results/figures/training_curve.pdf")
    plt.savefig("results/figures/training_curve.png")
    plt.close()
    print("Saved training_curve")


def plot_distribution(results_path: str = "results/main_results.json"):
    """Box plots of improvement distribution per graph type."""
    with open(results_path) as f:
        results = json.load(f)

    graph_types = sorted(results.keys())
    all_methods = ["rl_agent", "local_greedy", "degree_heuristic", "random"]
    methods = [m for m in all_methods if any(m in results[g] for g in graph_types)]

    fig, axes = plt.subplots(1, len(graph_types), figsize=(4 * len(graph_types), 5), sharey=True)
    if len(graph_types) == 1:
        axes = [axes]

    for ax, gtype in zip(axes, graph_types):
        data = []
        labels = []
        colors = []

        for method in methods:
            if method in results[gtype]:
                vals = results[gtype][method].get("all_rel_improvements", [])
                if vals:
                    data.append([v * 100 for v in vals])
                    labels.append(LABELS.get(method, method))
                    colors.append(COLORS.get(method, "#333333"))

        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False, vert=True)
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            for median in bp["medians"]:
                median.set_color("black")
                median.set_linewidth(2)

        ax.set_title(f"{gtype} Graphs")
        ax.set_ylabel("Relative BC Improvement (%)") if ax == axes[0] else None
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", rotation=15)

    plt.suptitle("Distribution of BC Improvements", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/figures/improvement_distribution.pdf")
    plt.savefig("results/figures/improvement_distribution.png")
    plt.close()
    print("Saved improvement_distribution")


def generate_latex_table(results_path: str = "results/main_results.json"):
    """Generate LaTeX table for the paper."""
    with open(results_path) as f:
        results = json.load(f)

    graph_types = sorted(results.keys())
    method_order = ["rl_agent", "greedy_exact", "local_greedy", "degree_heuristic", "random"]
    methods = [m for m in method_order if any(m in results[g] for g in graph_types)]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Mean relative BC improvement (\%) with standard deviation. "
                 r"Best result per graph type in \textbf{bold}.}")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\small")

    col_spec = "l" + "c" * len(graph_types)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    header = "Method & " + " & ".join(graph_types) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    for method in methods:
        row_vals = []
        method_means = {}
        for gtype in graph_types:
            if method in results[gtype]:
                s = results[gtype][method]
                method_means[gtype] = s["mean_rel_improvement"]

        # Find best per column
        for gtype in graph_types:
            if gtype not in method_means:
                row_vals.append("--")
                continue
            mean = method_means[gtype]
            std = results[gtype][method]["std_rel_improvement"]
            all_means = [
                results[gtype][m]["mean_rel_improvement"]
                for m in methods if m in results[gtype]
            ]
            is_best = mean == max(all_means)
            val_str = f"{mean*100:+.2f}$\\pm${std*100:.2f}"
            if is_best:
                val_str = r"\textbf{" + val_str + "}"
            row_vals.append(val_str)

        label = LABELS.get(method, method)
        line = label + " & " + " & ".join(row_vals) + r" \\"
        lines.append(line)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    latex = "\n".join(lines)
    with open("results/table_main.tex", "w") as f:
        f.write(latex)
    print("Saved results/table_main.tex")
    print(latex)
    return latex


def generate_all():
    """Generate all figures and tables."""
    print("Generating figures...")
    if os.path.exists("results/main_results.json"):
        plot_main_comparison()
        plot_distribution()
        generate_latex_table()

    plot_training_curve()
    plot_scalability()
    print("All figures generated in results/figures/")


if __name__ == "__main__":
    generate_all()
