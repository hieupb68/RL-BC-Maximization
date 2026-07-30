"""
Post-processing: run after main experiments complete.
1. Generate all figures
2. Generate all tables
3. Run budget sensitivity
4. Run real-data evaluation
5. Print summary for paper
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def check_results_ready():
    needed = [
        "results/main_results.json",
        "results/train/model.pt",
        "results/train/training_history.json",
    ]
    for f in needed:
        if not os.path.exists(f):
            logger.error(f"Missing: {f}")
            return False
    return True


def main():
    if not check_results_ready():
        logger.error("Main results not ready. Run experiments/run_experiments.py first.")
        return

    os.makedirs("paper", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Generate figures
    logger.info("Generating figures...")
    from experiments.plot_results import generate_all
    generate_all()

    # 2. Generate tables
    logger.info("Generating tables...")
    from experiments.finalize_paper import (
        generate_full_table, generate_scalability_table, update_paper_numbers
    )
    generate_full_table()
    generate_scalability_table()
    update_paper_numbers()

    # 3. Budget sensitivity
    logger.info("Running budget sensitivity analysis...")
    from experiments.budget_sensitivity import run_budget_sensitivity
    run_budget_sensitivity(device=device)

    # 4. Real-world data evaluation
    logger.info("Running real-world data evaluation...")
    from experiments.eval_real_data import run_real_data_eval, generate_real_data_table
    run_real_data_eval(device=device)
    generate_real_data_table()

    # 5. Copy figures to paper directory
    logger.info("Copying figures to paper/...")
    import shutil
    figures_dir = "paper/figures"
    os.makedirs(figures_dir, exist_ok=True)
    for fname in os.listdir("results/figures"):
        if fname.endswith((".pdf", ".png")):
            shutil.copy(f"results/figures/{fname}", f"{figures_dir}/{fname}")
    logger.info(f"Figures in {figures_dir}: {os.listdir(figures_dir)}")

    # 6. Print complete results summary
    print_full_summary()


def print_full_summary():
    """Print formatted summary of all results."""
    print("\n" + "="*80)
    print("COMPLETE RESULTS SUMMARY")
    print("="*80)

    if os.path.exists("results/main_results.json"):
        with open("results/main_results.json") as f:
            main = json.load(f)
        print("\nMAIN COMPARISON (Relative BC Improvement %, ±std):")
        method_order = ["rl_agent", "local_greedy", "degree_heuristic", "random"]
        method_names = {"rl_agent": "RL-BCM", "local_greedy": "Local Greedy",
                        "degree_heuristic": "Degree Heuristic", "random": "Random"}
        for gtype in sorted(main.keys()):
            print(f"\n  {gtype} graphs:")
            for m in method_order:
                if m in main[gtype]:
                    s = main[gtype][m]
                    print(f"    {method_names.get(m,m):20s}: {s['mean_rel_improvement']*100:+8.1f}% ± {s['std_rel_improvement']*100:.1f}%")

    if os.path.exists("results/scalability_BA.json"):
        with open("results/scalability_BA.json") as f:
            scale = json.load(f)
        print("\nSCALABILITY (BA graphs, RL-BCM vs Local Greedy):")
        for n in sorted(int(k) for k in scale.keys()):
            d = scale[str(n)]
            print(f"  n={n:4d}: RL {d['rl_mean_impr']*100:+6.1f}% in {d['rl_mean_time']:.3f}s | "
                  f"Greedy {d['greedy_mean_impr']*100:+6.1f}% in {d['greedy_mean_time']:.3f}s")

    if os.path.exists("results/budget_sensitivity.json"):
        with open("results/budget_sensitivity.json") as f:
            budget = json.load(f)
        print("\nBUDGET SENSITIVITY (BA, n=50):")
        for b in sorted(int(k) for k in budget.keys()):
            d = budget[str(b)]
            print(f"  k={b}: RL {d['rl']['mean']:+6.1f}% | "
                  f"Greedy {d['greedy']['mean']:+6.1f}% | "
                  f"Degree {d['degree']['mean']:+6.1f}%")

    if os.path.exists("results/real_data_results.json"):
        with open("results/real_data_results.json") as f:
            real = json.load(f)
        print("\nREAL-WORLD DATA:")
        for ds, res in real.items():
            print(f"  {ds}:")
            for m, s in res.items():
                print(f"    {m:20s}: {s['mean_rel_improvement']*100:+8.1f}% ± {s['std_rel_improvement']*100:.1f}%")

    print("\n" + "="*80)
    print("Files generated:")
    for root, dirs, files in os.walk("paper"):
        for f in files:
            print(f"  paper/{f}")
    for root, dirs, files in os.walk("results/figures"):
        for f in files:
            print(f"  results/figures/{f}")
    print("="*80)


if __name__ == "__main__":
    main()
