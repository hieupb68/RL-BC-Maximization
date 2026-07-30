# RL-BCM: Reinforcement Learning for Betweenness Centrality Maximization

Code for the paper *"RL-BCM: A Graph Neural Network Approach to Betweenness Centrality Maximization via Reinforcement Learning"* (CSoNet 2026).

## Problem

Given a graph G and a target node v*, add at most k edges to maximize the betweenness centrality BC(v*). This NP-hard problem is formulated as an MDP and solved with PPO + GraphSAGE.

## Setup

```bash
pip install -r requirements.txt
```

PyTorch Geometric requires separate installation depending on your CUDA version. See [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## Usage

### Training

```bash
python -m src.train --n_episodes 5000 --budget 5 --gnn_type sage --save_dir results/train
```

### Full experiment pipeline

```bash
python experiments/run_experiments.py --n_episodes 5000 --budget 5
```

This runs training, evaluation on synthetic graphs (ER, BA, WS), scalability analysis, and optionally ablation studies (`--run_ablation`).

### Post-processing (figures + tables)

```bash
python experiments/post_process.py
```

### Real-world data evaluation

```bash
python experiments/eval_real_data.py
```

Evaluates on SNAP network subgraphs (email-Eu-core, ca-GrQc). Downloads datasets automatically.

### Budget sensitivity

```bash
python experiments/budget_sensitivity.py --budgets 3 5 7 10
```

## Project structure

```
src/
  environment.py   - Gymnasium MDP environment for BC maximization
  gnn.py           - GraphSAGE/GAT encoders + policy network
  agent.py         - PPO agent with GAE
  train.py         - Training loop
  evaluate.py      - Evaluation pipeline
  baselines.py     - Baseline methods (random, greedy, degree heuristic)
  data_utils.py    - Graph generators and SNAP dataset loading

experiments/
  run_experiments.py     - Main experiment runner
  plot_results.py        - Figure generation
  eval_real_data.py      - Real-world network evaluation
  budget_sensitivity.py  - Budget k sensitivity analysis
  finalize_paper.py      - LaTeX table generation
  post_process.py        - Full post-processing pipeline
```

## Key hyperparameters

| Parameter | Value |
|-----------|-------|
| GNN encoder | GraphSAGE, 3 layers, d=64 |
| RL algorithm | PPO (clip=0.2, GAE lambda=0.95) |
| Learning rate | 3e-4 (Adam) |
| Training episodes | 5000 |
| Edge budget k | 5 (default) |
| Training graph sizes | n in {20, 30, 40, 50} |
| Reward | Dense normalized: (BC_new - BC_old) / BC_initial |

## Citation

```bibtex
@inproceedings{rlbcm2026,
  title={RL-BCM: A Graph Neural Network Approach to Betweenness Centrality Maximization via Reinforcement Learning},
  booktitle={Proc. Int. Conf. Computational Social Networks (CSoNet)},
  year={2026}
}
```
