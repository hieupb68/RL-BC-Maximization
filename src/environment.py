"""
BCM Environment: Betweenness Centrality Maximization as an MDP.
State: current graph G_t.
Action: add edge (u, v) not yet in E_t.
Reward: delta BC of target node v*.
"""

import gymnasium as gym
import numpy as np
import networkx as nx
from typing import Optional, Tuple, Dict, Any


def compute_bc(G: nx.Graph, target: int, normalized: bool = True) -> float:
    """Compute betweenness centrality for target node only (efficient)."""
    bc = nx.betweenness_centrality(G, normalized=normalized)
    return bc.get(target, 0.0)


def compute_bc_all(G: nx.Graph, normalized: bool = True) -> Dict:
    return nx.betweenness_centrality(G, normalized=normalized)


class BCMaximizationEnv(gym.Env):
    """
    Gymnasium environment for Betweenness Centrality Maximization.

    The agent sequentially adds edges to graph G to maximize BC(v*).
    Budget: at most `budget` edges can be added per episode.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        graph: nx.Graph,
        target_node: int,
        budget: int = 5,
        normalize_reward: bool = True,
        dense_reward: bool = True,
    ):
        super().__init__()
        self.original_graph = graph.copy()
        self.nodes = sorted(graph.nodes())
        self.n = len(self.nodes)
        self.node_to_idx = {v: i for i, v in enumerate(self.nodes)}
        self.idx_to_node = {i: v for i, v in enumerate(self.nodes)}
        self.target_node = target_node
        self.target_idx = self.node_to_idx[target_node]
        self.budget = budget
        self.normalize_reward = normalize_reward
        self.dense_reward = dense_reward

        # Action space: all pairs (i, j) with i < j → encoded as i*n + j
        # We use MultiDiscrete to select source + dest node
        self.action_space = gym.spaces.MultiDiscrete([self.n, self.n])
        # Observation: node features array [n, num_features]
        # Features: [degree_norm, is_target, bc_norm, clustering, dist_to_target_norm]
        self.num_node_features = 5
        self.observation_space = gym.spaces.Dict({
            "node_features": gym.spaces.Box(
                low=0.0, high=1.0,
                shape=(self.n, self.num_node_features),
                dtype=np.float32
            ),
            "adj": gym.spaces.Box(
                low=0.0, high=1.0,
                shape=(self.n, self.n),
                dtype=np.float32
            ),
            "valid_mask": gym.spaces.Box(
                low=0.0, high=1.0,
                shape=(self.n, self.n),
                dtype=np.float32
            ),
        })

        self.current_graph = None
        self.current_bc = None
        self.initial_bc = None
        self.steps_taken = 0

    def _node_features(self) -> np.ndarray:
        G = self.current_graph
        n = self.n
        feats = np.zeros((n, self.num_node_features), dtype=np.float32)

        degrees = dict(G.degree())
        max_deg = max(degrees.values()) if degrees else 1

        bc_all = compute_bc_all(G, normalized=True)
        clustering = nx.clustering(G)

        # BFS distances from target node
        try:
            lengths = nx.single_source_shortest_path_length(G, self.target_node)
            max_dist = max(lengths.values()) if lengths else 1
        except Exception:
            lengths = {}
            max_dist = 1

        for i, v in enumerate(self.nodes):
            feats[i, 0] = degrees.get(v, 0) / max(max_deg, 1)
            feats[i, 1] = 1.0 if v == self.target_node else 0.0
            feats[i, 2] = bc_all.get(v, 0.0)
            feats[i, 3] = clustering.get(v, 0.0)
            dist = lengths.get(v, max_dist + 1)
            feats[i, 4] = 1.0 - dist / max(max_dist + 1, 1)

        return feats

    def _adjacency(self) -> np.ndarray:
        return nx.to_numpy_array(
            self.current_graph, nodelist=self.nodes, dtype=np.float32
        )

    def _valid_mask(self) -> np.ndarray:
        """1 where edge (i,j) is a valid action (i≠j, not existing)."""
        adj = self._adjacency()
        mask = (1 - adj) * (1 - np.eye(self.n, dtype=np.float32))
        return mask

    def _get_obs(self) -> Dict:
        return {
            "node_features": self._node_features(),
            "adj": self._adjacency(),
            "valid_mask": self._valid_mask(),
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Dict, Dict]:
        super().reset(seed=seed)
        self.current_graph = self.original_graph.copy()
        self.steps_taken = 0
        self.initial_bc = compute_bc(self.current_graph, self.target_node)
        self.current_bc = self.initial_bc
        return self._get_obs(), {}

    def step(self, action) -> Tuple[Dict, float, bool, bool, Dict]:
        u_idx, v_idx = int(action[0]), int(action[1])
        u = self.idx_to_node[u_idx]
        v = self.idx_to_node[v_idx]

        # If action is invalid (self-loop or existing edge), penalize
        if u == v or self.current_graph.has_edge(u, v):
            reward = -0.01
            obs = self._get_obs()
            self.steps_taken += 1
            done = self.steps_taken >= self.budget
            return obs, reward, done, False, {
                "invalid": True,
                "bc": self.current_bc,
                "initial_bc": self.initial_bc,
                "improvement": self.current_bc - self.initial_bc,
                "steps": self.steps_taken,
            }

        self.current_graph.add_edge(u, v)
        self.steps_taken += 1

        new_bc = compute_bc(self.current_graph, self.target_node)

        if self.dense_reward:
            reward = float(new_bc - self.current_bc)
            if self.normalize_reward and self.initial_bc > 1e-9:
                reward = reward / self.initial_bc
        else:
            reward = 0.0

        self.current_bc = new_bc
        done = self.steps_taken >= self.budget

        if done and not self.dense_reward:
            reward = float(self.current_bc - self.initial_bc)
            if self.normalize_reward and self.initial_bc > 1e-9:
                reward /= self.initial_bc

        obs = self._get_obs()
        info = {
            "bc": self.current_bc,
            "initial_bc": self.initial_bc,
            "improvement": self.current_bc - self.initial_bc,
            "steps": self.steps_taken,
        }
        return obs, reward, done, False, info

    def get_valid_actions(self):
        """Return list of valid (u_idx, v_idx) pairs."""
        actions = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                u = self.idx_to_node[i]
                v = self.idx_to_node[j]
                if not self.current_graph.has_edge(u, v):
                    actions.append((i, j))
        return actions

    def get_final_bc(self) -> float:
        return compute_bc(self.current_graph, self.target_node)

    def get_improvement(self) -> float:
        return self.current_bc - self.initial_bc

    def get_relative_improvement(self) -> float:
        if self.initial_bc < 1e-9:
            # If initial BC=0, use absolute improvement relative to max possible BC
            n = self.n
            max_bc = 1.0  # normalized BC is in [0,1]
            return self.current_bc / max_bc
        return (self.current_bc - self.initial_bc) / self.initial_bc
