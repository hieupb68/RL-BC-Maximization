"""
PPO Agent for BCM.
Handles trajectory collection, advantage estimation, and policy updates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import deque

from src.gnn import BCMPolicyNetwork


class RolloutBuffer:
    """Stores trajectories for PPO updates."""

    def __init__(self):
        self.node_features = []
        self.adjs = []
        self.valid_masks = []
        self.actions = []       # (u_idx, v_idx) tuples
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.target_idxs = []

    def add(self, node_features, adj, valid_mask, action, log_prob, reward, value, done, target_idx):
        self.node_features.append(node_features)
        self.adjs.append(adj)
        self.valid_masks.append(valid_mask)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.target_idxs.append(target_idx)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    """
    Proximal Policy Optimization agent for BCM.
    Uses a GNN-based policy network with shared encoder.
    """

    def __init__(
        self,
        model: BCMPolicyNetwork,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs

        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.buffer = RolloutBuffer()

        self.total_updates = 0

    def select_action(
        self,
        node_features: np.ndarray,
        adj: np.ndarray,
        valid_mask: np.ndarray,
        target_idx: int,
        deterministic: bool = False,
    ) -> Tuple[Tuple[int, int], float, float]:
        """
        Select action using current policy.
        Returns: (action, log_prob, value)
        """
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            nf = torch.tensor(node_features, dtype=torch.float32).to(self.device)
            a = torch.tensor(adj, dtype=torch.float32).to(self.device)
            vm = torch.tensor(valid_mask, dtype=torch.float32).to(self.device)

            logits, value, _ = self.model(nf, a, vm, target_idx)

            n = nf.shape[0]
            flat_logits = logits.view(-1)  # [n*n]
            flat_mask = vm.view(-1)

            # Apply mask
            flat_logits = flat_logits + (1 - flat_mask) * (-1e9)

            if deterministic:
                flat_action = torch.argmax(flat_logits).item()
            else:
                probs = F.softmax(flat_logits, dim=0)
                dist = torch.distributions.Categorical(probs)
                flat_action = dist.sample().item()

            probs = F.softmax(flat_logits, dim=0)
            dist = torch.distributions.Categorical(probs)
            log_prob = dist.log_prob(torch.tensor(flat_action, device=self.device)).item()

            u_idx = flat_action // n
            v_idx = flat_action % n

        if was_training:
            self.model.train()
        return (u_idx, v_idx), log_prob, value.item()

    def store(self, node_features, adj, valid_mask, action, log_prob, reward, value, done, target_idx):
        self.buffer.add(node_features, adj, valid_mask, action, log_prob, reward, value, done, target_idx)

    def compute_returns_and_advantages(self, last_value: float = 0.0):
        """GAE advantage estimation."""
        rewards = self.buffer.rewards
        values = self.buffer.values
        dones = self.buffer.dones
        T = len(rewards)

        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
            next_non_terminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + np.array(values, dtype=np.float32)
        return returns, advantages

    def update(self, last_value: float = 0.0) -> Dict[str, float]:
        """Perform PPO update on collected trajectories."""
        if len(self.buffer) == 0:
            return {}

        returns, advantages = self.compute_returns_and_advantages(last_value)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        old_log_probs = np.array(self.buffer.log_probs, dtype=np.float32)
        actions = self.buffer.actions
        target_idxs = self.buffer.target_idxs

        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "total_loss": []}

        for _ in range(self.n_epochs):
            for t in range(len(self.buffer)):
                nf = torch.tensor(self.buffer.node_features[t], dtype=torch.float32).to(self.device)
                adj = torch.tensor(self.buffer.adjs[t], dtype=torch.float32).to(self.device)
                vm = torch.tensor(self.buffer.valid_masks[t], dtype=torch.float32).to(self.device)
                ti = target_idxs[t]
                n = nf.shape[0]

                logits, value, _ = self.model(nf, adj, vm, ti)
                flat_logits = logits.view(-1) + (1 - vm.view(-1)) * (-1e9)
                probs = F.softmax(flat_logits, dim=0)
                dist = torch.distributions.Categorical(probs)

                u_idx, v_idx = actions[t]
                flat_act = torch.tensor(u_idx * n + v_idx, dtype=torch.long).to(self.device)

                new_log_prob = dist.log_prob(flat_act)
                entropy = dist.entropy()

                ratio = torch.exp(new_log_prob - torch.tensor(old_log_probs[t]).to(self.device))
                adv = torch.tensor(advantages[t], dtype=torch.float32).to(self.device)
                ret = torch.tensor(returns[t], dtype=torch.float32).to(self.device)

                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * adv
                policy_loss = -torch.min(surr1, surr2)

                value_loss = F.mse_loss(value.view(-1), ret.view(-1))

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["total_loss"].append(loss.item())

        self.buffer.clear()
        self.total_updates += 1

        return {k: np.mean(v) for k, v in stats.items()}

    def save(self, path: str):
        torch.save({
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "total_updates": self.total_updates,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.total_updates = ckpt.get("total_updates", 0)
