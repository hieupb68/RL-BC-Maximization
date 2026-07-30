"""
GNN encoder for graph state representation.
Uses GraphSAGE layers from PyTorch Geometric.
Outputs per-node embeddings used by the policy/value networks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, GCNConv, global_mean_pool
from torch_geometric.data import Data
import numpy as np
import networkx as nx


def graph_to_pyg(adj: np.ndarray, node_features: np.ndarray) -> Data:
    """Convert adjacency matrix and node features to PyG Data object."""
    n = adj.shape[0]
    edge_index = torch.tensor(np.array(np.where(adj > 0)), dtype=torch.long)
    x = torch.tensor(node_features, dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, num_nodes=n)


class GraphSAGEEncoder(nn.Module):
    """
    GraphSAGE-based encoder.
    Outputs node embeddings h ∈ R^{hidden_dim} for each node.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First layer
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.norms.append(nn.LayerNorm(hidden_channels))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.norms.append(nn.LayerNorm(hidden_channels))

        # Last layer
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, out_channels))
            self.norms.append(nn.LayerNorm(out_channels))

        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GATEncoder(nn.Module):
    """Graph Attention Network encoder."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GATConv(in_channels, hidden_channels // heads, heads=heads, dropout=dropout))
        self.norms.append(nn.LayerNorm(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // heads, heads=heads, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden_channels))

        if num_layers > 1:
            self.convs.append(GATConv(hidden_channels, out_channels, heads=1, concat=False, dropout=dropout))
            self.norms.append(nn.LayerNorm(out_channels))

        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class BCMPolicyNetwork(nn.Module):
    """
    Full policy network for BCM.

    Architecture:
    1. GNN encoder → node embeddings h_i ∈ R^d
    2. For each candidate edge (i,j): score = MLP(h_i || h_j || h_{target})
    3. Softmax over valid actions → action distribution
    4. Value head: MLP(mean_pool(h)) → scalar
    """

    def __init__(
        self,
        num_node_features: int = 5,
        hidden_channels: int = 64,
        gnn_type: str = "sage",  # "sage" or "gat"
        num_gnn_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gnn_type = gnn_type

        if gnn_type == "sage":
            self.gnn = GraphSAGEEncoder(
                in_channels=num_node_features,
                hidden_channels=hidden_channels,
                out_channels=hidden_channels,
                num_layers=num_gnn_layers,
                dropout=dropout,
            )
        elif gnn_type == "gat":
            self.gnn = GATEncoder(
                in_channels=num_node_features,
                hidden_channels=hidden_channels,
                out_channels=hidden_channels,
                num_layers=num_gnn_layers,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown GNN type: {gnn_type}")

        edge_in = hidden_channels * 3  # h_u || h_v || h_target
        self.edge_scorer = nn.Sequential(
            nn.Linear(edge_in, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

        # Value head uses graph-level embedding
        self.value_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def encode(self, node_features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Encode graph to node embeddings. Returns h: [n, d]."""
        edge_index = adj.nonzero(as_tuple=False).t().contiguous()
        h = self.gnn(node_features, edge_index)
        return h

    def score_edges(
        self,
        h: torch.Tensor,
        target_idx: int,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Score all candidate edges.
        Returns logits: [n, n] (upper triangle relevant).
        """
        n = h.shape[0]
        h_target = h[target_idx].unsqueeze(0).expand(n, -1)  # [n, d]

        # Create all pairwise combinations
        h_i = h.unsqueeze(1).expand(-1, n, -1)   # [n, n, d]
        h_j = h.unsqueeze(0).expand(n, -1, -1)   # [n, n, d]
        h_t = h_target.unsqueeze(1).expand(-1, n, -1)  # [n, n, d]

        pairs = torch.cat([h_i, h_j, h_t], dim=-1)  # [n, n, 3d]
        logits = self.edge_scorer(pairs).squeeze(-1)   # [n, n]

        # Make symmetric, apply mask
        logits = (logits + logits.t()) / 2
        logits = logits + (1 - valid_mask) * (-1e9)  # mask invalid actions
        return logits

    def get_value(self, h: torch.Tensor) -> torch.Tensor:
        """Graph-level value estimate."""
        graph_emb = h.mean(dim=0, keepdim=True)  # [1, d]
        return self.value_head(graph_emb).squeeze(-1)

    def forward(
        self,
        node_features: torch.Tensor,
        adj: torch.Tensor,
        valid_mask: torch.Tensor,
        target_idx: int,
    ):
        """
        Returns:
            action_logits: [n, n] flat logits
            value: scalar
            h: node embeddings
        """
        h = self.encode(node_features, adj)
        logits = self.score_edges(h, target_idx, valid_mask)
        value = self.get_value(h)
        return logits, value, h


def build_model(
    num_node_features: int = 5,
    hidden_channels: int = 64,
    gnn_type: str = "sage",
    num_gnn_layers: int = 3,
) -> BCMPolicyNetwork:
    return BCMPolicyNetwork(
        num_node_features=num_node_features,
        hidden_channels=hidden_channels,
        gnn_type=gnn_type,
        num_gnn_layers=num_gnn_layers,
    )
