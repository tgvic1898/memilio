"""GCN baseline for the fixed, undirected district graph
(thesis, section 4 "Graph Convolutions").

W is the already filtered reference mobility matrix or its binary support.
Filtering precedes symmetrization. Dependencies: torch and torch_geometric.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm


def commuter_to_gcn_edges(W):
    """Return normalized edges and the undirected edge count before self-loops."""
    W = torch.as_tensor(W).detach().cpu()

    if W.shape != (400, 400):
        raise ValueError(f"Invalid W shape: {W.shape}")

    if not torch.isfinite(W).all() or (W < 0).any():
        raise ValueError("W must contain finite, nonnegative commuter flows")

    # Adjacency matrix A of the thesis: one undirected edge if either flow is positive.
    A = (W > 0) | (W.T > 0)
    A.fill_diagonal_(False)

    # PyG represents each undirected edge by two directed edges.
    edge_index = A.nonzero(as_tuple=False).T.contiguous().long()
    n_edges = edge_index.shape[1] // 2

    # Renormalization trick: compute D_tilde^(-1/2) (A + I) D_tilde^(-1/2) once.
    # D_tilde contains the degrees of A + I, including one loop per district.
    edge_index, edge_weight = gcn_norm(
        edge_index,
        edge_weight=None,
        num_nodes=400,
        add_self_loops=True,
        dtype=torch.float32,
    )

    return edge_index, edge_weight, n_edges


class GCNBaseline(nn.Module):
    """Two GCN layers and a node-wise linear readout.

    Defaults match the configuration table of the thesis for the 90-day run.
    The input features contain 5*48 states, 3*6*6 contact entries, 3 change
    days and 3 reduction factors. All samples share the same graph.
    """

    def __init__(
        self,
        W,
        in_channels=354,
        hidden_dim=512,
        horizon=90,
        out_features=48,
        dropout=0.1,
    ):
        super().__init__()
        if min(in_channels, hidden_dim, horizon, out_features) < 1:
            raise ValueError("Model dimensions must be positive")
        if not 0 <= dropout <= 1:
            raise ValueError("Dropout must be between 0 and 1")

        edge_index, edge_weight, n_edges = commuter_to_gcn_edges(W)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_weight", edge_weight)
        self.num_undirected_edges = n_edges
        self.num_nodes = int(torch.as_tensor(W).shape[0])
        self.in_channels = int(in_channels)
        self.horizon = int(horizon)
        self.out_features = int(out_features)
        self.dropout = float(dropout)

        # Two GCN layers plus the PyG biases, which the parameter number of the thesis
        # includes. Both layers reuse the normalized weights with the self-loops.
        self.conv1 = GCNConv(
            self.in_channels, hidden_dim, normalize=False, add_self_loops=False
        )
        self.conv2 = GCNConv(
            hidden_dim, hidden_dim, normalize=False, add_self_loops=False
        )
        self.output_proj = nn.Linear(hidden_dim, horizon * out_features)

    def _batch_graph(self, batch_size):
        """Build a disjoint union so messages stay within each sample."""
        if batch_size == 1:
            return self.edge_index, self.edge_weight

        offsets = (
            torch.arange(batch_size, device=self.edge_index.device)
            .view(batch_size, 1, 1) * self.num_nodes
        )
        edges = (
            (self.edge_index.unsqueeze(0) + offsets)
            .permute(1, 0, 2)
            .reshape(2, -1)
            .contiguous()
        )
        weights = self.edge_weight.repeat(batch_size)
        return edges, weights

    def forward(self, x):
        """Map [N,F] to [T,N,C] or [B,N,F] to [B,T,N,C]."""
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(0)
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.num_nodes, self.in_channels):
            raise ValueError(
                f"x must have shape ({self.num_nodes},{self.in_channels}) or (B,{self.num_nodes},{self.in_channels}), "
                f"got {tuple(x.shape)}"
            )

        batch_size = x.size(0)
        edges, weights = self._batch_graph(batch_size)
        z = x.reshape(batch_size * self.num_nodes, self.in_channels)

        # Apply ReLU and training-time dropout after each graph convolution.
        z = F.relu(self.conv1(z, edges, edge_weight=weights))
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = F.relu(self.conv2(z, edges, edge_weight=weights))
        z = F.dropout(z, p=self.dropout, training=self.training)

        # Predict all T_out * n_C values per district in one forward pass.
        out = self.output_proj(z)
        out = out.reshape(
            batch_size, self.num_nodes, self.horizon, self.out_features
        ).permute(0, 2, 1, 3).contiguous()
        return out[0] if single else out
