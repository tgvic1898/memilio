# """ARMAConv surrogate for the fixed, undirected district graph sec. 4.

# W is the already filtered reference mobility matrix or its binary support.
# Filtering precedes symmetrization. Dependencies: torch and torch_geometric.
# """

# import torch
# from torch import nn
# from torch_geometric.nn import ARMAConv
# from torch_geometric.utils import dense_to_sparse


# class ARMAMobilityNet(nn.Module):
#     """Seven independent one-step ARMA layers and a node-wise linear readout.

#     Defaults match eq. sec. 4 and the corresponding table at the end for the 90-day run.
#     The input features contain 5*48 states, 3*6*6 contact entries, 3 change
#     days and 3 reduction factors. No extra self-loops are added to the graph.
#     """

#     def __init__(
#         self,
#         W,
#         in_channels=354,
#         hidden_channels=512,
#         num_conv_layers=7,
#         horizon=90,
#         out_features=48,
#     ):
#         super().__init__()
#         W = torch.as_tensor(W).detach()
#         if W.shape != (400, 400):
#             raise ValueError(f"W must have shape (400, 400), got {tuple(W.shape)}")
#         if not torch.isfinite(W).all() or (W < 0).any():
#             raise ValueError("W must contain finite nonnegative commuter flows")
#         if min(in_channels, hidden_channels, num_conv_layers, horizon, out_features) < 1:
#             raise ValueError("Model dimensions and layer count must be positive")

#         self.in_channels = in_channels
#         self.horizon = horizon
#         self.out_features = out_features
#         self.num_nodes = W.size(0)

#         # Eq. sec. 2: one undirected edge if either flow is positive.
#         A = ((W > 0) | (W.T > 0)).to(dtype=torch.float32)
#         A.fill_diagonal_(0)
#         edge_index, edge_weight = dense_to_sparse(A)

#         # Rebuild graph buffers from W on construction. Loading a checkpoint
#         # must never replace this graph with a previous directed adjacency.
#         self.register_buffer("adjacency", A, persistent=False)
#         self.register_buffer("edge_index", edge_index, persistent=False)
#         self.register_buffer("edge_weight", edge_weight, persistent=False)

#         # Eq. sec. 4 plus the PyG bias. Each layer has
#         # its own parameters. With K_F = s_max = 1 there is no further
#         # iteration in Eq. sec. 4 and the average in Eq. sec. 4 is trivial.
#         self.convs = nn.ModuleList(
#             ARMAConv(
#                 in_channels if layer == 0 else hidden_channels,
#                 hidden_channels,
#                 num_stacks=1,
#                 num_layers=1,
#                 act=nn.ReLU(),
#                 dropout=0.0,
#                 bias=True,
#             )
#             for layer in range(num_conv_layers)
#         )
#         self.head = nn.Linear(hidden_channels, horizon * out_features)

#     @property
#     def normalized_adjacency(self):
#         """A_sym = L_mod = D^(-1/2) A D^(-1/2), for inspection only."""
#         degree = self.adjacency.sum(dim=1)
#         inv = degree.clamp_min(1).rsqrt()
#         inv = inv.masked_fill(degree == 0, 0)
#         return inv[:, None] * self.adjacency * inv[None, :]

#     @property
#     def normalized_laplacian(self):
#         """L_sym = I - A_sym under the convention on p. 48."""
#         identity = torch.eye(self.num_nodes, dtype=self.adjacency.dtype,
#                              device=self.adjacency.device)
#         return identity - self.normalized_adjacency

#     def forward(self, x):
#         """Map [N,F] to [T,N,C] or [B,N,F] to [B,T,N,C]."""
#         single = x.ndim == 2
#         if single:
#             x = x.unsqueeze(0)
#         if x.ndim != 3 or x.shape[1:] != (self.num_nodes, self.in_channels):
#             raise ValueError(
#                 f"Expected [N,F] or [B,N,F] with N={self.num_nodes}, "
#                 f"F={self.in_channels}, got {tuple(x.shape)}"
#             )

#         # A disjoint union prevents messages crossing between samples.
#         batch, nodes, features = x.shape
#         offsets = torch.arange(batch, device=x.device).view(batch, 1, 1) * nodes
#         edges = self.edge_index.unsqueeze(0) + offsets
#         edge_index = edges.permute(1, 0, 2).reshape(2, -1)
#         edge_weight = self.edge_weight.repeat(batch)

#         # PyG normalizes the binary weights internally without adding loops.
#         # Passing A_sym here would normalize the graph twice.
#         h = x.reshape(batch * nodes, features)
#         for conv in self.convs:
#             h = conv(h, edge_index, edge_weight=edge_weight)

#         y = self.head(h).reshape(batch, nodes, self.horizon, self.out_features)
#         y = y.permute(0, 2, 1, 3).contiguous()
#         return y[0] if single else y
"""ARMAConv surrogate for the fixed, undirected district graph
(thesis, section 4 "GNNs with Convolutional ARMA Filters").

W is the already filtered reference mobility matrix or its binary support.
Filtering precedes symmetrization. Dependencies: torch and torch_geometric.
"""

import torch
from torch import nn
from torch_geometric.nn import ARMAConv
from torch_geometric.utils import dense_to_sparse


class ARMAMobilityNet(nn.Module):
    """Seven independent one-step ARMA layers and a node-wise linear readout.

    Defaults match eq. sec. 4 and the corresponding table at the end for the 90-day run.
    The input features contain 5*48 states, 3*6*6 contact entries, 3 change
    days and 3 reduction factors. No extra self-loops are added to the graph.
    """

    def __init__(
        self,
        W,
        in_channels=354,
        hidden_channels=512,
        num_conv_layers=7,
        horizon=90,
        out_features=48,
    ):
        super().__init__()
        W = torch.as_tensor(W).detach()
        if W.shape != (400, 400):
            raise ValueError(f"W must have shape (400, 400), got {tuple(W.shape)}")
        if not torch.isfinite(W).all() or (W < 0).any():
            raise ValueError("W must contain finite nonnegative commuter flows")
        if min(in_channels, hidden_channels, num_conv_layers, horizon, out_features) < 1:
            raise ValueError("Model dimensions and layer count must be positive")

        self.in_channels = in_channels
        self.horizon = horizon
        self.out_features = out_features
        self.num_nodes = W.size(0)

        # Adjacency matrix A of the thesis: one undirected edge if either flow is positive.
        A = ((W > 0) | (W.T > 0)).to(dtype=torch.float32)
        A.fill_diagonal_(0)
        edge_index, edge_weight = dense_to_sparse(A)

        # Rebuild graph buffers from W on construction. Loading a checkpoint
        # never replaces this graph, see _load_from_state_dict().
        self.register_buffer("adjacency", A, persistent=False)
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.register_buffer("edge_weight", edge_weight, persistent=False)
        self.num_undirected_edges = edge_index.size(1) // 2

        # Each layer computes ReLU(A_sym X Theta_0 + X Theta_2) plus the PyG bias
        # with its own parameters. This is the first step of a GCS stack. With
        # K_F = s_max = 1 there is no further iteration and no average over stacks.
        self.convs = nn.ModuleList(
            ARMAConv(
                in_channels if layer == 0 else hidden_channels,
                hidden_channels,
                num_stacks=1,
                num_layers=1,
                act=nn.ReLU(),
                dropout=0.0,
                bias=True,
            )
            for layer in range(num_conv_layers)
        )
        self.head = nn.Linear(hidden_channels, horizon * out_features)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load the weights only. A graph saved with them has to be the graph of W."""
        saved = state_dict.pop(prefix + "edge_index", None)
        if saved is not None and not torch.equal(saved.cpu(), self.edge_index.cpu()):
            raise ValueError("These weights were trained with a different graph.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def normalized_adjacency(self):
        """A_sym = L_mod = D_eg^(-1/2) A D_eg^(-1/2), for inspection only."""
        degree = self.adjacency.sum(dim=1)
        inv = degree.clamp_min(1).rsqrt()
        inv = inv.masked_fill(degree == 0, 0)
        return inv[:, None] * self.adjacency * inv[None, :]

    @property
    def normalized_laplacian(self):
        """L_sym = I - A_sym, for inspection only."""
        identity = torch.eye(self.num_nodes, dtype=self.adjacency.dtype,
                             device=self.adjacency.device)
        return identity - self.normalized_adjacency

    def forward(self, x):
        """Map [N,F] to [T,N,C] or [B,N,F] to [B,T,N,C]."""
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.shape[1:] != (self.num_nodes, self.in_channels):
            raise ValueError(
                f"Expected [N,F] or [B,N,F] with N={self.num_nodes}, "
                f"F={self.in_channels}, got {tuple(x.shape)}"
            )

        # A disjoint union prevents messages crossing between samples.
        batch, nodes, features = x.shape
        offsets = torch.arange(batch, device=x.device).view(batch, 1, 1) * nodes
        edges = self.edge_index.unsqueeze(0) + offsets
        edge_index = edges.permute(1, 0, 2).reshape(2, -1)
        edge_weight = self.edge_weight.repeat(batch)

        # PyG normalizes the binary weights internally without adding loops.
        # Passing A_sym here would normalize the graph twice.
        h = x.reshape(batch * nodes, features)
        for conv in self.convs:
            h = conv(h, edge_index, edge_weight=edge_weight)

        y = self.head(h).reshape(batch, nodes, self.horizon, self.out_features)
        y = y.permute(0, 2, 1, 3).contiguous()
        return y[0] if single else y