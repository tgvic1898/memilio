"""Graph WaveNet surrogate for the directed district graph sec. "Graph WaveNet".

W is the already filtered reference mobility matrix with commuter counts.
Dependencies: torch and random_walk_supports from the local graph_utils module.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .graph_utils import random_walk_supports


class SpatialDiffusion(nn.Module):
    """Apply the diffusion convolution in eq. 4. at each time step."""

    def __init__(self, channels, output_channels, order, num_supports, dropout):
        super().__init__()
        self.order = order
        self.proj = nn.Conv2d(
            channels * (1 + num_supports * order), output_channels, kernel_size=1
        )
        self.dropout = dropout

    def forward(self, x, supports):
        """Map [B,C_in,N,T] to [B,C_out,N,T]."""
        # At k = 0 all supports give X. One projection of X represents the
        # sum of their three weight matrices in eq. 4..
        features = [x]
        for support in supports:
            z = x
            for _ in range(self.order):
                # Compute P^k X recursively, aggregating over districts j.
                z = torch.einsum("ij,bcjt->bcit", support, z)
                features.append(z)

        # The 1x1 projection learns a separate weight block for each term.
        y = self.proj(torch.cat(features, dim=1))
        return F.dropout(y, p=self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """Four spatio-temporal layers and a node-wise two-layer readout.

    Defaults match sec 4 "Graph WaveNet" and the corresponding table for the 90-day run. Each district
    contributes 48 compartments on each of five days. The model receives
    no NPI parameters. All samples share the same graph supports.

    The thesis uses graph_mode="both" (P_f, P_b and A_adp). The optional
    modes "fixed" and "adaptive" select the first two or the last support.
    """

    def __init__(
        self,
        W,
        input_dim=48,
        input_steps=5,
        horizon=90,
        residual_channels=32,
        dilation_channels=32,
        skip_channels=128,
        end_channels=256,
        blocks=2,
        layers_per_block=2,
        kernel_size=2,
        gcn_order=2,
        graph_mode="both",
        adaptive_embedding_dim=10,
        dropout=0.1,
    ):
        super().__init__()
        if graph_mode not in {"fixed", "adaptive", "both"}:
            raise ValueError("graph_mode must be 'fixed', 'adaptive', or 'both'")
        if min(
            input_dim, input_steps, horizon, residual_channels, dilation_channels,
            skip_channels, end_channels, blocks, layers_per_block, kernel_size, gcn_order,
        ) < 1:
            raise ValueError("Model dimensions and diffusion order must be positive")
        if not 0 <= dropout <= 1:
            raise ValueError("Dropout must be between 0 and 1")

        self.input_steps = input_steps
        self.horizon = horizon
        self.input_dim = input_dim
        self.graph_mode = graph_mode
        self.use_adaptive = graph_mode in {"adaptive", "both"}

        # Eq. sec. 4.: normalize W and W.T separately to retain both directions.
        # The helper checks that W is square, finite and nonnegative.
        p_out, p_in = random_walk_supports(W)
        self.num_nodes = p_out.size(0)
        self.register_buffer("p_out", p_out)
        self.register_buffer("p_in", p_in)
        num_supports = (2 if graph_mode != "adaptive" else 0) + int(self.use_adaptive)

        if self.use_adaptive:
            if adaptive_embedding_dim < 1:
                raise ValueError("The adaptive embedding dimension must be positive")
            # Eq. sec. 4.: store E_src and E_tgt.T in the original checkpoint layout.
            self.nodevec1 = nn.Parameter(
                torch.randn(self.num_nodes, adaptive_embedding_dim) 
            )
            self.nodevec2 = nn.Parameter(
                torch.randn(adaptive_embedding_dim, self.num_nodes)
            )

        self.input_projection = nn.Conv2d(input_dim, residual_channels, kernel_size=1)
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.spatial_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dilations = []
        self.receptive_field = 1

        # Eq. 3. sec. 3: restart dilation in each block. The default sequence
        # (1, 2, 1, 2) gives a receptive field of 1 + (2 - 1) * 6 = 7.
        for _ in range(blocks):
            for level in range(layers_per_block):
                dilation = 2 ** level
                self.dilations.append(dilation)
                self.receptive_field += (kernel_size - 1) * dilation

                # Eq. sec. 4.: the two kernels act only along the time axis.
                self.filter_convs.append(nn.Conv2d(
                    residual_channels, dilation_channels,
                    kernel_size=(1, kernel_size), dilation=(1, dilation),
                ))
                self.gate_convs.append(nn.Conv2d(
                    residual_channels, dilation_channels,
                    kernel_size=(1, kernel_size), dilation=(1, dilation),
                ))
                self.spatial_convs.append(SpatialDiffusion(
                    dilation_channels, residual_channels, gcn_order, num_supports, dropout
                ))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, 1))
                self.norms.append(nn.BatchNorm2d(residual_channels))

        self.end_conv1 = nn.Conv2d(skip_channels, end_channels, kernel_size=1)
        self.end_conv2 = nn.Conv2d(end_channels, horizon * input_dim, kernel_size=1)

    def forward(self, x):
        """Map [T_in,N,C] to [T_out,N,C] or preserve a leading batch axis."""
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(0)
        expected = (self.input_steps, self.num_nodes, self.input_dim)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"Expected {expected} or [B, *{expected}], got {tuple(x.shape)}")

        # Pad the time axis on the left. Five input days require two zeros.
        z = x.permute(0, 3, 2, 1).contiguous()
        if z.size(-1) < self.receptive_field:
            z = F.pad(z, (self.receptive_field - z.size(-1), 0))
        z = self.input_projection(z)

        supports = []
        if self.graph_mode != "adaptive":
            supports.extend([self.p_out, self.p_in])
        if self.use_adaptive:
            # Eq. sec. 4.: normalize the learned scores row by row.
            scores = F.relu(self.nodevec1 @ self.nodevec2)
            supports.append(torch.softmax(scores, dim=-1))

        skip = None
        for filt, gate, gcn, skip_conv, norm in zip(
            self.filter_convs, self.gate_convs, self.spatial_convs,
            self.skip_convs, self.norms,
        ):
            residual = z
            gated = torch.tanh(filt(z)) * torch.sigmoid(gate(z))

            # Fig. sec. 4.: align the skip and residual paths at the latest day.
            s = skip_conv(gated)
            skip = s if skip is None else skip[..., -s.size(-1):] + s
            z = gcn(gated, supports)
            z = norm(z + residual[..., -z.size(-1):])

        # Only the skip sum feeds the readout. The final graph convolution
        # and batch normalization receive no gradient sec.4. graph WaveNet: 
        out = self.end_conv2(F.relu(self.end_conv1(F.relu(skip))))
        out = out[..., -1].transpose(1, 2).contiguous()
        y = out.reshape(x.size(0), self.num_nodes, self.horizon, self.input_dim)
        y = y.permute(0, 2, 1, 3).contiguous()
        return y[0] if single else y

