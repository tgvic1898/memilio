"""STAEformer baseline for forecasting epidemic states sec. 4: "STAEFormer".

The model uses the observed epidemic states and a learned adaptive embedding.
NPI parameters, mobility matrices and calendar features are omitted.
Dependency: torch.
"""

import torch
from torch import nn


class AttentionBlock(nn.Module):
    """One temporal or spatial Transformer layer with post-normalization."""

    def __init__(self, d_model, num_heads, feedforward_dim, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, feedforward_dim),
            nn.ReLU(),
            nn.Linear(feedforward_dim, d_model),
        )
        self.dropout_ff = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Eqs. sec. 4.: normalize after each residual addition.
        z, _ = self.attention(
            x, x, x,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout_attn(z))
        return self.norm2(x + self.dropout_ff(self.ff(x)))


class STAEformer(nn.Module):
    """Two temporal layers, two spatial layers and a node-wise linear layer.

    Defaults match sec.4. "STAEFormer" and the corresponding TAble for the 90-day run. Each district
    contributes 48 compartment values on each of five input days.
    All temporal layers precede the spatial layers fig. sec. 4. "STAEFormer".
    """

    def __init__(
        self,
        num_nodes=400,
        input_dim=48,
        input_steps=5,
        horizon=90,
        input_embedding_dim=32,
        adaptive_embedding_dim=32,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        if min(
            num_nodes, input_dim, input_steps, horizon, input_embedding_dim,
            adaptive_embedding_dim, num_heads, num_layers, feedforward_dim,
        ) < 1:
            raise ValueError("Model dimensions and layer counts must be positive")
        if not 0 <= dropout <= 1:
            raise ValueError("Dropout must be between 0 and 1")

        # Eq. sec.4. : 32 + 32 = 64 channels, or 16 per attention head.
        d_model = input_embedding_dim + adaptive_embedding_dim
        if d_model % num_heads:
            raise ValueError("The model dimension must be divisible by the number of heads")

        self.num_nodes = num_nodes
        self.input_steps = input_steps
        self.horizon = horizon
        self.input_dim = input_dim
        self.d_model = d_model

        # Eq. sec. 4.: project the epidemic states at each day and district.
        self.input_proj = nn.Linear(input_dim, input_embedding_dim)

        # Eq. sec. 4.: each day-district pair has a vector shared across samples.
        self.adaptive_embedding = nn.Parameter(
            torch.empty(input_steps, num_nodes, adaptive_embedding_dim)
        )
        nn.init.xavier_uniform_(self.adaptive_embedding)

        # Each temporal and spatial layer has its own trainable parameters.
        self.temporal_blocks = nn.ModuleList([
            AttentionBlock(d_model, num_heads, feedforward_dim, dropout)
            for _ in range(num_layers)
        ])
        self.spatial_blocks = nn.ModuleList([
            AttentionBlock(d_model, num_heads, feedforward_dim, dropout)
            for _ in range(num_layers)
        ])

        # Eq. sec. 4 "STAEFormer": map 5 * 64 features to 90 * 48 values per district.
        self.output_proj = nn.Linear(input_steps * d_model, horizon * input_dim)

    def forward(self, x):
        """Map [B,T_in,N,48] to [B,T_out,N,48] or omit the batch axis."""
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(0)
        expected = (self.input_steps, self.num_nodes, self.input_dim)
        if x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"Expected x with trailing dimensions {expected} and an optional "
                f"batch axis, got {tuple(x.shape)}"
            )

        B, T, N, _ = x.shape
        d = self.d_model

        # Eq. sec. 4 "STAEFormer": concatenate the feature and adaptive embeddings.
        E_f = self.input_proj(x)
        E_a = self.adaptive_embedding.unsqueeze(0).expand(B, -1, -1, -1)
        z = torch.cat((E_f, E_a), dim=-1)

        # Eqs. seq. 4 "STAEFormer": each district attends to all input days.
        z = z.transpose(1, 2).reshape(B * N, T, d)
        for layer in self.temporal_blocks:
            z = layer(z)
        z = z.reshape(B, N, T, d).transpose(1, 2).contiguous()

        # Eqs. sec. 4 "STAEFormer": attend over all districts on each input day.
        z = z.reshape(B * T, N, d)
        for layer in self.spatial_blocks:
            z = layer(z)
        z = z.reshape(B, T, N, d)

        # Eqs. sec. 4 "STAEFormer": flatten the input days per district and
        # predict all future epidemic states in one forward pass.
        z = z.transpose(1, 2).contiguous().reshape(B, N, T * d)
        y = self.output_proj(z).reshape(B, N, self.horizon, self.input_dim)
        y = y.transpose(1, 2).contiguous()
        return y[0] if single else y


if __name__ == "__main__":
    torch.manual_seed(42)
    for horizon in (30, 60, 90):
        model = STAEformer(num_nodes=12, horizon=horizon)
        x = torch.randn(2, 5, 12, 48)
        y = model(x)
        assert model.d_model == 64 and y.shape == (2, horizon, 12, 48)
        y.square().mean().backward()
        assert all(param.grad is not None for param in model.parameters())

    model = STAEformer().eval()
    with torch.no_grad():
        x = torch.randn(1, 5, 400, 48)
        y = model(x)
        assert y.shape == (1, 90, 400, 48)
        torch.testing.assert_close(y[0], model(x[0]))
    print("Output shapes and gradients verified.")
