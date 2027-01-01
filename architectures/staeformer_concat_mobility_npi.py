"""Modified STAEformer for forecasting epidemic states sec. 4 "Modified STAEformer".

The notebook appends the NPI parameters to the epidemic states and applies
log1p to each filtered mobility matrix before calling the model.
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

    def forward(self, x, attn_mask=None):
        # Eqs. sec. 4 "Modified STAEFormer": normalize after each residual addition.
        z, _ = self.attention(
            x, x, x,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout_attn(z))
        return self.norm2(x + self.dropout_ff(self.ff(x)))


class STAEformer(nn.Module):
    """Two alternating temporal and spatial attention blocks and a linear readout.

    Defaults match  Modified STAEFormer and Table 6 for the 90-day run. Each district
    contributes 48 epidemic state values on each of five input days.
    The same six NPI parameters apply to every day and district in a sample.
    """

    def __init__(
        self,
        num_nodes=400,
        input_dim=54,
        output_dim=48,
        input_steps=5,
        horizon=90,
        input_embedding_dim=54,
        adaptive_embedding_dim=32,
        mobility_embedding_dim=48,
        mobility_hidden_dim=128,
        num_heads=2,
        num_layers=2,
        feedforward_dim=256,
        dropout=0.1,
        causal=True,
    ):
        super().__init__()
        if min(
            num_nodes, input_dim, output_dim, input_steps, horizon, input_embedding_dim,
            adaptive_embedding_dim, mobility_hidden_dim, num_heads, num_layers, feedforward_dim,
        ) < 1:
            raise ValueError("Model dimensions and layer counts must be positive")
        if mobility_embedding_dim < 0:
            raise ValueError("The mobility embedding dimension must be nonnegative")
        if not 0 <= dropout <= 1:
            raise ValueError("Dropout must be between 0 and 1")

        # Eq. sec. "Modified STAEFormer": 54 + 32 + 48 = 134 channels, or 67 per attention head.
        d_model = input_embedding_dim + adaptive_embedding_dim + mobility_embedding_dim
        if d_model % num_heads:
            raise ValueError("The model dimension must be divisible by the number of heads")

        self.causal = causal
        self.num_nodes = num_nodes
        self.input_steps = input_steps
        self.horizon = horizon
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model

        # Eqs. sec. "Modified STAEFormer": project X_cat = [X_tilde, d1, d2, d3, r1, r2, r3].
        self.input_proj = nn.Linear(input_dim, input_embedding_dim)

        # The adaptive embedding E_a is shared across samples (Fig. sec. 4.).
        self.adaptive_embedding = nn.Parameter(
            torch.empty(input_steps, num_nodes, adaptive_embedding_dim)
        )
        nn.init.xavier_uniform_(self.adaptive_embedding)

        # Eqs. sec. "Modified STAEFormer": the shared MLP maps each log-transformed
        # outgoing row from 400 to 128 to 48 channels. Zero width disables
        # this branch for the mobility ablation.
        self.mobility_mlp = None
        if mobility_embedding_dim:
            self.mobility_mlp = nn.Sequential(
                nn.Linear(num_nodes, mobility_hidden_dim),
                nn.ReLU(),
                nn.Linear(mobility_hidden_dim, mobility_embedding_dim),
                nn.LayerNorm(mobility_embedding_dim),
            )

        # Each block has independent parameters for its two attention layers.
        self.st_blocks = nn.ModuleList([
            nn.ModuleDict({
                "temporal": AttentionBlock(
                    d_model, num_heads, feedforward_dim, dropout
                ),
                "spatial": AttentionBlock(
                    d_model, num_heads, feedforward_dim, dropout
                ),
            })
            for _ in range(num_layers)
        ])

        # Eq. "Modified STAEFormer": map 5 * 134 features to 90 * 48 values per district.
        self.output_proj = nn.Linear(input_steps * d_model, horizon * output_dim)

    def forward(self, x, W):
        """Map [B,T_in,N,54] to [B,T_out,N,48] or omit the batch axis.

        W contains log1p-transformed flows of shape [B,N,N] or [N,N].
        A single matrix is shared across the batch.
        """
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
        E_f = self.input_proj(x)
        E_a = self.adaptive_embedding.unsqueeze(0).expand(B, -1, -1, -1)
        parts = [E_f, E_a]

        if self.mobility_mlp is not None:
            W = torch.as_tensor(W, device=x.device, dtype=x.dtype)
            if W.shape == (N, N):
                W = W.unsqueeze(0).expand(B, -1, -1)
            elif W.shape != (B, N, N):
                raise ValueError(f"Expected W of shape {(N, N)} or {(B, N, N)}, got {tuple(W.shape)}")
            if not torch.isfinite(W).all() or (W < 0).any():
                raise ValueError("Transformed commuter flows must be finite and nonnegative")

            # Eq. sec. "Modified STAEFormer": reuse the same district embedding on every input day.
            E_mob = self.mobility_mlp(W)
            parts.append(E_mob.unsqueeze(1).expand(-1, T, -1, -1))

        z = torch.cat(parts, dim=-1)

        # Eqs. sec. "Modified STAEFormer": True masks later days. The diagonal stays visible.
        temporal_mask = None
        if self.causal:
            temporal_mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
            )

        for block in self.st_blocks:
            # Eqs. sec. "Modified STAEFormer": attend over input days within each district.
            z = z.transpose(1, 2).reshape(B * N, T, d)
            z = block["temporal"](z, attn_mask=temporal_mask)
            z = z.reshape(B, N, T, d).transpose(1, 2).contiguous()

            # Eqs. sec. "Modified STAEFormer": attend over all districts on each input day.
            # Mobility enters through E_mob alone.
            z = z.reshape(B * T, N, d)
            z = block["spatial"](z)
            z = z.reshape(B, T, N, d)

        # Flatten the input days per district and predict all epidemic states.
        z = z.transpose(1, 2).contiguous().reshape(B, N, T * d)
        y = self.output_proj(z).reshape(B, N, self.horizon, self.output_dim)
        y = y.transpose(1, 2).contiguous()
        return y[0] if single else y


if __name__ == "__main__":
    torch.manual_seed(42)
    for horizon in (30, 60, 90):
        model = STAEformer(num_nodes=12, horizon=horizon)
        x = torch.randn(2, 5, 12, 54)
        p = torch.tensor([[10, 25, 45, .2, .3, .4], [8, 16, 32, .15, .25, .35]])
        x[..., 48:] = p[:, None, None, :]
        flows = torch.rand(2, 12, 12) * 100
        flows.diagonal(dim1=-2, dim2=-1).zero_()
        y = model(x, torch.log1p(flows))
        assert model.d_model == 134 and y.shape == (2, horizon, 12, 48)
        y.square().mean().backward()
        assert all(param.grad is not None for param in model.parameters())

    model = STAEformer().eval()
    with torch.no_grad():
        y = model(torch.randn(1, 5, 400, 54), torch.zeros(400, 400))
    assert y.shape == (1, 90, 400, 48)
    print("Output shapes and gradients verified.")
