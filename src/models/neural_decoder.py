"""PyTorch neural decoders for QEC syndrome decoding:
- ResMLPDecoder: Flat residual MLP baseline
- Conv1DDecoder: 1D convolutional baseline
- Spatial2DCNNDecoder: Lattice-aware 2D CNN with CoordConv boundary channels
- SyndromeGNNDecoder: Message-passing GNN over the stabilizer adjacency graph
"""
from typing import Tuple, Optional
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ResMLPDecoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_blocks: int = 2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class Conv1DDecoder(nn.Module):
    def __init__(self, input_dim: int, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * input_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1))
        return self.head(h).squeeze(-1)


class ResConv2DBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class Spatial2DCNNDecoder(nn.Module):
    """2D lattice-aware CNN with CoordConv channels encoding rough/smooth boundary distance.

    Expects flat syndrome vectors of length (d - 1) * d, reshaped to (B, 1, d - 1, d).
    Appends 2 static coordinate channels (row_norm, col_norm) so convolutions distinguish
    bulk defects from rough-boundary-adjacent defects.
    """

    def __init__(self, distance: int, channels: int = 32, num_blocks: int = 2):
        super().__init__()
        self.d = distance
        self.rows = distance - 1
        self.cols = distance

        r_lin = torch.linspace(-1.0, 1.0, self.rows).view(self.rows, 1).expand(self.rows, self.cols)
        c_lin = torch.linspace(-1.0, 1.0, self.cols).view(1, self.cols).expand(self.rows, self.cols)
        coords = torch.stack([r_lin, c_lin], dim=0).unsqueeze(0)
        self.register_buffer("coords", coords)

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResConv2DBlock(channels) for _ in range(num_blocks)])
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, 12, kernel_size=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(12 * self.rows * self.cols + channels, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        grid = x.view(B, 1, self.rows, self.cols)
        coords = self.coords.expand(B, -1, -1, -1)
        h = self.stem(torch.cat([grid, coords], dim=1))
        for blk in self.blocks:
            h = blk(h)
        pooled = h.mean(dim=(2, 3))
        flat = self.reduce(h).flatten(1)
        return self.head(torch.cat([flat, pooled], dim=1)).squeeze(-1)


class GraphMPBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w_self = nn.Linear(dim, dim)
        self.w_neigh = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.GELU()

    def forward(self, h: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh = torch.einsum("ij,bjd->bid", adj_norm, h)
        out = self.norm(self.w_self(h) + self.w_neigh(neigh))
        return self.act(h + out)


class SyndromeGNNDecoder(nn.Module):
    """Message-passing GNN over the 4-neighbor planar stabilizer lattice graph.

    Node features: [syndrome_bit, row_norm, col_norm, top_boundary_dist, bot_boundary_dist].
    """

    def __init__(self, distance: int, hidden_dim: int = 48, num_layers: int = 2):
        super().__init__()
        self.d = distance
        self.rows = distance - 1
        self.cols = distance
        self.num_nodes = self.rows * self.cols

        adj = np.eye(self.num_nodes, dtype=np.float32)
        node_feats = np.zeros((self.num_nodes, 4), dtype=np.float32)
        for r in range(self.rows):
            for c in range(self.cols):
                u = r * self.cols + c
                node_feats[u] = [
                    (r / max(self.rows - 1, 1)) * 2.0 - 1.0,
                    (c / max(self.cols - 1, 1)) * 2.0 - 1.0,
                    (r + 1) / float(distance),
                    (distance - 1 - r) / float(distance),
                ]
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        v = nr * self.cols + nc
                        adj[u, v] = 1.0

        deg_inv_sqrt = np.diag(1.0 / np.sqrt(adj.sum(axis=1)))
        adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt

        self.register_buffer("adj_norm", torch.from_numpy(adj_norm))
        self.register_buffer("static_feats", torch.from_numpy(node_feats).unsqueeze(0))

        self.in_proj = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([GraphMPBlock(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        syn = x.unsqueeze(-1)
        feats = torch.cat([syn, self.static_feats.expand(B, -1, -1)], dim=-1)
        h = self.in_proj(feats)
        for layer in self.layers:
            h = layer(h, self.adj_norm)
        mean_pool = h.mean(dim=1)
        defect_pool = (h * syn).sum(dim=1) / (syn.sum(dim=1) + 1.0)
        return self.head(torch.cat([mean_pool, defect_pool], dim=-1)).squeeze(-1)


def build_decoder(
    model_type: str,
    input_dim: int,
    hidden_dim: int = 64,
    distance: Optional[int] = None,
) -> nn.Module:
    if model_type == "res_mlp":
        return ResMLPDecoder(input_dim=input_dim, hidden_dim=hidden_dim)
    if model_type == "conv1d":
        return Conv1DDecoder(input_dim=input_dim, channels=max(24, hidden_dim // 2))
    if model_type == "spatial_cnn2d":
        if distance is None or input_dim != (distance - 1) * distance:
            raise ValueError(
                f"spatial_cnn2d requires distance d with input_dim == (d-1)*d, got d={distance}, input_dim={input_dim}"
            )
        return Spatial2DCNNDecoder(distance=distance, channels=max(24, hidden_dim // 2))
    if model_type == "gnn":
        if distance is None or input_dim != (distance - 1) * distance:
            raise ValueError(
                f"gnn requires distance d with input_dim == (d-1)*d, got d={distance}, input_dim={input_dim}"
            )
        return SyndromeGNNDecoder(distance=distance, hidden_dim=max(32, (hidden_dim * 3) // 4))
    raise ValueError(f"Unknown model_type: {model_type}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_neural_decoder(
    syndromes: np.ndarray,
    labels: np.ndarray,
    model_type: str = "res_mlp",
    hidden_dim: int = 64,
    distance: Optional[int] = None,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
    device: str | None = None,
) -> nn.Module:
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_decoder(
        model_type, input_dim=syndromes.shape[1], hidden_dim=hidden_dim, distance=distance
    ).to(dev)

    ds = TensorDataset(
        torch.from_numpy(syndromes.astype(np.float32)),
        torch.from_numpy(labels.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


@torch.no_grad()
def evaluate_neural_decoder(
    model: nn.Module,
    syndromes: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 1024,
) -> Tuple[float, float]:
    dev = next(model.parameters()).device
    model.eval()
    x_tensor = torch.from_numpy(syndromes.astype(np.float32)).to(dev)

    _ = model(x_tensor[: min(64, len(x_tensor))])
    if dev.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    preds_list = []
    for i in range(0, len(x_tensor), batch_size):
        logits = model(x_tensor[i : i + batch_size])
        preds_list.append((logits > 0.0).long().cpu().numpy())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    preds = np.concatenate(preds_list)
    ler = float(np.mean(preds != labels))
    latency_us = (elapsed / max(len(labels), 1)) * 1e6
    return ler, latency_us
