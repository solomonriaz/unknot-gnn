"""Models for unknot classification: ShortcutStatsMLP, CrossingGNN, and Reidemeister-Invariant R-GNN."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from unknot_gnn.knots import BraidKnot, braid_to_graph


@dataclass
class BatchedGraphs:
    node_x: torch.Tensor  # (N_tot, 7)
    edge_index: torch.Tensor  # (2, E_tot)
    edge_attr: torch.Tensor  # (E_tot, 4)
    batch: torch.Tensor  # (N_tot,) graph idx in 0..B-1
    n_graphs: int


def collate_braids(braids: list[BraidKnot], device: torch.device | None = None) -> BatchedGraphs:
    xs, eis, eas, bs = [], [], [], []
    offset = 0
    for b_idx, br in enumerate(braids):
        nf, ei, ea = braid_to_graph(br)
        xs.append(nf)
        if ei.shape[1] > 0:
            eis.append(ei + offset)
            eas.append(ea)
        bs.append(np.full(nf.shape[0], b_idx, dtype=np.int64))
        offset += nf.shape[0]
    node_x = torch.from_numpy(np.concatenate(xs, axis=0))
    edge_index = (
        torch.from_numpy(np.concatenate(eis, axis=1))
        if eis
        else torch.zeros((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.from_numpy(np.concatenate(eas, axis=0))
        if eas
        else torch.zeros((0, 4), dtype=torch.float32)
    )
    batch = torch.from_numpy(np.concatenate(bs, axis=0))
    if device is not None:
        node_x = node_x.to(device)
        edge_index = edge_index.to(device)
        edge_attr = edge_attr.to(device)
        batch = batch.to(device)
    return BatchedGraphs(node_x, edge_index, edge_attr, batch, len(braids))


class ShortcutStatsMLP(nn.Module):
    """Non-topological shortcut baseline using only crossing count, writhe, and greedy move counts."""

    def __init__(self, in_dim: int = 8, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _EdgeMPNNLayer(nn.Module):
    """Bidirectional edge-conditioned message-passing layer over signed crossing graphs."""

    def __init__(self, d: int, e_dim: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        self.msg_fwd = nn.Sequential(nn.Linear(2 * d + e_dim, d), nn.GELU(), nn.Linear(d, d))
        self.msg_bwd = nn.Sequential(nn.Linear(2 * d + e_dim, d), nn.GELU(), nn.Linear(d, d))
        self.upd = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )

    def forward(self, h: torch.Tensor, ei: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
        agg_f = torch.zeros_like(h)
        agg_b = torch.zeros_like(h)
        if ei.shape[1] > 0:
            src, dst = ei[0], ei[1]
            m_f = self.msg_fwd(torch.cat([h[src], h[dst], ea], dim=-1))
            m_b = self.msg_bwd(torch.cat([h[dst], h[src], ea], dim=-1))
            agg_f.index_add_(0, dst, m_f)
            agg_b.index_add_(0, src, m_b)
        return h + self.upd(torch.cat([h, agg_f, agg_b], dim=-1))


class CrossingGNN(nn.Module):
    """Signed-Crossing Message-Passing GNN returning (logit, normalized topological embedding)."""

    def __init__(self, in_dim: int = 7, d: int = 96, n_layers: int = 4, emb_dim: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([_EdgeMPNNLayer(d) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.emb_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, emb_dim),
        )
        self.cls_head = nn.Linear(emb_dim, 1)

    def encode(self, bg: BatchedGraphs) -> torch.Tensor:
        h = self.in_proj(bg.node_x)
        for layer in self.layers:
            h = layer(h, bg.edge_index, bg.edge_attr)
        h = self.norm(h)
        # Sum-normalized mean + max global readout over crossings (permutation-invariant!).
        bsz = bg.n_graphs
        d = h.shape[1]
        mean_pool = torch.zeros((bsz, d), device=h.device, dtype=h.dtype)
        cnt = torch.zeros((bsz, 1), device=h.device, dtype=h.dtype)
        mean_pool.index_add_(0, bg.batch, h)
        cnt.index_add_(0, bg.batch, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        mean_pool = mean_pool / cnt.clamp_min(1.0)

        max_pool = torch.full((bsz, d), -1e9, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(
            0, bg.batch[:, None].expand(-1, d), h, reduce="amax", include_self=True
        )
        z = self.emb_head(torch.cat([mean_pool, max_pool], dim=-1))
        return z

    def forward(self, bg: BatchedGraphs) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(bg)
        logit = self.cls_head(z).squeeze(-1)
        return logit, F.normalize(z, dim=-1)
