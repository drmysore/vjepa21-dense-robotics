"""ViT-style Patch Encoder, EMA Target Encoder, Dense Patch Predictor, and V-JEPA 2.1-AC Predictor."""

from __future__ import annotations

import copy
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vjepa21.env import GRID_SIZE, IMG_SIZE, PATCH_SIZE


def build_2d_sincos_pos_embed(grid_size: int, embed_dim: int) -> torch.Tensor:
    """Create 2D sinusoidal positional embeddings of shape ``(1, grid_size^2, embed_dim)``."""
    assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D sincos pos embed"
    quarter = embed_dim // 4

    omega = torch.arange(quarter, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_size, dtype=torch.float32),
        torch.arange(grid_size, dtype=torch.float32),
        indexing="ij",
    )
    out_y = grid_y.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = grid_x.reshape(-1, 1) * omega.unsqueeze(0)

    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)
    emb = torch.cat([emb_y, emb_x], dim=-1)  # (N, embed_dim)
    return emb.unsqueeze(0)


class TransformerBlock(nn.Module):
    """Pre-norm Multi-Head Self-Attention + GELU MLP Transformer block."""

    def __init__(self, embed_dim: int, num_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class PatchViTEncoder(nn.Module):
    """Compact 4-layer Vision Transformer encoder over 4x4 image patches (64 tokens).

    Uses parameter-free per-token LayerNorm on block outputs (matching V-JEPA 2 / 2.1
    target normalization) and exposes intermediate blocks (layers 1..4) for V-JEPA 2.1
    Deep Self-Supervision.
    """

    def __init__(
        self,
        img_size: int = IMG_SIZE,
        patch_size: int = PATCH_SIZE,
        in_channels: int = 3,
        embed_dim: int = 32,
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers

        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.pos_embed = nn.Parameter(
            build_2d_sincos_pos_embed(self.grid_size, embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        # Parameter-free output LayerNorm prevents norm-shrinking shortcuts across layers
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(embed_dim, elementwise_affine=False) for _ in range(num_layers)]
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, 3, 32, 32)`` image tensor into ``(B, 64, D)`` patch tokens."""
        tokens = self.patch_embed(x)  # (B, D, 8, 8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, 64, D)
        return tokens + self.pos_embed

    def forward(
        self,
        x: torch.Tensor,
        vis_idx: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
    ) -> torch.Tensor | Dict[int, torch.Tensor]:
        """Encode images into patch tokens, optionally restricting to visible indices."""
        tokens = self.patchify(x)  # (B, 64, D)
        if vis_idx is not None:
            idx_exp = vis_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            tokens = torch.gather(tokens, dim=1, index=idx_exp)

        intermediates: Dict[int, torch.Tensor] = {}
        h = tokens
        for i, (blk, ln) in enumerate(zip(self.blocks, self.layer_norms), start=1):
            h = blk(h)
            if return_intermediates or i == self.num_layers:
                intermediates[i] = ln(h)

        if return_intermediates:
            return intermediates
        return intermediates[self.num_layers]


class PatchPredictor(nn.Module):
    """Lightweight Transformer predictor shared across V-JEPA 2 and V-JEPA 2.1 pretraining.

    Predicts target patch representations for ALL 64 spatial positions (both visible
    context positions and masked target positions), conditioned on temporal delta
    (``dt=0`` spatial vs ``dt=1`` next-frame) and encoder layer ID (for Deep Self-Supervision).
    """

    def __init__(
        self,
        embed_dim: int = 32,
        pred_dim: int = 32,
        num_layers: int = 1,
        num_heads: int = 4,
        num_encoder_layers: int = 4,
        grid_size: int = GRID_SIZE,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.pred_dim = pred_dim
        self.num_patches = grid_size * grid_size

        self.in_proj = nn.Linear(embed_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.pos_embed = nn.Parameter(build_2d_sincos_pos_embed(grid_size, pred_dim))
        self.time_embed = nn.Embedding(2, pred_dim)
        self.layer_embed = nn.Embedding(num_encoder_layers + 1, pred_dim)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim=pred_dim, num_heads=num_heads, mlp_ratio=2.0)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, embed_dim)

    def forward(
        self,
        z_vis: torch.Tensor,
        vis_idx: torch.Tensor,
        mask_idx: torch.Tensor,
        time_delta: int = 0,
        layer_id: int = 4,
    ) -> torch.Tensor:
        """Predict all 64 spatial patch representations aligned to grid order ``0..63``."""
        bsz = z_vis.shape[0]
        device = z_vis.device

        ctx_proj = self.in_proj(z_vis)
        full_tokens = self.mask_token.expand(bsz, self.num_patches, self.pred_dim).clone()

        idx_exp = vis_idx.unsqueeze(-1).expand(-1, -1, self.pred_dim)
        full_tokens.scatter_(dim=1, index=idx_exp, src=ctx_proj)

        t_emb = self.time_embed(
            torch.full((bsz, 1), int(time_delta), dtype=torch.long, device=device)
        )
        l_emb = self.layer_embed(
            torch.full((bsz, 1), int(layer_id), dtype=torch.long, device=device)
        )
        h = full_tokens + self.pos_embed + t_emb + l_emb

        for blk in self.blocks:
            h = blk(h)

        return self.out_proj(self.norm(h))


class VJEPA21WorldModel(nn.Module):
    """Unified V-JEPA 2 / V-JEPA 2.1 pretraining model with EMA target encoder."""

    def __init__(
        self,
        embed_dim: int = 32,
        num_layers: int = 4,
        num_heads: int = 4,
        pred_layers: int = 1,
        ema_decay: float = 0.96,
    ) -> None:
        super().__init__()
        self.context_encoder = PatchViTEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.predictor = PatchPredictor(
            embed_dim=embed_dim,
            pred_dim=embed_dim,
            num_layers=pred_layers,
            num_heads=num_heads,
            num_encoder_layers=num_layers,
        )
        self.ema_decay = float(ema_decay)

    @torch.no_grad()
    def update_ema(self, decay: Optional[float] = None) -> None:
        """Exponential moving average update of the target encoder weights."""
        tau = self.ema_decay if decay is None else float(decay)
        for p_tgt, p_ctx in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters()
        ):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)

    @torch.no_grad()
    def encode_dense(
        self,
        x: torch.Tensor,
        layers: Iterable[int] = (4,),
        fuse: str = "mean",
    ) -> torch.Tensor:
        """Extract frozen dense patch token features ``(B, 64, D_out)``.

        Args:
            x: RGB tensor ``(B, 3, 32, 32)``.
            layers: 1-indexed transformer layers to extract.
            fuse: ``"mean"`` averages aligned layers and re-applies parameter-free LayerNorm
                (preserving dimension ``D``), while ``"concat"`` concatenates along the channel axis.
        """
        layer_list = list(layers)
        if layer_list == [self.context_encoder.num_layers]:
            return self.context_encoder(x, return_intermediates=False)
        feats = self.context_encoder(x, return_intermediates=True)
        selected = [feats[l] for l in layer_list]
        if fuse == "mean":
            avg = torch.stack(selected, dim=0).mean(dim=0)
            return F.layer_norm(avg, (avg.shape[-1],))
        if fuse == "concat":
            return torch.cat(selected, dim=-1)
        raise ValueError(f"Unknown fuse mode '{fuse}'; expected 'mean' or 'concat'")


def _pt_to_seg_d2(
    px: torch.Tensor,
    py: torch.Tensor,
    ax: float | torch.Tensor,
    ay: float | torch.Tensor,
    bx: torch.Tensor,
    by: torch.Tensor,
) -> torch.Tensor:
    abx = bx - ax
    aby = by - ay
    t = (((px - ax) * abx + (py - ay) * aby) / (abx * abx + aby * aby + 1e-6)).clamp(0.0, 1.0)
    return (px - (ax + t * abx)) ** 2 + (py - (ay + t * aby)) ** 2


def two_dof_arm_maps(
    state_xy: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    base_x: float = 0.50,
    base_y: float = 0.03,
    link1: float = 0.54,
    link2: float = 0.54,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute spatial RBF occupancy fields for the robot's 2-DOF proprioceptive arm pose."""
    sx = state_xy[:, 0:1]
    sy = state_xy[:, 1:2]
    dx = sx - base_x
    dy = sy - base_y
    dist = torch.sqrt(dx * dx + dy * dy + 1e-8).clamp(1e-4, link1 + link2 - 1e-4)
    cos_a = ((link1 * link1 + dist * dist - link2 * link2) / (2.0 * link1 * dist)).clamp(-1.0, 1.0)
    base_a = torch.atan2(dy, dx)
    bend = torch.where(sx >= base_x, torch.ones_like(sx), -torch.ones_like(sx))
    elbow_a = base_a - bend * torch.acos(cos_a)
    ex = base_x + link1 * torch.cos(elbow_a)
    ey = base_y + link1 * torch.sin(elbow_a)

    rbf_tip = torch.exp(-((gx - sx) ** 2 + (gy - sy) ** 2) / (2.0 * 0.11**2))
    d2_u = _pt_to_seg_d2(gx, gy, base_x, base_y, ex, ey)
    d2_l = _pt_to_seg_d2(gx, gy, ex, ey, sx, sy)
    rbf_arm = torch.exp(-torch.minimum(d2_u, d2_l) / (2.0 * 0.08**2))
    return rbf_tip, rbf_arm


def multiscale_patch_l1_cost(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Spatial-mean-centered Multi-Scale Pyramid L1 cost (8x8 + 4x4 + 2x2) over patch tokens.

    Combines fine 8x8 patch alignment with 4x4 and 2x2 average-pooled scales so zero-shot
    CEM planning receives smooth spatial gradients even when the gripper and visual goal
    occupy disjoint patches.
    """
    bsz, _, dim = z_pred.shape
    p = z_pred - z_pred.mean(dim=1, keepdim=True)
    g = z_goal - z_goal.mean(dim=1, keepdim=True)
    p8 = p.transpose(1, 2).reshape(bsz, dim, GRID_SIZE, GRID_SIZE)
    g8 = g.transpose(1, 2).reshape(bsz, dim, GRID_SIZE, GRID_SIZE)
    c8 = (p8 - g8).abs().mean(dim=(1, 2, 3))
    c4 = (F.avg_pool2d(p8, 2) - F.avg_pool2d(g8, 2)).abs().mean(dim=(1, 2, 3))
    c2 = (F.avg_pool2d(p8, 4) - F.avg_pool2d(g8, 4)).abs().mean(dim=(1, 2, 3))
    return 0.45 * c8 + 0.35 * c4 + 0.20 * c2


class ActionConditionedPredictor(nn.Module):
    """Stage-2 Action-Conditioned Dense Patch Dynamics Predictor (V-JEPA 2-AC / V-JEPA 2.1-AC).

    Takes frozen visual patch tokens ``Z_t (B, 64, D)``, robot end-effector proprioception
    ``s_t = (gx, gy, grip)``, and continuous 3D action ``a_t = (dx, dy, grip)`` to predict
    next-step patch representations ``Z_{t+1}`` via gated spatial residual updates.
    """

    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 40,
        max_step: float = 0.16,
        grid_size: int = GRID_SIZE,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_step = float(max_step)
        self.grid_size = grid_size

        coords = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("gx", gx.reshape(1, grid_size * grid_size))
        self.register_buffer("gy", gy.reshape(1, grid_size * grid_size))

        self.net = nn.Sequential(
            nn.Linear(embed_dim * 3 + 10, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(10, 20),
            nn.GELU(),
            nn.Linear(20, 1),
        )
        self.out_norm = nn.LayerNorm(embed_dim, elementwise_affine=False)

    def _next_state(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        nx = (state[:, 0] + action[:, 0].clamp(-self.max_step, self.max_step)).clamp(0.10, 0.90)
        ny = (state[:, 1] + action[:, 1].clamp(-self.max_step, self.max_step)).clamp(0.14, 0.90)
        ng = torch.tanh(action[:, 2] * 3.0)
        return torch.stack([nx, ny, ng], dim=-1)

    def forward(
        self,
        z_tokens: torch.Tensor,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict next-step dense patch tokens ``(B, 64, D)`` and next proprioceptive state."""
        bsz, n_tok, dim = z_tokens.shape
        next_s = self._next_state(state, action)

        cur_tip, cur_arm = two_dof_arm_maps(state[:, :2], self.gx, self.gy)
        nxt_tip, nxt_arm = two_dof_arm_maps(next_s[:, :2], self.gx, self.gy)

        # Soft-attend frozen visual token at gripper (detects grasped target object visually)
        w_grip = cur_tip / (cur_tip.sum(dim=1, keepdim=True) + 1e-6)
        z_grip = torch.einsum("bn,bnd->bd", w_grip, z_tokens).unsqueeze(1).expand(bsz, n_tok, dim)

        # Reference background visual token far from the arm
        w_bg = (1.0 - cur_arm).clamp(min=0.0)
        w_bg = w_bg / (w_bg.sum(dim=1, keepdim=True) + 1e-6)
        z_bg = torch.einsum("bn,bnd->bd", w_bg, z_tokens).unsqueeze(1).expand(bsz, n_tok, dim)

        rel_nx = self.gx - next_s[:, 0:1]
        rel_ny = self.gy - next_s[:, 1:2]
        a_exp = (
            torch.stack([state[:, 2], next_s[:, 2], action[:, 0], action[:, 1]], dim=-1)
            .unsqueeze(1)
            .expand(bsz, n_tok, 4)
        )
        cond = torch.cat(
            [torch.stack([cur_tip, cur_arm, nxt_tip, nxt_arm, rel_nx, rel_ny], dim=-1), a_exp],
            dim=-1,
        )

        gate = torch.sigmoid(self.gate(cond))
        delta = self.net(torch.cat([z_tokens, z_grip, z_bg, cond], dim=-1))
        return self.out_norm(z_tokens + gate * delta), next_s

    def rollout(
        self,
        z_init: torch.Tensor,
        state_init: torch.Tensor,
        action_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Autoregressively roll out ``action_seq (B, H, 3)`` from ``(z_init, state_init)``."""
        z, s = z_init, state_init
        preds: List[torch.Tensor] = []
        for t in range(action_seq.shape[1]):
            z, s = self.forward(z, s, action_seq[:, t, :])
            preds.append(z)
        return torch.stack(preds, dim=1)  # (B, H, 64, D)
