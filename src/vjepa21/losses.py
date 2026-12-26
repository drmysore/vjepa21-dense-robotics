"""Pretraining objectives: V-JEPA 2 baseline vs V-JEPA 2.1 Dense Predictive Loss + Deep Self-Supervision.

Includes position-debiased SIGReg (isotropic variance-covariance regularization) which
centers each spatial patch position across the batch so ViT positional embeddings cannot
serve as a trivial shortcut against dimensional collapse.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from vjepa21.env import GRID_SIZE
from vjepa21.model import VJEPA21WorldModel


def _gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather token subsets ``(B, K, D)`` from ``(B, N, D)`` using ``(B, K)`` indices."""
    idx_exp = indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
    return torch.gather(tokens, dim=1, index=idx_exp)


def _compute_distance_weights(
    vis_idx: torch.Tensor,
    mask_idx: torch.Tensor,
    grid_size: int = GRID_SIZE,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Distance-based weighting for masked tokens (V-JEPA 2.1 arXiv:2603.14482)."""
    vis_y = (vis_idx // grid_size).float()
    vis_x = (vis_idx % grid_size).float()
    mask_y = (mask_idx // grid_size).float()
    mask_x = (mask_idx % grid_size).float()

    dy = mask_y.unsqueeze(-1) - vis_y.unsqueeze(1)
    dx = mask_x.unsqueeze(-1) - vis_x.unsqueeze(1)
    min_dist = torch.sqrt(dx * dx + dy * dy + 1e-6).min(dim=-1).values  # (B, N_mask)

    weights = torch.exp(-alpha * (min_dist - 1.0).clamp(min=0.0))
    weights = weights / (weights.mean(dim=-1, keepdim=True) + 1e-6)
    return weights


def sigreg_loss(
    tokens: torch.Tensor,
    patch_idx: Optional[torch.Tensor] = None,
    num_patches: int = GRID_SIZE * GRID_SIZE,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Position-debiased isotropic anti-collapse regularizer (SIGReg / variance-covariance).

    When ``patch_idx`` ``(B, K)`` is provided, subtracts the per-spatial-position batch mean
    before measuring variance and off-diagonal covariance. This guarantees that static 2D
    positional embeddings cannot satisfy the variance objective—every spatial slot must
    encode genuine visual content variation across frames.
    """
    bsz, n_tok, dim = tokens.shape
    flat_z = tokens.reshape(bsz * n_tok, dim)

    if patch_idx is not None:
        flat_i = patch_idx.reshape(bsz * n_tok)
        sums = torch.zeros(num_patches, dim, device=tokens.device, dtype=tokens.dtype)
        cnts = torch.zeros(num_patches, 1, device=tokens.device, dtype=tokens.dtype)
        sums.index_add_(0, flat_i, flat_z)
        cnts.index_add_(0, flat_i, torch.ones(bsz * n_tok, 1, device=tokens.device, dtype=tokens.dtype))
        means = sums / cnts.clamp(min=1.0)
        z = flat_z - means[flat_i]
    else:
        z = flat_z - flat_z.mean(dim=0, keepdim=True)

    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()

    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(dim)
    return var_loss + 0.15 * cov_loss


def spatial_diversity_loss(tokens: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Prevent within-frame spatial homogenization across visible patch tokens."""
    centered = tokens - tokens.mean(dim=1, keepdim=True)
    spatial_std = torch.sqrt(centered.var(dim=1, unbiased=False) + eps)
    return F.relu(0.75 - spatial_std).mean()


def vjepa2_loss(
    model: VJEPA21WorldModel,
    frames_t: torch.Tensor,
    frames_t1: torch.Tensor,
    vis_idx: torch.Tensor,
    mask_idx: torch.Tensor,
    sigreg_weight: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """V-JEPA 2 Baseline Loss: masked-only predictive loss on the final encoder layer (layer 4)."""
    final_layer = model.context_encoder.num_layers

    ctx_feats = model.context_encoder(frames_t, vis_idx=vis_idx, return_intermediates=True)
    z_vis_last = ctx_feats[final_layer]

    with torch.no_grad():
        tgt_t_last = model.target_encoder(frames_t, vis_idx=None, return_intermediates=True)[final_layer]
        tgt_t1_last = model.target_encoder(frames_t1, vis_idx=None, return_intermediates=True)[final_layer]

    pred_t_all = model.predictor(z_vis_last, vis_idx, mask_idx, time_delta=0, layer_id=final_layer)
    pred_t1_all = model.predictor(z_vis_last, vis_idx, mask_idx, time_delta=1, layer_id=final_layer)

    loss_spatial_mask = F.smooth_l1_loss(
        _gather_tokens(pred_t_all, mask_idx), _gather_tokens(tgt_t_last, mask_idx)
    )
    loss_temporal_mask = F.smooth_l1_loss(
        _gather_tokens(pred_t1_all, mask_idx), _gather_tokens(tgt_t1_last, mask_idx)
    )
    loss_pred = 0.65 * loss_spatial_mask + 0.35 * loss_temporal_mask

    loss_reg = sigreg_loss(z_vis_last, patch_idx=vis_idx, num_patches=model.context_encoder.num_patches)
    total = loss_pred + sigreg_weight * loss_reg

    return total, {
        "total": float(total.item()),
        "pred_mask": float(loss_pred.item()),
        "pred_vis": 0.0,
        "reg": float(loss_reg.item()),
    }


def vjepa21_dense_deep_loss(
    model: VJEPA21WorldModel,
    frames_t: torch.Tensor,
    frames_t1: torch.Tensor,
    vis_idx: torch.Tensor,
    mask_idx: torch.Tensor,
    deep_layers: Sequence[int] = (2, 3, 4),
    layer_weights: Sequence[float] = (0.35, 0.55, 1.0),
    vis_loss_weight: float = 0.70,
    sigreg_weight: float = 0.15,
    spatial_div_weight: float = 0.20,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """V-JEPA 2.1 Recipe: Dense Predictive Loss + Deep Self-Supervision (arXiv:2603.14482).

    1. **Dense Predictive Loss**: Supervises BOTH distance-weighted masked target tokens
       AND visible context tokens (anchoring every patch token to its exact full-scene
       unmasked EMA target to preserve crisp object & gripper boundaries).
    2. **Deep Self-Supervision**: Applies the dense predictive objective across multiple
       intermediate transformer blocks (layers 2, 3, and 4) in addition to temporal masked
       dynamics prediction at the final layer.
    """
    assert len(deep_layers) == len(layer_weights)
    final_layer = model.context_encoder.num_layers
    num_patches = model.context_encoder.num_patches

    ctx_feats = model.context_encoder(frames_t, vis_idx=vis_idx, return_intermediates=True)
    with torch.no_grad():
        tgt_t_feats = model.target_encoder(frames_t, vis_idx=None, return_intermediates=True)
        tgt_t1_last = model.target_encoder(frames_t1, vis_idx=None, return_intermediates=True)[final_layer]

    dist_w = _compute_distance_weights(vis_idx, mask_idx, grid_size=model.context_encoder.grid_size)
    weight_sum = float(sum(layer_weights))

    total_mask_loss = torch.zeros((), device=frames_t.device)
    total_vis_loss = torch.zeros((), device=frames_t.device)
    total_reg_loss = torch.zeros((), device=frames_t.device)
    total_sdiv_loss = torch.zeros((), device=frames_t.device)

    for layer_id, lw in zip(deep_layers, layer_weights):
        norm_w = float(lw) / weight_sum
        z_vis_l = ctx_feats[layer_id]
        tgt_t_l = tgt_t_feats[layer_id]

        pred_t_all = model.predictor(z_vis_l, vis_idx, mask_idx, time_delta=0, layer_id=layer_id)

        # (a) Distance-weighted masked target token loss
        err_m = F.smooth_l1_loss(
            _gather_tokens(pred_t_all, mask_idx),
            _gather_tokens(tgt_t_l, mask_idx),
            reduction="none",
        ).mean(dim=-1)
        layer_mask_loss = (err_m * dist_w).mean()

        # (b) Visible context token dense predictive loss (predictor + direct local alignment)
        tgt_v = _gather_tokens(tgt_t_l, vis_idx)
        layer_vis_loss = 0.55 * F.smooth_l1_loss(
            _gather_tokens(pred_t_all, vis_idx), tgt_v
        ) + 0.45 * F.smooth_l1_loss(z_vis_l, tgt_v)

        total_mask_loss = total_mask_loss + norm_w * layer_mask_loss
        total_vis_loss = total_vis_loss + norm_w * layer_vis_loss
        total_reg_loss = total_reg_loss + norm_w * sigreg_loss(
            z_vis_l, patch_idx=vis_idx, num_patches=num_patches
        )
        total_sdiv_loss = total_sdiv_loss + norm_w * spatial_diversity_loss(z_vis_l)

    # Temporal next-frame masked dynamics supervision at final layer (matching V-JEPA 2)
    pred_t1_all = model.predictor(
        ctx_feats[final_layer], vis_idx, mask_idx, time_delta=1, layer_id=final_layer
    )
    loss_temporal_mask = F.smooth_l1_loss(
        _gather_tokens(pred_t1_all, mask_idx), _gather_tokens(tgt_t1_last, mask_idx)
    )

    total = (
        0.65 * total_mask_loss
        + 0.35 * loss_temporal_mask
        + vis_loss_weight * total_vis_loss
        + sigreg_weight * total_reg_loss
        + spatial_div_weight * total_sdiv_loss
    )
    return total, {
        "total": float(total.item()),
        "pred_mask": float((0.65 * total_mask_loss + 0.35 * loss_temporal_mask).item()),
        "pred_vis": float(total_vis_loss.item()),
        "reg": float(total_reg_loss.item()),
    }
