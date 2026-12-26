"""Frozen-encoder dense visual representation probes.

Implements:
1. Frozen linear dense spatial segmentation head (mIoU, per-class IoU, patch & pixel accuracy)
2. Frozen per-patch linear spatial-softmax keypoint localization probe (gripper, object, edge, goal)
3. Dense patch cosine-similarity & PCA visualization helpers
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vjepa21.env import CLASS_NAMES, GRID_SIZE, NUM_CLASSES, PATCH_SIZE
from vjepa21.model import VJEPA21WorldModel


@torch.no_grad()
def extract_frozen_tokens(
    model: VJEPA21WorldModel,
    frames: torch.Tensor,
    layers: Iterable[int] = (4,),
    fuse: str = "mean",
    batch_size: int = 128,
) -> torch.Tensor:
    """Extract frozen patch token features ``(N, 64, D)`` in batches."""
    model.eval()
    outs = []
    for i in range(0, frames.shape[0], batch_size):
        batch = frames[i : i + batch_size]
        outs.append(model.encode_dense(batch, layers=layers, fuse=fuse))
    return torch.cat(outs, dim=0)


def compute_segmentation_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, float]:
    """Compute patch accuracy, per-class IoU, and mean IoU."""
    preds_flat = preds.reshape(-1)
    targets_flat = targets.reshape(-1)
    acc = float((preds_flat == targets_flat).mean())

    ious: Dict[str, float] = {}
    valid_ious = []
    for c in range(num_classes):
        pred_c = preds_flat == c
        tgt_c = targets_flat == c
        inter = float(np.logical_and(pred_c, tgt_c).sum())
        union = float(np.logical_or(pred_c, tgt_c).sum())
        iou = inter / union if union > 0 else 1.0
        ious[f"iou_{CLASS_NAMES[c]}"] = iou
        valid_ious.append(iou)

    result = {
        "miou": float(np.mean(valid_ious)),
        "patch_acc": acc,
    }
    result.update(ious)
    return result


def evaluate_dense_segmentation(
    train_tokens: torch.Tensor,
    train_patch_masks: torch.Tensor,
    test_tokens: torch.Tensor,
    test_patch_masks: torch.Tensor,
    test_pixel_masks: torch.Tensor | None = None,
    epochs: int = 80,
    lr: float = 0.08,
    seed: int = 0,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Train a frozen linear classifier ``nn.Linear(D, 4)`` on patch tokens and evaluate."""
    torch.manual_seed(seed)
    dim = train_tokens.shape[-1]
    head = nn.Linear(dim, NUM_CLASSES)

    x_tr = train_tokens.reshape(-1, dim)
    y_tr = train_patch_masks.reshape(-1)
    x_te = test_tokens.reshape(-1, dim)
    y_te = test_patch_masks.reshape(-1)

    # Mild inverse-sqrt class weights so small objects aren't drowned out by background
    counts = torch.bincount(y_tr, minlength=NUM_CLASSES).float().clamp(min=1.0)
    class_weights = (counts.sum() / counts).sqrt()
    class_weights = class_weights / class_weights.mean()

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        logits = head(x_tr)
        loss = F.cross_entropy(logits, y_tr, weight=class_weights)
        loss.backward()
        opt.step()

    with torch.no_grad():
        test_logits = head(x_te)
        test_preds_flat = test_logits.argmax(dim=-1).numpy()
        test_preds_grid = test_preds_flat.reshape(-1, GRID_SIZE, GRID_SIZE)

    metrics = compute_segmentation_metrics(test_preds_grid, test_patch_masks.numpy())

    if test_pixel_masks is not None:
        # Nearest-neighbor upsample 8x8 patch predictions to 32x32 pixel grid
        up = np.repeat(np.repeat(test_preds_grid, PATCH_SIZE, axis=1), PATCH_SIZE, axis=2)
        metrics["pixel_acc"] = float((up == test_pixel_masks.numpy()).mean())

    return metrics, test_preds_grid


class LinearSpatialKeypointProbe(nn.Module):
    """Per-patch linear spatial heatmap + soft-argmax keypoint localizer.

    Each patch token ``z_i`` is scored independently by a single linear weight vector
    for each keypoint; spatial soft-argmax computes the predicted ``(x, y)`` coordinate.
    This directly measures whether individual patch tokens preserve sharp local geometry.
    """

    def __init__(self, embed_dim: int, num_keypoints: int = 4, grid_size: int = GRID_SIZE) -> None:
        super().__init__()
        self.head = nn.Linear(embed_dim, num_keypoints)
        self.log_temp = nn.Parameter(torch.zeros(num_keypoints))

        coords = (torch.arange(grid_size, dtype=torch.float32) + 0.5) / float(grid_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, 64, D) -> logits: (B, 64, K)
        logits = self.head(tokens)
        temp = torch.exp(self.log_temp).clamp(0.1, 10.0)
        probs = F.softmax(logits * temp.view(1, 1, -1), dim=1)  # (B, 64, K)
        # Expected (x, y) per keypoint: (B, K, 2)
        xy = torch.einsum("bnk,nc->bkc", probs, self.grid_xy)
        return xy.reshape(tokens.shape[0], -1)  # (B, 2*K)


def evaluate_keypoint_localization(
    train_tokens: torch.Tensor,
    train_keypoints: torch.Tensor,
    test_tokens: torch.Tensor,
    test_keypoints: torch.Tensor,
    epochs: int = 120,
    lr: float = 0.05,
    seed: int = 0,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Train frozen per-patch linear spatial keypoint probe and evaluate localization error."""
    torch.manual_seed(seed)
    dim = train_tokens.shape[-1]
    num_kp = train_keypoints.shape[-1] // 2
    probe = LinearSpatialKeypointProbe(dim, num_keypoints=num_kp)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(epochs):
        opt.zero_grad()
        pred = probe(train_tokens)
        loss = F.smooth_l1_loss(pred, train_keypoints, beta=0.05)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_te = probe(test_tokens).numpy()
    tgt_te = test_keypoints.numpy()

    pred_xy = pred_te.reshape(-1, num_kp, 2)
    tgt_xy = tgt_te.reshape(-1, num_kp, 2)
    dists = np.linalg.norm(pred_xy - tgt_xy, axis=-1)  # (N, 4)

    # Keypoint order: 0=gripper, 1=object_center, 2=object_edge, 3=goal
    mean_err = float(dists.mean())
    return (
        {
            "mean_kp_error_norm": mean_err,
            "mean_kp_error_px": mean_err * 32.0,
            "gripper_error_px": float(dists[:, 0].mean() * 32.0),
            "object_center_error_px": float(dists[:, 1].mean() * 32.0),
            "object_edge_error_px": float(dists[:, 2].mean() * 32.0),
            "goal_error_px": float(dists[:, 3].mean() * 32.0),
        },
        pred_xy,
    )
