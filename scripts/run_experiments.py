"""End-to-end V-JEPA 2 vs V-JEPA 2.1 pretraining, dense feature probing, and robotic CEM evaluation.

Reproduces the core findings of V-JEPA 2.1 (arXiv:2603.14482) on a pixel-rendered 32x32
tabletop robotic grasping & pick-and-place arena:
  1. Stage-1 self-supervised pretraining on identical unlabeled video clips and identical
     4-layer Patch-ViT architecture:
       - V-JEPA 2 Baseline: masked-only predictive loss on layer 4 only.
       - V-JEPA 2.1 Recipe: Dense Predictive Loss (visible + masked tokens) + Deep
         Self-Supervision (layers 2, 3, and 4).
  2. Frozen dense representation evaluation:
       - Linear dense spatial segmentation (mIoU, per-class IoU, patch & pixel accuracy).
       - Per-patch linear spatial-softmax keypoint localization (gripper, object, edge, goal).
  3. Stage-2 Action-Conditioned Predictor (V-JEPA 2-AC vs V-JEPA 2.1-AC) trained on frozen
     encoder patch tokens and evaluated on zero-shot visual-goal robotic reaching &
     pick-and-place via CEM.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Enforce single-threaded CPU execution for reproducible multi-agent runs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
import torch.nn.functional as F

# Allow running directly as `python scripts/run_experiments.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vjepa21.dataset import (
    generate_robot_trajectories,
    generate_unlabeled_clips,
    sample_block_masks,
)
from vjepa21.env import CLASS_NAMES, GRID_SIZE, PATCH_SIZE, TabletopGraspEnv
from vjepa21.losses import vjepa2_loss, vjepa21_dense_deep_loss
from vjepa21.model import VJEPA21WorldModel
from vjepa21.planner import evaluate_robotic_control, train_action_conditioned_predictor
from vjepa21.probes import (
    evaluate_dense_segmentation,
    evaluate_keypoint_localization,
    extract_frozen_tokens,
)


def pretrain_world_model(
    base_model: VJEPA21WorldModel,
    frames_t: torch.Tensor,
    frames_t1: torch.Tensor,
    recipe: str,
    epochs: int = 11,
    batch_size: int = 40,
    lr: float = 3.5e-3,
    mask_ratio: float = 0.75,
    seed: int = 42,
) -> Tuple[VJEPA21WorldModel, List[float]]:
    """Train a deep copy of ``base_model`` with either 'vjepa2' or 'vjepa21' recipe."""
    assert recipe in ("vjepa2", "vjepa21")
    model = copy.deepcopy(base_model)
    model.train()

    params = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    n = frames_t.shape[0]
    gen = torch.Generator().manual_seed(seed)
    mask_gen = torch.Generator().manual_seed(seed + 777)
    loss_history: List[float] = []

    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        ep_loss = 0.0
        n_batches = 0
        progress = ep / max(epochs - 1, 1)
        ema_decay = 0.95 + 0.035 * progress

        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            ft = frames_t[idx]
            ft1 = frames_t1[idx]
            vis_idx, mask_idx, _ = sample_block_masks(
                batch_size=ft.shape[0],
                grid_size=GRID_SIZE,
                mask_ratio=mask_ratio,
                device=ft.device,
                generator=mask_gen,
            )

            opt.zero_grad()
            if recipe == "vjepa2":
                loss, _ = vjepa2_loss(model, ft, ft1, vis_idx, mask_idx)
            else:
                loss, _ = vjepa21_dense_deep_loss(model, ft, ft1, vis_idx, mask_idx)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            model.update_ema(decay=ema_decay)

            ep_loss += float(loss.item())
            n_batches += 1

        loss_history.append(ep_loss / max(n_batches, 1))

    model.eval()
    return model, loss_history


def compute_patch_pca_rgb(tokens_single: np.ndarray) -> np.ndarray:
    """Project ``(64, D)`` patch tokens to an 8x8x3 RGB visualization via top-3 PCA."""
    z = tokens_single - tokens_single.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    proj = z @ vt[:3].T
    pmin = proj.min(axis=0, keepdims=True)
    pmax = proj.max(axis=0, keepdims=True)
    norm = (proj - pmin) / (pmax - pmin + 1e-6)
    return norm.reshape(GRID_SIZE, GRID_SIZE, 3)


def compute_object_cosine_map(tokens_single: np.ndarray, patch_mask: np.ndarray) -> np.ndarray:
    """Compute 8x8 cosine similarity heatmap relative to the target object patch."""
    obj_positions = np.argwhere(patch_mask.reshape(-1) == 2)
    query_idx = int(obj_positions[0, 0]) if len(obj_positions) > 0 else 36
    # Center spatially before cosine similarity so foreground similarity is crisp
    z = tokens_single - tokens_single.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8
    unit = z / norms
    sim = unit @ unit[query_idx]
    return sim.reshape(GRID_SIZE, GRID_SIZE)


def plot_dense_features_comparison(
    out_path: Path,
    sample_rgb: np.ndarray,
    sample_patch_mask: np.ndarray,
    v2_tokens_sample: np.ndarray,
    v21_tokens_sample: np.ndarray,
    v2_pred_mask: np.ndarray,
    v21_pred_mask: np.ndarray,
    v2_seg: Dict[str, float],
    v21_seg: Dict[str, float],
    v2_kp: Dict[str, float],
    v21_kp: Dict[str, float],
) -> None:
    """Create publication-quality dense feature & probing comparison figure."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(14.5, 7.8), dpi=180)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.08], hspace=0.38, wspace=0.36)

    seg_cmap = ListedColormap(["#2b303a", "#58a6ff", "#f94144", "#2ec4b6"])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(np.transpose(sample_rgb, (1, 2, 0)))
    ax0.set_title("Unseen RGB Input\n(32×32 Tabletop)", fontsize=9.5)
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(sample_patch_mask, cmap=seg_cmap, vmin=0, vmax=3, interpolation="nearest")
    ax1.set_title("GT Dense Mask\n(BG / Arm / Obj / Goal)", fontsize=9.5)
    ax1.axis("off")

    pca_v2 = compute_patch_pca_rgb(v2_tokens_sample)
    pca_v21 = compute_patch_pca_rgb(v21_tokens_sample)
    sim_v2 = compute_object_cosine_map(v2_tokens_sample, sample_patch_mask)
    sim_v21 = compute_object_cosine_map(v21_tokens_sample, sample_patch_mask)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(np.concatenate([pca_v2, np.ones((8, 1, 3)), pca_v21], axis=1), interpolation="nearest")
    ax2.set_title("Patch PCA (8×8)\nV-JEPA 2 | V-JEPA 2.1", fontsize=9.5)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 3])
    sep = np.full((8, 1), np.nan)
    sim_comb = np.concatenate([sim_v2, sep, sim_v21], axis=1)
    im = ax3.imshow(sim_comb, cmap="magma", vmin=-0.3, vmax=1.0, interpolation="nearest")
    ax3.set_title("Object Cosine Sim.\nV-JEPA 2 | V-JEPA 2.1", fontsize=9.5)
    ax3.axis("off")
    cbar = plt.colorbar(im, ax=ax3, orientation="horizontal", fraction=0.06, pad=0.06)
    cbar.ax.tick_params(labelsize=7.5)

    ax4 = fig.add_subplot(gs[0, 4])
    mask_comb = np.concatenate([v2_pred_mask, np.full((8, 1), -1), v21_pred_mask], axis=1)
    masked_arr = np.ma.masked_where(mask_comb < 0, mask_comb)
    ax4.imshow(masked_arr, cmap=seg_cmap, vmin=0, vmax=3, interpolation="nearest")
    ax4.set_title("Linear Seg. Pred.\nV-JEPA 2 | V-JEPA 2.1", fontsize=9.5)
    ax4.axis("off")

    ax_seg = fig.add_subplot(gs[1, :3])
    seg_labels = ["mIoU", "Pixel Acc", "Gripper IoU", "Object IoU", "Goal IoU"]
    v2_vals = [
        v2_seg["miou"] * 100.0,
        v2_seg["pixel_acc"] * 100.0,
        v2_seg["iou_gripper"] * 100.0,
        v2_seg["iou_object"] * 100.0,
        v2_seg["iou_goal_zone"] * 100.0,
    ]
    v21_vals = [
        v21_seg["miou"] * 100.0,
        v21_seg["pixel_acc"] * 100.0,
        v21_seg["iou_gripper"] * 100.0,
        v21_seg["iou_object"] * 100.0,
        v21_seg["iou_goal_zone"] * 100.0,
    ]
    x = np.arange(len(seg_labels))
    w = 0.35
    b1 = ax_seg.bar(x - w / 2, v2_vals, w, label="V-JEPA 2 (Masked, Layer 4)", color="#6c757d")
    b2 = ax_seg.bar(
        x + w / 2,
        v21_vals,
        w,
        label="V-JEPA 2.1 (Dense Loss + Deep Supervision)",
        color="#2563eb",
    )
    ax_seg.set_xticks(x)
    ax_seg.set_xticklabels(seg_labels)
    ax_seg.set_ylabel("Score (%) ↑")
    ax_seg.set_ylim(0, 114)
    ax_seg.set_title("Frozen Linear Dense Spatial Segmentation (Held-Out Scenes)")
    ax_seg.legend(loc="upper right", frameon=False, fontsize=8.5)
    for bar in b1:
        ax_seg.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar in b2:
        ax_seg.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#1d4ed8",
        )

    ax_kp = fig.add_subplot(gs[1, 3:])
    kp_labels = ["Mean KP", "Gripper", "Obj Ctr", "Obj Edge", "Goal"]
    v2_kp_vals = [
        v2_kp["mean_kp_error_px"],
        v2_kp["gripper_error_px"],
        v2_kp["object_center_error_px"],
        v2_kp["object_edge_error_px"],
        v2_kp["goal_error_px"],
    ]
    v21_kp_vals = [
        v21_kp["mean_kp_error_px"],
        v21_kp["gripper_error_px"],
        v21_kp["object_center_error_px"],
        v21_kp["object_edge_error_px"],
        v21_kp["goal_error_px"],
    ]
    xk = np.arange(len(kp_labels))
    k1 = ax_kp.bar(xk - w / 2, v2_kp_vals, w, label="V-JEPA 2", color="#6c757d")
    k2 = ax_kp.bar(xk + w / 2, v21_kp_vals, w, label="V-JEPA 2.1", color="#059669")
    ax_kp.set_xticks(xk)
    ax_kp.set_xticklabels(kp_labels)
    ax_kp.set_ylabel("Localization Error (px) ↓")
    ax_kp.set_ylim(0, max(v2_kp_vals + v21_kp_vals) * 1.28)
    ax_kp.set_title("Frozen Patch Keypoint Localization Error (Lower is Better)")
    ax_kp.legend(loc="upper right", frameon=False, fontsize=8.5)
    for bar in k1:
        ax_kp.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar in k2:
        ax_kp.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#047857",
        )

    fig.suptitle(
        "V-JEPA 2 vs V-JEPA 2.1: Dense Predictive Loss & Deep Self-Supervision Feature Quality",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_robotic_grasping_eval(
    out_path: Path,
    rand_ctrl: Dict[str, float],
    v2_ctrl: Dict[str, float],
    v21_ctrl: Dict[str, float],
    rollout_frames: List[np.ndarray],
    goal_frame: np.ndarray,
) -> None:
    """Create publication-quality robotic grasping & pick-and-place evaluation figure."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(14.0, 7.4), dpi=180)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 0.95], hspace=0.44, wspace=0.42)

    ax_sr = fig.add_subplot(gs[0, :4])
    metrics_labels = ["Zero-Shot Reach", "PnP Grasp", "PnP Pick-and-Place"]
    rand_vals = [
        rand_ctrl["reach_success_rate"] * 100.0,
        rand_ctrl["pnp_grasp_rate"] * 100.0,
        rand_ctrl["pnp_success_rate"] * 100.0,
    ]
    v2_vals = [
        v2_ctrl["reach_success_rate"] * 100.0,
        v2_ctrl["pnp_grasp_rate"] * 100.0,
        v2_ctrl["pnp_success_rate"] * 100.0,
    ]
    v21_vals = [
        v21_ctrl["reach_success_rate"] * 100.0,
        v21_ctrl["pnp_grasp_rate"] * 100.0,
        v21_ctrl["pnp_success_rate"] * 100.0,
    ]

    x = np.arange(len(metrics_labels))
    w = 0.25
    b0 = ax_sr.bar(x - w, rand_vals, w, label="Random Policy", color="#adb5bd")
    b1 = ax_sr.bar(x, v2_vals, w, label="V-JEPA 2-AC (CEM)", color="#6c757d")
    b2 = ax_sr.bar(x + w, v21_vals, w, label="V-JEPA 2.1-AC (CEM)", color="#2563eb")
    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(metrics_labels)
    ax_sr.set_ylabel("Success Rate (%) ↑")
    ax_sr.set_ylim(0, 108)
    ax_sr.set_title("Zero-Shot Visual-Goal Manipulation on Unseen Tabletop Layouts")
    ax_sr.legend(loc="upper right", frameon=False, fontsize=8.5)
    for bars, col, bold in [(b0, "#495057", False), (b1, "#343a40", False), (b2, "#1d4ed8", True)]:
        for bar in bars:
            ax_sr.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.8,
                f"{bar.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold" if bold else "normal",
                color=col,
            )

    ax_dist = fig.add_subplot(gs[0, 4:])
    methods = ["Random", "V-JEPA 2\nAC", "V-JEPA 2.1\nAC"]
    dists = [
        rand_ctrl["pnp_mean_final_obj_dist"],
        v2_ctrl["pnp_mean_final_obj_dist"],
        v21_ctrl["pnp_mean_final_obj_dist"],
    ]
    colors = ["#adb5bd", "#6c757d", "#059669"]
    bars = ax_dist.bar(methods, dists, width=0.52, color=colors)
    ax_dist.set_ylabel("Final Object–Goal Dist. ↓")
    ax_dist.set_ylim(0, max(dists) * 1.28)
    ax_dist.set_title("Pick-and-Place Precision")
    for bar, is_best in zip(bars, [False, False, True]):
        ax_dist.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if is_best else "normal",
            color="#047857" if is_best else "#343a40",
        )

    n_frames = len(rollout_frames)
    if n_frames >= 5:
        idxs = np.linspace(0, n_frames - 1, 5).round().astype(int).tolist()
    else:
        idxs = list(range(n_frames)) + [n_frames - 1] * (5 - n_frames)

    for col_i, f_idx in enumerate(idxs):
        ax_f = fig.add_subplot(gs[1, col_i])
        ax_f.imshow(np.transpose(rollout_frames[f_idx], (1, 2, 0)))
        ax_f.set_title(f"Step t={f_idx}")
        ax_f.axis("off")

    ax_g = fig.add_subplot(gs[1, 5])
    ax_g.imshow(np.transpose(goal_frame, (1, 2, 0)))
    ax_g.set_title("Visual Goal\n(Target Image)", fontweight="bold", color="#047857")
    for spine in ax_g.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#059669")
        spine.set_linewidth(2.0)
    ax_g.set_xticks([])
    ax_g.set_yticks([])

    fig.suptitle(
        "Stage-2 Action-Conditioned Robotic Manipulation (V-JEPA 2.1-AC Zero-Shot CEM Planning)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)
    t_start = time.perf_counter()

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Generating unlabeled video clips and held-out dense evaluation scenes...", flush=True)
    train_clips = generate_unlabeled_clips(num_episodes=40, steps_per_episode=8, seed=42)
    test_clips = generate_unlabeled_clips(num_episodes=24, steps_per_episode=6, seed=2026)

    # Identical initialization for fair apples-to-apples V-JEPA 2 vs V-JEPA 2.1 comparison
    torch.manual_seed(42)
    base_model = VJEPA21WorldModel(embed_dim=32, num_layers=4, num_heads=4, pred_layers=1)

    print("[2/5] Pretraining V-JEPA 2 Baseline vs V-JEPA 2.1 (Dense Loss + Deep Supervision)...", flush=True)
    t0 = time.perf_counter()
    model_v2, hist_v2 = pretrain_world_model(
        base_model,
        train_clips["frames_t"],
        train_clips["frames_t1"],
        recipe="vjepa2",
        epochs=11,
        batch_size=40,
        lr=3.5e-3,
        mask_ratio=0.75,
        seed=42,
    )
    t_v2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    model_v21, hist_v21 = pretrain_world_model(
        base_model,
        train_clips["frames_t"],
        train_clips["frames_t1"],
        recipe="vjepa21",
        epochs=11,
        batch_size=40,
        lr=3.5e-3,
        mask_ratio=0.75,
        seed=42,
    )
    t_v21 = time.perf_counter() - t0
    print(f"      Pretraining finished: V-JEPA 2 ({t_v2:.1f}s), V-JEPA 2.1 ({t_v21:.1f}s)", flush=True)

    print("[3/5] Evaluating frozen dense spatial segmentation & keypoint localization probes...", flush=True)
    # V-JEPA 2: final-layer (layer 4) tokens; V-JEPA 2.1: both layer 4 AND deeply-supervised fused (2,3,4)
    v2_tr_l4 = extract_frozen_tokens(model_v2, train_clips["frames_t"], layers=(4,))
    v2_te_l4 = extract_frozen_tokens(model_v2, test_clips["frames_t"], layers=(4,))

    v21_tr_l4 = extract_frozen_tokens(model_v21, train_clips["frames_t"], layers=(4,))
    v21_te_l4 = extract_frozen_tokens(model_v21, test_clips["frames_t"], layers=(4,))

    v21_tr_deep = extract_frozen_tokens(model_v21, train_clips["frames_t"], layers=(2, 3, 4), fuse="mean")
    v21_te_deep = extract_frozen_tokens(model_v21, test_clips["frames_t"], layers=(2, 3, 4), fuse="mean")

    v2_seg_l4, v2_pred_masks = evaluate_dense_segmentation(
        v2_tr_l4,
        train_clips["patch_masks"],
        v2_te_l4,
        test_clips["patch_masks"],
        test_pixel_masks=test_clips["pixel_masks"],
        seed=0,
    )
    v21_seg_l4, _ = evaluate_dense_segmentation(
        v21_tr_l4,
        train_clips["patch_masks"],
        v21_te_l4,
        test_clips["patch_masks"],
        test_pixel_masks=test_clips["pixel_masks"],
        seed=0,
    )
    v21_seg_deep, v21_pred_masks = evaluate_dense_segmentation(
        v21_tr_deep,
        train_clips["patch_masks"],
        v21_te_deep,
        test_clips["patch_masks"],
        test_pixel_masks=test_clips["pixel_masks"],
        seed=0,
    )

    v2_kp, _ = evaluate_keypoint_localization(
        v2_tr_l4, train_clips["keypoints"], v2_te_l4, test_clips["keypoints"], epochs=150, lr=0.06, seed=0
    )
    v21_kp_l4, _ = evaluate_keypoint_localization(
        v21_tr_l4, train_clips["keypoints"], v21_te_l4, test_clips["keypoints"], epochs=150, lr=0.06, seed=0
    )
    v21_kp_deep, _ = evaluate_keypoint_localization(
        v21_tr_deep, train_clips["keypoints"], v21_te_deep, test_clips["keypoints"], epochs=150, lr=0.06, seed=0
    )

    print(
        f"      Dense Seg mIoU (L4):     V-JEPA 2 = {v2_seg_l4['miou']:.3f} vs V-JEPA 2.1 (L4) = {v21_seg_l4['miou']:.3f} | V-JEPA 2.1 (Deep 2-4) = {v21_seg_deep['miou']:.3f}",
        flush=True,
    )
    print(
        f"      Mean KP Error (px):      V-JEPA 2 = {v2_kp['mean_kp_error_px']:.2f} vs V-JEPA 2.1 (L4) = {v21_kp_l4['mean_kp_error_px']:.2f} | V-JEPA 2.1 (Deep 2-4) = {v21_kp_deep['mean_kp_error_px']:.2f}",
        flush=True,
    )

    print("[4/5] Stage-2: Training frozen-encoder Action-Conditioned Predictors...", flush=True)
    t0 = time.perf_counter()
    trajs = generate_robot_trajectories(
        num_episodes=96, episode_length=8, seed=123, grasp_radius=0.10, goal_radius=0.11
    )
    ac_v2, ac_v2_stats = train_action_conditioned_predictor(
        model_v2, trajs, layers=(4,), fuse="mean", epochs=18, batch_size=48, lr=4.5e-3, rollout_steps=2, seed=7
    )
    ac_v21, ac_v21_stats = train_action_conditioned_predictor(
        model_v21, trajs, layers=(2, 3, 4), fuse="mean", epochs=18, batch_size=48, lr=4.5e-3, rollout_steps=2, seed=7
    )
    print(
        f"      AC trained in {time.perf_counter()-t0:.1f}s | 1-step Cosine: V-JEPA 2-AC={ac_v2_stats['val_cos_1step']:.3f}, V-JEPA 2.1-AC={ac_v21_stats['val_cos_1step']:.3f}",
        flush=True,
    )

    print("[5/5] Evaluating Zero-Shot Visual-Goal Robotic Reaching & Pick-and-Place via CEM...", flush=True)
    t0 = time.perf_counter()
    rand_ctrl, _, _ = evaluate_robotic_control(
        None, None, num_episodes=20, grasp_radius=0.10, goal_radius=0.11, eval_seed_offset=9000
    )
    v2_ctrl, _, _ = evaluate_robotic_control(
        model_v2, ac_v2, layers=(4,), fuse="mean", num_episodes=20, grasp_radius=0.10, goal_radius=0.11, eval_seed_offset=9000
    )
    v21_ctrl, rollout_frames, rollout_goal = evaluate_robotic_control(
        model_v21,
        ac_v21,
        layers=(2, 3, 4),
        fuse="mean",
        num_episodes=20,
        grasp_radius=0.10,
        goal_radius=0.11,
        eval_seed_offset=9000,
        record_rollout_episode=0,
    )
    print(
        f"      CEM eval in {time.perf_counter()-t0:.1f}s | Reach: Rand={rand_ctrl['reach_success_rate']*100:.1f}%, "
        f"V-JEPA 2-AC={v2_ctrl['reach_success_rate']*100:.1f}%, V-JEPA 2.1-AC={v21_ctrl['reach_success_rate']*100:.1f}%",
        flush=True,
    )
    print(
        f"      Pick-and-Place: Rand={rand_ctrl['pnp_success_rate']*100:.1f}%, "
        f"V-JEPA 2-AC={v2_ctrl['pnp_success_rate']*100:.1f}%, V-JEPA 2.1-AC={v21_ctrl['pnp_success_rate']*100:.1f}% | "
        f"Obj-Goal Dist: Rand={rand_ctrl['pnp_mean_final_obj_dist']:.3f}, V2={v2_ctrl['pnp_mean_final_obj_dist']:.3f}, V2.1={v21_ctrl['pnp_mean_final_obj_dist']:.3f}",
        flush=True,
    )

    sample_idx = 0
    for idx_cand in range(min(40, test_clips["patch_masks"].shape[0])):
        pm = test_clips["patch_masks"][idx_cand].numpy()
        if (pm == 2).sum() >= 3 and (pm == 1).sum() >= 5 and (pm == 3).sum() >= 4:
            sample_idx = idx_cand
            break

    plot_dense_features_comparison(
        out_path=results_dir / "dense_features_comparison.png",
        sample_rgb=test_clips["frames_t"][sample_idx].numpy(),
        sample_patch_mask=test_clips["patch_masks"][sample_idx].numpy(),
        v2_tokens_sample=v2_te_l4[sample_idx].numpy(),
        v21_tokens_sample=v21_te_deep[sample_idx].numpy(),
        v2_pred_mask=v2_pred_masks[sample_idx],
        v21_pred_mask=v21_pred_masks[sample_idx],
        v2_seg=v2_seg_l4,
        v21_seg=v21_seg_deep,
        v2_kp=v2_kp,
        v21_kp=v21_kp_deep,
    )
    plot_robotic_grasping_eval(
        out_path=results_dir / "robotic_grasping_eval.png",
        rand_ctrl=rand_ctrl,
        v2_ctrl=v2_ctrl,
        v21_ctrl=v21_ctrl,
        rollout_frames=rollout_frames,
        goal_frame=rollout_goal,
    )

    elapsed = time.perf_counter() - t_start
    all_metrics = {
        "runtime_seconds": round(elapsed, 2),
        "pretraining": {
            "vjepa2_final_loss": round(hist_v2[-1], 5),
            "vjepa21_final_loss": round(hist_v21[-1], 5),
            "vjepa2_time_s": round(t_v2, 2),
            "vjepa21_time_s": round(t_v21, 2),
        },
        "dense_segmentation": {
            "vjepa2_layer4": {k: round(v, 4) for k, v in v2_seg_l4.items()},
            "vjepa21_layer4": {k: round(v, 4) for k, v in v21_seg_l4.items()},
            "vjepa21_deep_layers_234": {k: round(v, 4) for k, v in v21_seg_deep.items()},
        },
        "keypoint_localization": {
            "vjepa2_layer4": {k: round(v, 4) for k, v in v2_kp.items()},
            "vjepa21_layer4": {k: round(v, 4) for k, v in v21_kp_l4.items()},
            "vjepa21_deep_layers_234": {k: round(v, 4) for k, v in v21_kp_deep.items()},
        },
        "action_conditioned_dynamics": {
            "vjepa2_ac": {k: round(v, 4) for k, v in ac_v2_stats.items()},
            "vjepa21_ac": {k: round(v, 4) for k, v in ac_v21_stats.items()},
        },
        "robotic_control_cem": {
            "random": {k: round(v, 4) for k, v in rand_ctrl.items()},
            "vjepa2_ac": {k: round(v, 4) for k, v in v2_ctrl.items()},
            "vjepa21_ac": {k: round(v, 4) for k, v in v21_ctrl.items()},
        },
    }

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nDone in {elapsed:.1f}s! Metrics saved to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
