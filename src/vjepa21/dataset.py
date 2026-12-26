"""Unlabeled video clip and robot trajectory dataset generators for TabletopGraspEnv."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from vjepa21.env import GRID_SIZE, IMG_SIZE, TabletopGraspEnv


def generate_unlabeled_clips(
    num_episodes: int = 120,
    steps_per_episode: int = 12,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Generate unlabeled video transition pairs ``(frame_t, frame_t1)`` and metadata.

    Mixes exploratory random-walk motions, reaching motions, and noisy grasping/carrying
    motions so pretraining sees rich visual dynamics (arm articulation, grasping,
    object motion, occlusions, and diverse layouts) without using any semantic labels
    during Stage-1 pretraining.

    Also stores ground-truth dense masks and keypoints strictly for downstream
    frozen-encoder evaluation probes (never used during Stage-1 pretraining).
    """
    env = TabletopGraspEnv(seed=seed)
    rng = np.random.default_rng(seed + 1000)

    n_pairs = num_episodes * steps_per_episode
    frames_t = np.zeros((n_pairs, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    frames_t1 = np.zeros((n_pairs, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    actions = np.zeros((n_pairs, 3), dtype=np.float32)
    patch_masks = np.zeros((n_pairs, GRID_SIZE, GRID_SIZE), dtype=np.int64)
    pixel_masks = np.zeros((n_pairs, IMG_SIZE, IMG_SIZE), dtype=np.int64)
    keypoints = np.zeros((n_pairs, 8), dtype=np.float32)

    idx = 0
    for ep in range(num_episodes):
        obs = env.reset()
        # Mix policy regimes: 50% noisy pick-and-place, 25% smooth random exploration, 25% random walk
        regime = ep % 4
        drift = rng.uniform(-env.max_step, env.max_step, size=2).astype(np.float32)

        for t in range(steps_per_episode):
            pmask = env.get_patch_mask()
            full_mask = env.get_dense_mask()
            kp = env.get_keypoints()["vector"]

            if regime in (0, 1):
                act = env.expert_action(noise_std=0.045)
                if rng.random() < 0.15:
                    act[2] = -act[2]
            elif regime == 2:
                if t % 3 == 0:
                    drift = rng.uniform(-env.max_step, env.max_step, size=2).astype(np.float32)
                grip = 1.0 if rng.random() < 0.45 else -1.0
                act = np.array([drift[0], drift[1], grip], dtype=np.float32)
            else:
                dx, dy = rng.uniform(-env.max_step, env.max_step, size=2)
                grip = 1.0 if rng.random() < 0.5 else -1.0
                act = np.array([dx, dy, grip], dtype=np.float32)

            next_obs, _, _, _ = env.step(act)

            frames_t[idx] = obs
            frames_t1[idx] = next_obs
            actions[idx] = act
            patch_masks[idx] = pmask
            pixel_masks[idx] = full_mask
            keypoints[idx] = kp
            idx += 1
            obs = next_obs

    return {
        "frames_t": torch.from_numpy(frames_t),
        "frames_t1": torch.from_numpy(frames_t1),
        "actions": torch.from_numpy(actions),
        "patch_masks": torch.from_numpy(patch_masks),
        "pixel_masks": torch.from_numpy(pixel_masks),
        "keypoints": torch.from_numpy(keypoints),
    }


def generate_robot_trajectories(
    num_episodes: int = 100,
    episode_length: int = 8,
    seed: int = 123,
    grasp_radius: float = 0.10,
    goal_radius: float = 0.11,
) -> Dict[str, torch.Tensor]:
    """Generate short robot trajectories for Stage-2 Action-Conditioned Predictor training.

    Returns:
        Dict with:
          - ``frames``: ``(N, T+1, 3, 32, 32)`` RGB observations
          - ``states``: ``(N, T+1, 3)`` robot end-effector proprioception ``(gx, gy, grip)``
          - ``actions``: ``(N, T, 3)`` continuous ``(dx, dy, grip)`` actions
    """
    env = TabletopGraspEnv(seed=seed, grasp_radius=grasp_radius, goal_radius=goal_radius)
    rng = np.random.default_rng(seed + 2000)

    frames = np.zeros((num_episodes, episode_length + 1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    states = np.zeros((num_episodes, episode_length + 1, 3), dtype=np.float32)
    actions = np.zeros((num_episodes, episode_length, 3), dtype=np.float32)

    for ep in range(num_episodes):
        obs = env.reset()
        frames[ep, 0] = obs
        states[ep, 0] = [
            env.state.gripper_x,
            env.state.gripper_y,
            1.0 if env.state.grip_closed else -1.0,
        ]
        regime = ep % 4

        for t in range(episode_length):
            if regime in (0, 1):
                act = env.expert_action(noise_std=0.05)
            elif regime == 2:
                act = env.expert_action(noise_std=0.10)
                if rng.random() < 0.25:
                    act[2] = -act[2]
            else:
                dx, dy = rng.uniform(-env.max_step, env.max_step, size=2)
                grip = 1.0 if rng.random() < 0.5 else -1.0
                act = np.array([dx, dy, grip], dtype=np.float32)

            obs, _, _, _ = env.step(act)
            actions[ep, t] = act
            frames[ep, t + 1] = obs
            states[ep, t + 1] = [
                env.state.gripper_x,
                env.state.gripper_y,
                1.0 if env.state.grip_closed else -1.0,
            ]

    return {
        "frames": torch.from_numpy(frames),
        "states": torch.from_numpy(states),
        "actions": torch.from_numpy(actions),
    }


def sample_block_masks(
    batch_size: int,
    grid_size: int = GRID_SIZE,
    mask_ratio: float = 0.625,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample contiguous spatial block masks with fixed visible/masked counts per item.

    Returns:
        - ``vis_idx``: ``(B, N_vis)`` long indices of visible context patches
        - ``mask_idx``: ``(B, N_mask)`` long indices of masked target patches
        - ``mask_bool``: ``(B, N)`` boolean mask where ``True`` indicates masked patch
    """
    num_patches = grid_size * grid_size
    num_mask = int(round(num_patches * mask_ratio))
    num_mask = max(1, min(num_patches - 1, num_mask))
    num_vis = num_patches - num_mask

    vis_list = []
    mask_list = []
    bool_mask = torch.zeros((batch_size, num_patches), dtype=torch.bool)

    for b in range(batch_size):
        grid = torch.zeros((grid_size, grid_size), dtype=torch.bool)
        # Place 2-3 contiguous spatial blocks to mimic V-JEPA multi-block masking
        attempts = 0
        while int(grid.sum().item()) < num_mask and attempts < 20:
            bh = int(torch.randint(2, 5, (1,), generator=generator).item())
            bw = int(torch.randint(2, 5, (1,), generator=generator).item())
            top = int(torch.randint(0, grid_size - bh + 1, (1,), generator=generator).item())
            left = int(torch.randint(0, grid_size - bw + 1, (1,), generator=generator).item())
            grid[top : top + bh, left : left + bw] = True
            attempts += 1

        flat = grid.view(-1)
        cur_masked = torch.nonzero(flat, as_tuple=False).squeeze(-1)
        cur_vis = torch.nonzero(~flat, as_tuple=False).squeeze(-1)

        if cur_masked.numel() > num_mask:
            perm = torch.randperm(cur_masked.numel(), generator=generator)
            drop = cur_masked[perm[num_mask:]]
            flat[drop] = False
        elif cur_masked.numel() < num_mask:
            need = num_mask - cur_masked.numel()
            perm = torch.randperm(cur_vis.numel(), generator=generator)
            add = cur_vis[perm[:need]]
            flat[add] = True

        bool_mask[b] = flat
        vis_list.append(torch.nonzero(~flat, as_tuple=False).squeeze(-1))
        mask_list.append(torch.nonzero(flat, as_tuple=False).squeeze(-1))

    vis_idx = torch.stack(vis_list, dim=0).to(device)
    mask_idx = torch.stack(mask_list, dim=0).to(device)
    return vis_idx, mask_idx, bool_mask.to(device)
