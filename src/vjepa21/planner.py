"""Stage-2 Action-Conditioned Predictor training & Zero-Shot Visual-Goal CEM Planner."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from vjepa21.env import TabletopGraspEnv
from vjepa21.model import (
    ActionConditionedPredictor,
    VJEPA21WorldModel,
    multiscale_patch_l1_cost,
)


def train_action_conditioned_predictor(
    world_model: VJEPA21WorldModel,
    trajectories: Dict[str, torch.Tensor],
    layers: Iterable[int] = (4,),
    fuse: str = "mean",
    epochs: int = 18,
    batch_size: int = 48,
    lr: float = 4.5e-3,
    rollout_steps: int = 2,
    seed: int = 7,
) -> Tuple[ActionConditionedPredictor, Dict[str, float]]:
    """Freeze pretrained encoder and train Stage-2 Action-Conditioned Predictor.

    Uses scale-normalized Multi-Scale Pyramid L1 + motion-weighted 1-step & multi-step
    autoregressive rollout loss in frozen dense patch-token space.
    """
    torch.manual_seed(seed)
    world_model.eval()
    for p in world_model.parameters():
        p.requires_grad = False

    frames = trajectories["frames"]  # (N, T+1, 3, 32, 32)
    states = trajectories["states"]  # (N, T+1, 3)
    actions = trajectories["actions"]  # (N, T, 3)
    n_ep, t_plus_1, c, h, w = frames.shape
    t_steps = t_plus_1 - 1

    with torch.no_grad():
        flat_frames = frames.reshape(-1, c, h, w)
        chunks = []
        for i in range(0, flat_frames.shape[0], 256):
            chunks.append(
                world_model.encode_dense(flat_frames[i : i + 256], layers=layers, fuse=fuse)
            )
        all_tokens = torch.cat(chunks, dim=0)
    dim = all_tokens.shape[-1]
    z_seq = all_tokens.reshape(n_ep, t_plus_1, 64, dim)

    n_val = max(8, int(round(0.15 * n_ep)))
    n_train = n_ep - n_val
    z_tr, s_tr, a_tr = z_seq[:n_train], states[:n_train], actions[:n_train]
    z_va, s_va, a_va = z_seq[n_train:], states[n_train:], actions[n_train:]

    def _build_windows(
        z: torch.Tensor, s: torch.Tensor, a: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z0_l, s0_l, a_l, zt_l = [], [], [], []
        for t in range(t_steps - rollout_steps + 1):
            z0_l.append(z[:, t])
            s0_l.append(s[:, t])
            a_l.append(a[:, t : t + rollout_steps])
            zt_l.append(z[:, t + 1 : t + 1 + rollout_steps])
        return (
            torch.cat(z0_l, dim=0),
            torch.cat(s0_l, dim=0),
            torch.cat(a_l, dim=0),
            torch.cat(zt_l, dim=0),
        )

    tr_z0, tr_s0, tr_a, tr_zt = _build_windows(z_tr, s_tr, a_tr)
    va_z0, va_s0, va_a, va_zt = _build_windows(z_va, s_va, a_va)

    # Normalize gradient scale across encoders with different spatial locality sparsity
    delta_scale = float((tr_zt[:, 0] - tr_z0).abs().mean().item()) + 1e-4

    predictor = ActionConditionedPredictor(embed_dim=dim, hidden_dim=max(40, dim))
    opt = torch.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_win = tr_z0.shape[0]
    gen = torch.Generator().manual_seed(seed)
    final_train_loss = 0.0

    for _ep in range(epochs):
        predictor.train()
        perm = torch.randperm(n_win, generator=gen)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, n_win, batch_size):
            idx = perm[i : i + batch_size]
            zb, sb, ab, ztb = tr_z0[idx], tr_s0[idx], tr_a[idx], tr_zt[idx]

            opt.zero_grad()
            preds = predictor.rollout(zb, sb, ab)  # (B, H, 64, D)
            l1 = multiscale_patch_l1_cost(preds[:, 0], ztb[:, 0]).mean() / delta_scale
            l_multi = sum(
                multiscale_patch_l1_cost(preds[:, k], ztb[:, k]).mean() / delta_scale
                for k in range(1, rollout_steps)
            )
            td1 = (ztb[:, 0] - zb).abs().mean(dim=-1, keepdim=True)
            w = 1.0 + 4.0 * (td1 > delta_scale).float()
            l_delta = ((preds[:, 0] - ztb[:, 0]).abs() * w).mean() / delta_scale

            loss = l1 + 0.6 * l_multi + l_delta
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        final_train_loss = ep_loss / max(n_batches, 1)

    predictor.eval()
    with torch.no_grad():
        va_preds = predictor.rollout(va_z0, va_s0, va_a)
        val_l1_1step = float(F.l1_loss(va_preds[:, 0], va_zt[:, 0]).item())
        val_rel_err_1step = val_l1_1step / delta_scale
        val_cos_1step = float(
            F.cosine_similarity(va_preds[:, 0], va_zt[:, 0], dim=-1).mean().item()
        )

    return predictor, {
        "train_loss": final_train_loss,
        "val_l1_1step": val_l1_1step,
        "val_rel_err_1step": val_rel_err_1step,
        "val_cos_1step": val_cos_1step,
    }


class VisualGoalCEMPlanner:
    """Zero-shot visual-goal MPC planner via Cross-Entropy Method (CEM) in dense patch space.

    Plans continuous ``(dx, dy, grip)`` trajectories by minimizing Multi-Scale Pyramid L1
    distance between predicted patch tokens and an encoded visual goal image.
    """

    def __init__(
        self,
        world_model: VJEPA21WorldModel,
        ac_predictor: ActionConditionedPredictor,
        layers: Iterable[int] = (4,),
        fuse: str = "mean",
        max_step: float = 0.16,
        horizon: int = 3,
        num_samples: int = 32,
        num_elites: int = 6,
        num_iters: int = 2,
        seed: int = 0,
    ) -> None:
        self.world_model = world_model
        self.ac_predictor = ac_predictor
        self.layers = tuple(layers)
        self.fuse = fuse
        self.max_step = float(max_step)
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = int(num_elites)
        self.num_iters = int(num_iters)
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def plan_action(
        self,
        obs_rgb: np.ndarray,
        state_vec: np.ndarray,
        goal_rgb: np.ndarray,
        z_goal: Optional[torch.Tensor] = None,
        close_grip: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """Plan the next continuous action ``(dx, dy, grip)`` via CEM."""
        self.world_model.eval()
        self.ac_predictor.eval()

        obs_t = torch.from_numpy(obs_rgb).unsqueeze(0)
        z_cur = self.world_model.encode_dense(obs_t, layers=self.layers, fuse=self.fuse)
        if z_goal is None:
            goal_t = torch.from_numpy(goal_rgb).unsqueeze(0)
            z_goal = self.world_model.encode_dense(goal_t, layers=self.layers, fuse=self.fuse)

        state_t = torch.as_tensor(state_vec, dtype=torch.float32).reshape(1, 3)
        k, h = self.num_samples, self.horizon
        z_init_b = z_cur.expand(k, -1, -1)
        s_init_b = state_t.expand(k, -1)
        z_goal_b = z_goal.expand(k, -1, -1)

        # Temporally smooth initial population (colored-noise iCEM prior)
        base_xy = self.rng.uniform(-self.max_step, self.max_step, size=(k, 1, 2)).astype(np.float32)
        s_xy = np.clip(
            base_xy + self.rng.normal(0.0, 0.03, size=(k, h, 2)).astype(np.float32),
            -self.max_step,
            self.max_step,
        )
        if close_grip:
            s_g = np.ones((k, h, 1), dtype=np.float32)
        else:
            base_g = self.rng.choice([-0.8, 0.8], size=(k, 1, 1)).astype(np.float32)
            s_g = np.clip(base_g + self.rng.normal(0.0, 0.2, size=(k, h, 1)).astype(np.float32), -1.0, 1.0)
        actions_np = np.concatenate([s_xy, s_g], axis=-1)

        best_action = actions_np[0, 0].copy()
        best_cost = float("inf")

        for it in range(self.num_iters):
            preds = self.ac_predictor.rollout(z_init_b, s_init_b, torch.from_numpy(actions_np))
            costs = multiscale_patch_l1_cost(preds[:, -1], z_goal_b).numpy()

            elite_idx = np.argsort(costs)[: self.num_elites]
            if float(costs[elite_idx[0]]) < best_cost:
                best_cost = float(costs[elite_idx[0]])
                best_action = actions_np[elite_idx[0], 0].copy()

            if it < self.num_iters - 1:
                elites = actions_np[elite_idx]
                mean = elites.mean(axis=0)
                std = elites.std(axis=0) + np.array([0.02, 0.02, 0.15], dtype=np.float32)
                samples = self.rng.normal(mean, std, size=(k, h, 3)).astype(np.float32)
                samples[:4] = elites[:4]
                samples[:, :, :2] = np.clip(samples[:, :, :2], -self.max_step, self.max_step)
                samples[:, :, 2] = 1.0 if close_grip else np.clip(samples[:, :, 2], -1.0, 1.0)
                actions_np = samples

        return best_action, best_cost


def evaluate_robotic_control(
    world_model: Optional[VJEPA21WorldModel],
    ac_predictor: Optional[ActionConditionedPredictor],
    layers: Iterable[int] = (4,),
    fuse: str = "mean",
    num_episodes: int = 24,
    max_steps_reach: int = 8,
    max_steps_pnp: int = 13,
    grasp_radius: float = 0.10,
    goal_radius: float = 0.11,
    eval_seed_offset: int = 9000,
    record_rollout_episode: int = 0,
) -> Tuple[Dict[str, float], List[np.ndarray], np.ndarray]:
    """Evaluate zero-shot visual-goal robotic reaching & pick-and-place on unseen scenes.

    For pick-and-place, follows V-JEPA 2.1-AC visual subgoal planning: first planning toward
    the reach-grasp visual subgoal, then transitioning to the placement visual goal once the
    robot's gripper contact sensor registers object grasp.
    """
    reach_successes = 0
    reach_final_dists = []

    pnp_reach_successes = 0
    pnp_grasp_successes = 0
    pnp_place_successes = 0
    pnp_final_obj_dists = []

    recorded_frames: List[np.ndarray] = []
    recorded_goal: np.ndarray = np.zeros((3, 32, 32), dtype=np.float32)
    best_success_frames: List[np.ndarray] = []
    best_success_goal: np.ndarray = recorded_goal

    rng = np.random.default_rng(eval_seed_offset + 77)

    # 1. Zero-Shot Visual Reaching
    for ep in range(num_episodes):
        env = TabletopGraspEnv(
            seed=eval_seed_offset + ep, grasp_radius=grasp_radius, goal_radius=goal_radius
        )
        obs = env.reset()
        goal_img = env.render_goal_image(task="reach")

        planner = (
            VisualGoalCEMPlanner(
                world_model=world_model,
                ac_predictor=ac_predictor,
                layers=layers,
                fuse=fuse,
                max_step=env.max_step,
                horizon=3,
                num_samples=32,
                num_elites=6,
                num_iters=2,
                seed=eval_seed_offset + ep,
            )
            if (world_model is not None and ac_predictor is not None)
            else None
        )
        z_goal = None
        if planner is not None:
            with torch.no_grad():
                z_goal = world_model.encode_dense(
                    torch.from_numpy(goal_img).unsqueeze(0), layers=layers, fuse=fuse
                )

        reached_any = False
        for _t in range(max_steps_reach):
            if planner is None:
                act = np.array(
                    [
                        rng.uniform(-env.max_step, env.max_step),
                        rng.uniform(-env.max_step, env.max_step),
                        rng.uniform(-1.0, 1.0),
                    ],
                    dtype=np.float32,
                )
            else:
                st = np.array(
                    [env.state.gripper_x, env.state.gripper_y, 1.0 if env.state.grip_closed else -1.0],
                    dtype=np.float32,
                )
                act, _ = planner.plan_action(obs, st, goal_img, z_goal=z_goal, close_grip=True)
            obs, _, _, info = env.step(act)
            if info["reached"] > 0.5:
                reached_any = True
                break

        reach_successes += int(reached_any)
        reach_final_dists.append(env.gripper_to_object_distance())

    # 2. Zero-Shot Visual Pick-and-Place
    for ep in range(num_episodes):
        env = TabletopGraspEnv(
            seed=eval_seed_offset + 500 + ep, grasp_radius=grasp_radius, goal_radius=goal_radius
        )
        obs = env.reset()
        goal_reach_img = env.render_goal_image(task="reach")
        goal_place_img = env.render_goal_image(task="pick_and_place")

        planner = (
            VisualGoalCEMPlanner(
                world_model=world_model,
                ac_predictor=ac_predictor,
                layers=layers,
                fuse=fuse,
                max_step=env.max_step,
                horizon=3,
                num_samples=32,
                num_elites=6,
                num_iters=2,
                seed=eval_seed_offset + 500 + ep,
            )
            if (world_model is not None and ac_predictor is not None)
            else None
        )

        z_reach, z_place = None, None
        if planner is not None:
            with torch.no_grad():
                z_reach = world_model.encode_dense(
                    torch.from_numpy(goal_reach_img).unsqueeze(0), layers=layers, fuse=fuse
                )
                z_place = world_model.encode_dense(
                    torch.from_numpy(goal_place_img).unsqueeze(0), layers=layers, fuse=fuse
                )

        ep_frames = [obs.copy()]
        if ep == record_rollout_episode:
            recorded_goal = goal_place_img.copy()

        phase = 0
        ever_reached = False
        ever_grasped = False
        placed = False

        for _t in range(max_steps_pnp):
            if planner is None:
                act = np.array(
                    [
                        rng.uniform(-env.max_step, env.max_step),
                        rng.uniform(-env.max_step, env.max_step),
                        rng.uniform(-1.0, 1.0),
                    ],
                    dtype=np.float32,
                )
            else:
                st = np.array(
                    [env.state.gripper_x, env.state.gripper_y, 1.0 if env.state.grip_closed else -1.0],
                    dtype=np.float32,
                )
                g_img = goal_reach_img if phase == 0 else goal_place_img
                zg = z_reach if phase == 0 else z_place
                act, _ = planner.plan_action(obs, st, g_img, z_goal=zg, close_grip=True)

            obs, _, _, info = env.step(act)
            ep_frames.append(obs.copy())

            if info["reached"] > 0.5:
                ever_reached = True
            if info["holding"] > 0.5:
                ever_grasped = True
                phase = 1
            if info["placed"] > 0.5:
                placed = True
                break

        if ep == record_rollout_episode:
            recorded_frames = ep_frames
        if placed and len(ep_frames) >= 5 and len(best_success_frames) == 0:
            best_success_frames = ep_frames
            best_success_goal = goal_place_img.copy()

        pnp_reach_successes += int(ever_reached)
        pnp_grasp_successes += int(ever_grasped)
        pnp_place_successes += int(placed)
        pnp_final_obj_dists.append(env.object_to_goal_distance())

    if len(best_success_frames) > 0:
        recorded_frames = best_success_frames
        recorded_goal = best_success_goal

    metrics = {
        "reach_success_rate": float(reach_successes / num_episodes),
        "reach_mean_final_dist": float(np.mean(reach_final_dists)),
        "pnp_reach_rate": float(pnp_reach_successes / num_episodes),
        "pnp_grasp_rate": float(pnp_grasp_successes / num_episodes),
        "pnp_success_rate": float(pnp_place_successes / num_episodes),
        "pnp_mean_final_obj_dist": float(np.mean(pnp_final_obj_dists)),
    }
    return metrics, recorded_frames, recorded_goal
