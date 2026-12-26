"""Unit tests for Stage-2 Action-Conditioned Predictor, probes, and Visual-Goal CEM Planner."""

from __future__ import annotations

import os
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

from vjepa21.dataset import generate_robot_trajectories, generate_unlabeled_clips
from vjepa21.env import TabletopGraspEnv
from vjepa21.model import ActionConditionedPredictor, VJEPA21WorldModel, multiscale_patch_l1_cost
from vjepa21.planner import VisualGoalCEMPlanner, train_action_conditioned_predictor
from vjepa21.probes import (
    evaluate_dense_segmentation,
    evaluate_keypoint_localization,
    extract_frozen_tokens,
)


def test_ac_predictor_rollout_shapes_and_training():
    torch.manual_seed(42)
    wm = VJEPA21WorldModel(embed_dim=32, num_layers=4, num_heads=4, pred_layers=1)
    trajs = generate_robot_trajectories(num_episodes=16, episode_length=6, seed=11)
    assert trajs["states"].shape == (16, 7, 3)

    ac, stats = train_action_conditioned_predictor(
        wm, trajs, layers=(2, 3, 4), fuse="mean", epochs=3, batch_size=16, lr=4e-3, rollout_steps=2, seed=3
    )
    assert isinstance(ac, ActionConditionedPredictor)
    assert np.isfinite(stats["val_l1_1step"])
    assert -1.0 <= stats["val_cos_1step"] <= 1.0

    z0 = torch.randn(5, 64, 32)
    s0 = torch.tensor([[0.5, 0.3, -1.0]] * 5, dtype=torch.float32)
    act_seq = torch.randn(5, 4, 3) * 0.1
    out = ac.rollout(z0, s0, act_seq)
    assert out.shape == (5, 4, 64, 32)

    cost = multiscale_patch_l1_cost(out[:, -1], z0)
    assert cost.shape == (5,)
    assert torch.all(cost >= 0.0)


def test_visual_goal_cem_planner_returns_valid_action():
    torch.manual_seed(0)
    wm = VJEPA21WorldModel(embed_dim=32, num_layers=4, num_heads=4, pred_layers=1)
    ac = ActionConditionedPredictor(embed_dim=32, hidden_dim=40)
    env = TabletopGraspEnv(seed=5)
    obs = env.reset()
    goal = env.render_goal_image(task="pick_and_place")
    state = np.array([env.state.gripper_x, env.state.gripper_y, -1.0], dtype=np.float32)

    planner = VisualGoalCEMPlanner(
        wm, ac, layers=(2, 3, 4), fuse="mean", max_step=env.max_step, horizon=3, num_samples=16, num_elites=4, num_iters=2
    )
    act, cost = planner.plan_action(obs, state, goal)
    assert act.shape == (3,)
    assert np.isfinite(cost)
    assert abs(float(act[0])) <= env.max_step + 1e-5
    assert abs(float(act[1])) <= env.max_step + 1e-5
    assert -1.0 - 1e-5 <= float(act[2]) <= 1.0 + 1e-5


def test_frozen_probes_smoke():
    torch.manual_seed(2)
    wm = VJEPA21WorldModel(embed_dim=32, num_layers=4, num_heads=4, pred_layers=1)
    clips = generate_unlabeled_clips(num_episodes=10, steps_per_episode=4, seed=9)
    tokens = extract_frozen_tokens(wm, clips["frames_t"], layers=(2, 3, 4), fuse="mean")
    assert tokens.shape == (40, 64, 32)

    seg_m, pred_masks = evaluate_dense_segmentation(
        tokens[:28],
        clips["patch_masks"][:28],
        tokens[28:],
        clips["patch_masks"][28:],
        test_pixel_masks=clips["pixel_masks"][28:],
        epochs=15,
    )
    assert 0.0 <= seg_m["miou"] <= 1.0
    assert 0.0 <= seg_m["pixel_acc"] <= 1.0
    assert pred_masks.shape == (12, 8, 8)

    kp_m, pred_xy = evaluate_keypoint_localization(
        tokens[:28], clips["keypoints"][:28], tokens[28:], clips["keypoints"][28:], epochs=20
    )
    assert kp_m["mean_kp_error_px"] >= 0.0
    assert pred_xy.shape == (12, 4, 2)
