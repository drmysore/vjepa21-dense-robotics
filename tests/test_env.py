"""Unit tests for TabletopGraspEnv kinematics, grasping physics, dense masks, and keypoints."""

from __future__ import annotations

import os
import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")

from vjepa21.env import (
    CLASS_BG,
    CLASS_GOAL,
    CLASS_GRIPPER,
    CLASS_OBJECT,
    GRID_SIZE,
    IMG_SIZE,
    NUM_CLASSES,
    TabletopGraspEnv,
)


def test_env_render_and_masks_shapes_and_ranges():
    env = TabletopGraspEnv(seed=42)
    obs = env.reset()
    assert obs.shape == (3, IMG_SIZE, IMG_SIZE)
    assert obs.dtype == np.float32
    assert float(obs.min()) >= 0.0 and float(obs.max()) <= 1.0

    dense_mask = env.get_dense_mask()
    assert dense_mask.shape == (IMG_SIZE, IMG_SIZE)
    assert dense_mask.min() >= 0 and dense_mask.max() < NUM_CLASSES

    patch_mask = env.get_patch_mask()
    assert patch_mask.shape == (GRID_SIZE, GRID_SIZE)
    # All 4 semantic classes should be visible on a fresh tabletop scene
    present = set(np.unique(patch_mask).tolist())
    assert {CLASS_BG, CLASS_GRIPPER, CLASS_OBJECT, CLASS_GOAL}.issubset(present)


def test_articulated_arm_ik_and_keypoints():
    env = TabletopGraspEnv(seed=7)
    env.reset()
    ex, ey = env.compute_elbow(env.state.gripper_x, env.state.gripper_y)
    # Link 1 length should match distance from base to elbow
    d1 = np.hypot(ex - env.base_x, ey - env.base_y)
    d2 = np.hypot(env.state.gripper_x - ex, env.state.gripper_y - ey)
    assert np.isclose(d1, env.link1, atol=1e-2)
    assert np.isclose(d2, env.link2, atol=1e-2)

    kps = env.get_keypoints()
    assert kps["vector"].shape == (8,)
    assert np.all(kps["vector"] >= 0.0) and np.all(kps["vector"] <= 1.0)
    # Object top edge should lie above (smaller y than) object center
    assert kps["object_edge"][1] < kps["object"][1]


def test_gripper_grasp_carry_and_release_mechanics():
    env = TabletopGraspEnv(seed=101)
    env.reset()
    assert not env.state.holding

    # Move gripper directly onto object with open jaws -> should NOT grasp
    dx = env.state.obj_x - env.state.gripper_x
    dy = env.state.obj_y - env.state.gripper_y
    for _ in range(10):
        step_dx = np.clip(env.state.obj_x - env.state.gripper_x, -env.max_step, env.max_step)
        step_dy = np.clip(env.state.obj_y - env.state.gripper_y, -env.max_step, env.max_step)
        env.step(np.array([step_dx, step_dy, -1.0], dtype=np.float32))
    assert env.gripper_to_object_distance() < 1e-3
    assert not env.state.holding

    # Close gripper -> should grasp object
    _, _, _, info = env.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert env.state.holding
    assert info["holding"] == 1.0

    # Carry object toward goal zone -> object must move with gripper
    prev_obj = (env.state.obj_x, env.state.obj_y)
    for _ in range(10):
        act = env.expert_action(noise_std=0.0)
        _, _, _, info = env.step(act)
    assert np.hypot(env.state.obj_x - prev_obj[0], env.state.obj_y - prev_obj[1]) > 0.1
    assert info["placed"] == 1.0

    # Open gripper -> should release object at current spot
    env.step(np.array([0.05, 0.0, -1.0], dtype=np.float32))
    assert not env.state.holding
    # Moving further after release leaves object stationary
    released_pos = (env.state.obj_x, env.state.obj_y)
    env.step(np.array([0.10, -0.10, -1.0], dtype=np.float32))
    assert np.isclose(env.state.obj_x, released_pos[0])
    assert np.isclose(env.state.obj_y, released_pos[1])


def test_goal_image_rendering_and_invalid_action():
    env = TabletopGraspEnv(seed=3)
    env.reset()
    reach_goal = env.render_goal_image(task="reach")
    pnp_goal = env.render_goal_image(task="pick_and_place")
    assert reach_goal.shape == (3, IMG_SIZE, IMG_SIZE)
    assert pnp_goal.shape == (3, IMG_SIZE, IMG_SIZE)
    assert not np.allclose(reach_goal, pnp_goal)

    with pytest.raises(ValueError):
        env.step(np.array([0.1, 0.2], dtype=np.float32))
    with pytest.raises(ValueError):
        env.render_goal_image(task="invalid_task")
