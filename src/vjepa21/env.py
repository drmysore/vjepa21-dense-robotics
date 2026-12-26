"""Pixel-rendered 32x32 tabletop robotic grasping & pick-and-place arena.

Provides:
- Articulated 2-DOF planar robotic arm with opening/closing pincer gripper
- Continuous actions (dx, dy, grip) with grasping, transport, and release physics
- Diverse target objects (colored cups/cubes), distractor clutter, and goal zone
- Ground-truth dense semantic segmentation masks (32x32 pixel & 8x8 patch grid)
- Fine-grained object/gripper/goal keypoints for evaluating dense visual representations
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

IMG_SIZE = 32
PATCH_SIZE = 4
GRID_SIZE = IMG_SIZE // PATCH_SIZE  # 8x8 = 64 patches

# Semantic segmentation class IDs
CLASS_BG = 0
CLASS_GRIPPER = 1
CLASS_OBJECT = 2
CLASS_GOAL = 3
NUM_CLASSES = 4
CLASS_NAMES = ("background", "gripper", "object", "goal_zone")

# Distinct target object RGB palettes (bright, saturated)
OBJECT_COLORS = np.array(
    [
        [0.92, 0.22, 0.20],  # Crimson red
        [0.95, 0.58, 0.12],  # Amber orange
        [0.94, 0.82, 0.16],  # Golden yellow
        [0.20, 0.50, 0.94],  # Cobalt blue
        [0.86, 0.24, 0.68],  # Magenta cup
    ],
    dtype=np.float32,
)

# Muted distractor clutter colors
DISTRACTOR_COLORS = np.array(
    [
        [0.44, 0.42, 0.48],  # Muted slate
        [0.52, 0.44, 0.38],  # Warm taupe
        [0.38, 0.46, 0.50],  # Dusty steel
        [0.48, 0.40, 0.48],  # Muted plum
    ],
    dtype=np.float32,
)


@dataclass
class SceneState:
    """Complete physical and visual state of the tabletop arena."""

    gripper_x: float
    gripper_y: float
    grip_closed: bool
    holding: bool
    obj_x: float
    obj_y: float
    obj_color: np.ndarray
    obj_shape: str  # "cube" or "cup"
    goal_x: float
    goal_y: float
    distractors: List[Tuple[float, float, np.ndarray, float]]
    table_tint: np.ndarray
    texture_phase: float


class TabletopGraspEnv:
    """32x32 RGB tabletop robotic manipulation environment with dense ground truth.

    Action space: continuous 3D vector ``(dx, dy, grip)``
      - ``dx, dy`` clipped to ``[-max_step, max_step]`` move the gripper end-effector.
      - ``grip > 0`` closes the gripper; if within ``grasp_radius`` of the target
        object, the gripper grasps and carries it until ``grip <= 0``.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        max_step: float = 0.16,
        grasp_radius: float = 0.12,
        goal_radius: float = 0.13,
        num_distractors: int = 2,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.max_step = float(max_step)
        self.grasp_radius = float(grasp_radius)
        self.goal_radius = float(goal_radius)
        self.num_distractors = int(num_distractors)

        # Articulated 2-DOF arm anchor and link lengths
        self.base_x = 0.50
        self.base_y = 0.03
        self.link1 = 0.54
        self.link2 = 0.54
        self.obj_radius = 0.085
        self.goal_half_size = 0.125

        # Precomputed normalized pixel coordinate grids (32x32)
        coords = (np.arange(IMG_SIZE, dtype=np.float32) + 0.5) / IMG_SIZE
        self._grid_x, self._grid_y = np.meshgrid(coords, coords)

        self.state: SceneState = self._sample_initial_state()
        self._steps = 0

    def _sample_initial_state(self) -> SceneState:
        # Sample goal placement zone on one side/quadrant of tabletop
        goal_x = float(self.rng.uniform(0.22, 0.78))
        goal_y = float(self.rng.uniform(0.32, 0.78))

        # Sample target object sufficiently separated from goal zone
        obj_x, obj_y = goal_x, goal_y
        for _ in range(50):
            cand_x = float(self.rng.uniform(0.18, 0.82))
            cand_y = float(self.rng.uniform(0.26, 0.82))
            if np.hypot(cand_x - goal_x, cand_y - goal_y) >= 0.30:
                obj_x, obj_y = cand_x, cand_y
                break

        # Sample initial gripper position separated from object
        gx, gy = 0.50, 0.22
        for _ in range(30):
            cand_x = float(self.rng.uniform(0.20, 0.80))
            cand_y = float(self.rng.uniform(0.18, 0.45))
            if np.hypot(cand_x - obj_x, cand_y - obj_y) >= 0.16:
                gx, gy = cand_x, cand_y
                break

        # Sample distractor clutter away from object and goal zone
        distractors: List[Tuple[float, float, np.ndarray, float]] = []
        for _ in range(self.num_distractors):
            for _attempt in range(40):
                dx = float(self.rng.uniform(0.14, 0.86))
                dy = float(self.rng.uniform(0.24, 0.86))
                clear_obj = np.hypot(dx - obj_x, dy - obj_y) >= 0.22
                clear_goal = np.hypot(dx - goal_x, dy - goal_y) >= 0.24
                clear_other = all(
                    np.hypot(dx - ox, dy - oy) >= 0.20 for ox, oy, _, _ in distractors
                )
                if clear_obj and clear_goal and clear_other:
                    c_idx = int(self.rng.integers(0, len(DISTRACTOR_COLORS)))
                    radius = float(self.rng.uniform(0.055, 0.072))
                    distractors.append((dx, dy, DISTRACTOR_COLORS[c_idx].copy(), radius))
                    break

        obj_color = OBJECT_COLORS[int(self.rng.integers(0, len(OBJECT_COLORS)))].copy()
        obj_shape = "cube" if self.rng.random() < 0.5 else "cup"
        table_tint = np.array(
            [
                self.rng.uniform(0.17, 0.23),
                self.rng.uniform(0.18, 0.24),
                self.rng.uniform(0.21, 0.27),
            ],
            dtype=np.float32,
        )
        texture_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))

        return SceneState(
            gripper_x=gx,
            gripper_y=gy,
            grip_closed=False,
            holding=False,
            obj_x=obj_x,
            obj_y=obj_y,
            obj_color=obj_color,
            obj_shape=obj_shape,
            goal_x=goal_x,
            goal_y=goal_y,
            distractors=distractors,
            table_tint=table_tint,
            texture_phase=texture_phase,
        )

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset arena to a new randomized tabletop layout and return RGB observation."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self._sample_initial_state()
        self._steps = 0
        return self.render()

    def copy_state(self) -> SceneState:
        """Return a deep copy of the current physical scene state."""
        s = self.state
        return SceneState(
            gripper_x=s.gripper_x,
            gripper_y=s.gripper_y,
            grip_closed=s.grip_closed,
            holding=s.holding,
            obj_x=s.obj_x,
            obj_y=s.obj_y,
            obj_color=s.obj_color.copy(),
            obj_shape=s.obj_shape,
            goal_x=s.goal_x,
            goal_y=s.goal_y,
            distractors=[(x, y, c.copy(), r) for x, y, c, r in s.distractors],
            table_tint=s.table_tint.copy(),
            texture_phase=s.texture_phase,
        )

    def set_state(self, state: SceneState) -> None:
        """Restore a previously saved scene state."""
        self.state = state

    def compute_elbow(self, gx: float, gy: float) -> Tuple[float, float]:
        """Analytic 2-DOF inverse kinematics for the articulated elbow joint."""
        dx = gx - self.base_x
        dy = gy - self.base_y
        dist = float(np.hypot(dx, dy))
        max_reach = self.link1 + self.link2 - 1e-4
        dist_clamped = np.clip(dist, 1e-4, max_reach)

        cos_angle = (self.link1**2 + dist_clamped**2 - self.link2**2) / (
            2.0 * self.link1 * dist_clamped
        )
        cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
        base_angle = float(np.arctan2(dy, dx))
        bend_sign = 1.0 if gx >= self.base_x else -1.0
        elbow_angle = base_angle - bend_sign * float(np.arccos(cos_angle))

        ex = self.base_x + self.link1 * float(np.cos(elbow_angle))
        ey = self.base_y + self.link1 * float(np.sin(elbow_angle))
        return ex, ey

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        """Execute one continuous control step ``(dx, dy, grip)``."""
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        if act.shape[0] != 3:
            raise ValueError(f"Expected 3D action (dx, dy, grip), got shape {act.shape}")

        dx = float(np.clip(act[0], -self.max_step, self.max_step))
        dy = float(np.clip(act[1], -self.max_step, self.max_step))
        grip_closed = bool(act[2] > 0.0)

        s = self.state
        s.gripper_x = float(np.clip(s.gripper_x + dx, 0.10, 0.90))
        s.gripper_y = float(np.clip(s.gripper_y + dy, 0.14, 0.90))
        s.grip_closed = grip_closed

        if grip_closed:
            if not s.holding:
                dist_to_obj = float(np.hypot(s.gripper_x - s.obj_x, s.gripper_y - s.obj_y))
                if dist_to_obj <= self.grasp_radius:
                    s.holding = True
            if s.holding:
                s.obj_x = s.gripper_x
                s.obj_y = s.gripper_y
        else:
            s.holding = False

        self._steps += 1
        dist_obj_goal = self.object_to_goal_distance()
        dist_grip_obj = self.gripper_to_object_distance()
        reached = dist_grip_obj <= self.grasp_radius
        placed = dist_obj_goal <= self.goal_radius

        reward = -dist_obj_goal + (0.25 if s.holding else 0.0) + (1.0 if placed else 0.0)
        info = {
            "dist_grip_obj": dist_grip_obj,
            "dist_obj_goal": dist_obj_goal,
            "holding": float(s.holding),
            "reached": float(reached),
            "placed": float(placed),
        }
        return self.render(), float(reward), False, info

    def gripper_to_object_distance(self) -> float:
        s = self.state
        return float(np.hypot(s.gripper_x - s.obj_x, s.gripper_y - s.obj_y))

    def object_to_goal_distance(self) -> float:
        s = self.state
        return float(np.hypot(s.obj_x - s.goal_x, s.obj_y - s.goal_y))

    @staticmethod
    def _point_to_segment_dist(
        px: np.ndarray,
        py: np.ndarray,
        ax: float,
        ay: float,
        bx: float,
        by: float,
    ) -> np.ndarray:
        abx = bx - ax
        aby = by - ay
        ab_len2 = abx * abx + aby * aby + 1e-8
        t = np.clip(((px - ax) * abx + (py - ay) * aby) / ab_len2, 0.0, 1.0)
        cx = ax + t * abx
        cy = ay + t * aby
        return np.hypot(px - cx, py - cy)

    def _render_state(self, s: SceneState) -> Tuple[np.ndarray, np.ndarray]:
        """Render RGB image ``(3, 32, 32)`` and dense segmentation mask ``(32, 32)``."""
        gx_grid = self._grid_x
        gy_grid = self._grid_y

        # 1. Subtle textured tabletop background
        wave = 0.025 * np.sin(10.0 * gx_grid + s.texture_phase) * np.cos(8.0 * gy_grid)
        grad = 0.04 * (gy_grid - 0.5)
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        for c in range(3):
            img[:, :, c] = np.clip(s.table_tint[c] + wave + grad, 0.05, 0.95)
        mask = np.full((IMG_SIZE, IMG_SIZE), CLASS_BG, dtype=np.int64)

        # Subtle tabletop grid lines
        grid_lines = (
            (np.abs((gx_grid * 4.0) - np.round(gx_grid * 4.0)) < 0.04)
            | (np.abs((gy_grid * 4.0) - np.round(gy_grid * 4.0)) < 0.04)
        )
        img[grid_lines] = np.clip(img[grid_lines] + 0.03, 0.0, 1.0)

        # 2. Target placement zone (emerald/teal bordered mat)
        zx, zy = s.goal_x, s.goal_y
        hs = self.goal_half_size
        in_goal = (np.abs(gx_grid - zx) <= hs) & (np.abs(gy_grid - zy) <= hs)
        goal_border = in_goal & (
            (np.abs(gx_grid - zx) >= hs - 0.032) | (np.abs(gy_grid - zy) >= hs - 0.032)
        )
        img[in_goal] = np.array([0.14, 0.48, 0.42], dtype=np.float32)
        img[goal_border] = np.array([0.24, 0.84, 0.66], dtype=np.float32)
        mask[in_goal] = CLASS_GOAL

        # 3. Distractor clutter (considered part of background class)
        for dx, dy, dcol, drad in s.distractors:
            d_mask = (np.abs(gx_grid - dx) <= drad) & (np.abs(gy_grid - dy) <= drad)
            img[d_mask] = dcol
            inner = (np.abs(gx_grid - dx) <= drad * 0.55) & (
                np.abs(gy_grid - dy) <= drad * 0.55
            )
            img[inner] = np.clip(dcol * 0.82, 0.0, 1.0)

        # 4. Articulated 2-DOF robot arm (rendered before object/jaws so held object stays crisp)
        ex, ey = self.compute_elbow(s.gripper_x, s.gripper_y)
        d_upper = self._point_to_segment_dist(gx_grid, gy_grid, self.base_x, self.base_y, ex, ey)
        d_lower = self._point_to_segment_dist(
            gx_grid, gy_grid, ex, ey, s.gripper_x, s.gripper_y
        )
        arm_mask = (d_upper <= 0.034) | (d_lower <= 0.030)
        img[arm_mask] = np.array([0.74, 0.77, 0.82], dtype=np.float32)
        # Metallic highlight along arm centerline
        arm_core = (d_upper <= 0.015) | (d_lower <= 0.014)
        img[arm_core] = np.array([0.88, 0.90, 0.94], dtype=np.float32)
        # Elbow & base joint pins
        elbow_mask = np.hypot(gx_grid - ex, gy_grid - ey) <= 0.042
        base_mask = np.hypot(gx_grid - self.base_x, gy_grid - self.base_y) <= 0.048
        img[elbow_mask | base_mask] = np.array([0.36, 0.40, 0.48], dtype=np.float32)
        mask[arm_mask | elbow_mask | base_mask] = CLASS_GRIPPER

        # 5. Gripper pincer jaws + wrist hub
        jaw_offset = 0.038 if s.grip_closed else 0.072
        jaw_left = (
            (np.abs(gx_grid - (s.gripper_x - jaw_offset)) <= 0.022)
            & (gy_grid >= s.gripper_y - 0.035)
            & (gy_grid <= s.gripper_y + 0.060)
        )
        jaw_right = (
            (np.abs(gx_grid - (s.gripper_x + jaw_offset)) <= 0.022)
            & (gy_grid >= s.gripper_y - 0.035)
            & (gy_grid <= s.gripper_y + 0.060)
        )
        wrist_bar = (
            (np.abs(gx_grid - s.gripper_x) <= jaw_offset + 0.020)
            & (np.abs(gy_grid - (s.gripper_y - 0.032)) <= 0.022)
        )
        jaw_mask = jaw_left | jaw_right | wrist_bar
        jaw_col = (
            np.array([0.96, 0.94, 0.88], dtype=np.float32)
            if s.grip_closed
            else np.array([0.55, 0.76, 0.92], dtype=np.float32)
        )
        img[jaw_mask] = jaw_col
        mask[jaw_mask] = CLASS_GRIPPER

        # Wrist grip indicator LED
        led_mask = np.hypot(gx_grid - s.gripper_x, gy_grid - (s.gripper_y - 0.032)) <= 0.022
        img[led_mask] = (
            np.array([0.20, 0.98, 0.40], dtype=np.float32)
            if s.holding
            else (
                np.array([0.98, 0.35, 0.25], dtype=np.float32)
                if s.grip_closed
                else np.array([0.30, 0.65, 0.98], dtype=np.float32)
            )
        )
        mask[led_mask] = CLASS_GRIPPER

        # 6. Target graspable object (cube or cup)
        ox, oy = s.obj_x, s.obj_y
        rad = self.obj_radius
        if s.obj_shape == "cube":
            obj_mask = (np.abs(gx_grid - ox) <= rad) & (np.abs(gy_grid - oy) <= rad)
            highlight = (
                obj_mask & (gx_grid <= ox - rad * 0.15) & (gy_grid <= oy - rad * 0.15)
            )
        else:  # cup: circular body with bright rim highlight
            dist_obj = np.hypot(gx_grid - ox, gy_grid - oy)
            obj_mask = dist_obj <= rad * 1.05
            highlight = (dist_obj >= rad * 0.55) & obj_mask & (gy_grid <= oy)

        img[obj_mask] = s.obj_color
        img[highlight] = np.clip(s.obj_color * 1.25 + 0.12, 0.0, 1.0)
        mask[obj_mask] = CLASS_OBJECT

        rgb = np.transpose(img, (2, 0, 1)).copy()  # (3, 32, 32)
        return rgb, mask

    def render(self) -> np.ndarray:
        """Render current scene to float32 RGB image of shape ``(3, 32, 32)``."""
        rgb, _ = self._render_state(self.state)
        return rgb

    def get_dense_mask(self) -> np.ndarray:
        """Return 32x32 pixel-level dense semantic segmentation mask."""
        _, mask = self._render_state(self.state)
        return mask

    def get_patch_mask(self) -> np.ndarray:
        """Return 8x8 patch-level dense segmentation mask aligned to 4x4 ViT patches.

        Uses foreground-aware pooling so compact objects (object, goal, gripper)
        are faithfully represented at patch resolution.
        """
        mask_32 = self.get_dense_mask()
        patch_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int64)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                patch = mask_32[
                    r * PATCH_SIZE : (r + 1) * PATCH_SIZE,
                    c * PATCH_SIZE : (c + 1) * PATCH_SIZE,
                ]
                counts = np.bincount(patch.ravel(), minlength=NUM_CLASSES)
                # Preserve fine-grained foreground classes if at least 3 of 16 pixels belong to them
                if counts[CLASS_OBJECT] >= 3:
                    patch_mask[r, c] = CLASS_OBJECT
                elif counts[CLASS_GRIPPER] >= 3:
                    patch_mask[r, c] = CLASS_GRIPPER
                elif counts[CLASS_GOAL] >= 4:
                    patch_mask[r, c] = CLASS_GOAL
                else:
                    patch_mask[r, c] = CLASS_BG
        return patch_mask

    def get_keypoints(self) -> Dict[str, np.ndarray]:
        """Return normalized fine-grained spatial keypoints in ``[0, 1]``."""
        s = self.state
        ex, ey = self.compute_elbow(s.gripper_x, s.gripper_y)
        edge_y = float(np.clip(s.obj_y - self.obj_radius, 0.0, 1.0))
        gripper = np.array([s.gripper_x, s.gripper_y], dtype=np.float32)
        obj_center = np.array([s.obj_x, s.obj_y], dtype=np.float32)
        obj_edge = np.array([s.obj_x, edge_y], dtype=np.float32)
        goal = np.array([s.goal_x, s.goal_y], dtype=np.float32)
        elbow = np.array([ex, ey], dtype=np.float32)
        vector = np.concatenate([gripper, obj_center, obj_edge, goal], axis=0)
        return {
            "gripper": gripper,
            "object": obj_center,
            "object_edge": obj_edge,
            "goal": goal,
            "elbow": elbow,
            "vector": vector,  # 8D: (gx, gy, ox, oy, edge_x, edge_y, zx, zy)
        }

    def render_goal_image(self, task: str = "pick_and_place") -> np.ndarray:
        """Render a visual goal frame for the current scene layout.

        Args:
            task: ``"reach"`` places the gripper right at the target object with
                jaws closed; ``"pick_and_place"`` places the target object centered
                in the goal placement zone with the gripper at the goal.
        """
        goal_state = self.copy_state()
        if task == "reach":
            goal_state.gripper_x = goal_state.obj_x
            goal_state.gripper_y = goal_state.obj_y
            goal_state.grip_closed = True
            goal_state.holding = True
        elif task == "pick_and_place":
            goal_state.obj_x = goal_state.goal_x
            goal_state.obj_y = goal_state.goal_y
            goal_state.gripper_x = goal_state.goal_x
            goal_state.gripper_y = goal_state.goal_y
            goal_state.grip_closed = True
            goal_state.holding = True
        else:
            raise ValueError(f"Unknown task '{task}'; expected 'reach' or 'pick_and_place'")

        rgb, _ = self._render_state(goal_state)
        return rgb

    def expert_action(self, noise_std: float = 0.0) -> np.ndarray:
        """Simple scripted policy (used only for diverse trajectory exploration)."""
        s = self.state
        if not s.holding:
            dx = s.obj_x - s.gripper_x
            dy = s.obj_y - s.gripper_y
            dist = float(np.hypot(dx, dy))
            grip = 1.0 if dist <= self.grasp_radius * 1.15 else -1.0
        else:
            dx = s.goal_x - s.gripper_x
            dy = s.goal_y - s.gripper_y
            grip = 1.0

        dx = float(np.clip(dx, -self.max_step, self.max_step))
        dy = float(np.clip(dy, -self.max_step, self.max_step))
        if noise_std > 0.0:
            dx = float(np.clip(dx + self.rng.normal(0.0, noise_std), -self.max_step, self.max_step))
            dy = float(np.clip(dy + self.rng.normal(0.0, noise_std), -self.max_step, self.max_step))
        return np.array([dx, dy, grip], dtype=np.float32)
