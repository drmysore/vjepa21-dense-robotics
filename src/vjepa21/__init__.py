"""V-JEPA 2.1: Dense Predictive Loss, Deep Self-Supervision & Action-Conditioned Robotics."""

from vjepa21.env import TabletopGraspEnv
from vjepa21.model import (
    ActionConditionedPredictor,
    PatchPredictor,
    PatchViTEncoder,
    VJEPA21WorldModel,
)
from vjepa21.losses import (
    sigreg_loss,
    vjepa2_loss,
    vjepa21_dense_deep_loss,
)
from vjepa21.planner import VisualGoalCEMPlanner

__all__ = [
    "TabletopGraspEnv",
    "PatchViTEncoder",
    "PatchPredictor",
    "ActionConditionedPredictor",
    "VJEPA21WorldModel",
    "sigreg_loss",
    "vjepa2_loss",
    "vjepa21_dense_deep_loss",
    "VisualGoalCEMPlanner",
]
