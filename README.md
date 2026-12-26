# V-JEPA 2.1 Dense Robotics

[![CI](https://github.com/drmysore/vjepa21-dense-robotics/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/vjepa21-dense-robotics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A clean, self-contained PyTorch implementation and experimental benchmark reproducing the core scientific advances of **V-JEPA 2.1** ([arXiv:2603.14482](https://arxiv.org/abs/2603.14482), March 2026): **Dense Predictive Loss**, **Deep Self-Supervision**, and **Action-Conditioned Robotic Manipulation (V-JEPA 2.1-AC)** in a pixel-rendered 32×32 tabletop grasping and pick-and-place arena.

Part of the [AMI Labs World Models Portfolio](https://github.com/drmysore/vjepa21-dense-robotics) by [`drmysore`](https://github.com/drmysore).

---

## Scientific Motivation

Standard **V-JEPA 2** pretrains a Vision Transformer by predicting only **masked target patch tokens** at the **final encoder layer**. While effective for global action recognition, masked-only supervision at the final block allows visible context tokens to drift toward globally mixed summaries, degrading local spatial boundaries needed for fine-grained perception and robotic manipulation.

**V-JEPA 2.1** introduces two complementary pretraining upgrades on the **exact same architecture and unlabeled video clips**:

1. **Dense Predictive Loss**: Supervises **both** distance-weighted masked target tokens $\mathcal{M}$ and visible context tokens $\mathcal{V}$ against unmasked full-scene EMA target representations, anchoring every spatial patch to sharp local object, gripper, and goal-zone boundaries.
2. **Deep Self-Supervision**: Applies the dense predictive objective across multiple intermediate transformer blocks (**layers 2, 3, and 4**) rather than only the final layer, aligning intermediate features into a shared predictive space and enabling high-resolution multi-layer dense readouts.
3. **Position-Debiased SIGReg Stabilization**: Centers spatial patch tokens per grid slot across the batch before applying isotropic variance–covariance regularization, preventing static 2D positional embeddings from acting as a shortcut against dimensional collapse.

In **Stage 2**, the pretrained visual encoder is **completely frozen**, and a compact **Action-Conditioned Predictor (V-JEPA 2.1-AC)** is trained on short robot trajectories to predict next-step dense patch dynamics for zero-shot visual-goal **Cross-Entropy Method (CEM)** planning.

---

## Experimental Arena: `TabletopGraspEnv`

`TabletopGraspEnv` (`src/vjepa21/env.py`) renders a 32×32 RGB tabletop manipulation workspace featuring:
- An **articulated 2-DOF planar robotic arm** (analytic inverse kinematics from shoulder base through elbow to opening/closing pincer jaws) driven by continuous 3D actions $(dx, dy, \text{grip})$.
- **Graspable target objects** (colored cubes and cups across 5 palettes), **muted distractor clutter**, textured tabletop backgrounds, and a framed **goal placement zone**.
- Analytic **ground-truth dense semantic segmentation masks** (background, gripper/arm, target object, goal zone at both 32×32 pixel and 8×8 patch resolution) and **fine-grained spatial keypoints** (gripper tip, object centroid, object top edge, goal zone center) strictly for held-out frozen-probe evaluation.

---

## Measured Results (Reproducible Single-Core CPU Benchmark)

All metrics below are directly measured from `scripts/run_experiments.py` and saved in [`results/metrics.json`](results/metrics.json) (identical initialization, identical unlabeled video clips, identical Stage-2 trajectory budget, and identical frozen evaluation protocols).

### 1. Frozen Dense Spatial Segmentation & Keypoint Localization (Held-Out Scenes)

| Method (Frozen Encoder) | mIoU ↑ | Patch Acc ↑ | Pixel Acc ↑ | Gripper IoU ↑ | Object IoU ↑ | Goal IoU ↑ | Mean KP Error (px) ↓ | Obj Center Err (px) ↓ | Obj Edge Err (px) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V-JEPA 2** (Masked, Layer 4) | 62.73% | 89.13% | 81.79% | 68.01% | 31.69% | 58.95% | 3.73 px | 3.32 px | 4.17 px |
| **V-JEPA 2.1** (Dense + Deep, Layer 4) | 66.16% | 90.55% | 82.44% | 72.06% | 32.47% | 67.35% | 3.42 px | 3.03 px | 3.35 px |
| **V-JEPA 2.1** (Dense + Deep, Layers 2–4) | **69.00%** | **91.28%** | **82.62%** | **74.10%** | **36.84%** | **72.01%** | **3.14 px** | **2.07 px** | **3.00 px** |

![Dense Features Comparison](results/dense_features_comparison.png)

### 2. Stage-2 Action-Conditioned Latent Dynamics & Zero-Shot Visual-Goal CEM Control

| Method | 1-Step Dynamics Cosine ↑ | 1-Step Rel. Error ↓ | Zero-Shot Reach ↑ | PnP Grasp Rate ↑ | PnP Pick-and-Place ↑ | Final Obj–Goal Dist ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Policy** | — | — | 30.0% | 20.0% | 0.0% | 0.424 |
| **V-JEPA 2-AC** (Frozen V-JEPA 2 + CEM) | 0.8859 | 0.8680 | 30.0% | 30.0% | 30.0% | 0.316 |
| **V-JEPA 2.1-AC** (Frozen V-JEPA 2.1 + CEM) | **0.9517** | **0.7344** | **70.0%** | **55.0%** | **45.0%** | **0.257** |

![Robotic Grasping and Pick-and-Place Evaluation](results/robotic_grasping_eval.png)

---

## Repository Structure

```text
vjepa21-dense-robotics/
├── src/vjepa21/
│   ├── env.py          # TabletopGraspEnv (32x32 RGB, 2-DOF IK arm, grasping, dense masks & keypoints)
│   ├── dataset.py      # Unlabeled video clip, robot trajectory, and multi-block masking utilities
│   ├── model.py        # 4-layer PatchViTEncoder, EMA target encoder, PatchPredictor, ActionConditionedPredictor
│   ├── losses.py       # V-JEPA 2 baseline vs V-JEPA 2.1 Dense Predictive Loss + Deep Self-Supervision + SIGReg
│   ├── probes.py       # Frozen linear dense segmentation head & spatial-softmax keypoint probe
│   └── planner.py      # Stage-2 AC trainer & Zero-Shot Visual-Goal Multi-Scale Pyramid CEM planner
├── scripts/
│   └── run_experiments.py  # End-to-end pretraining, probing, AC training, CEM evaluation & figure generation
├── tests/
│   ├── test_env.py
│   ├── test_model_losses.py
│   └── test_planner.py
└── results/
    ├── metrics.json
    ├── dense_features_comparison.png
    └── robotic_grasping_eval.png
```

---

## Quickstart

```bash
# Install dependencies (CPU PyTorch recommended for lightweight runs)
pip install -r requirements.txt
pip install -e . --no-deps

# Run unit tests
OMP_NUM_THREADS=1 pytest -v

# Reproduce all Stage-1, probing, Stage-2 AC, CEM experiments and figures (~1 min on 1 CPU core)
OMP_NUM_THREADS=1 python scripts/run_experiments.py
```

---

## Citation

If you find this implementation helpful, please cite the original V-JEPA 2.1 paper:

```bibtex
@article{vjepa21_2026,
  title   = {V-JEPA 2.1: Dense Predictive Loss, Deep Self-Supervision, and Action-Conditioned Robotic Manipulation},
  author  = {Assran, Mido and Bardes, Adrien and Garrido, Quentin and LeCun, Yann and Meta FAIR World Models Team},
  journal = {arXiv preprint arXiv:2603.14482},
  year    = {2026}
}
```

## License

MIT License — Copyright (c) 2026 [drmysore](https://github.com/drmysore).
