"""Unit tests for PatchViTEncoder, Dense Predictive Loss, Deep Self-Supervision, and SIGReg."""

from __future__ import annotations

import os
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.set_num_threads(1)

from vjepa21.dataset import sample_block_masks
from vjepa21.losses import sigreg_loss, vjepa2_loss, vjepa21_dense_deep_loss
from vjepa21.model import PatchViTEncoder, VJEPA21WorldModel


def test_patch_vit_tokenization_and_intermediates():
    torch.manual_seed(0)
    enc = PatchViTEncoder(embed_dim=32, num_layers=4, num_heads=4)
    x = torch.rand(4, 3, 32, 32)

    out_full = enc(x, return_intermediates=False)
    assert out_full.shape == (4, 64, 32)

    inter = enc(x, return_intermediates=True)
    assert set(inter.keys()) == {1, 2, 3, 4}
    for _layer_id, feat in inter.items():
        assert feat.shape == (4, 64, 32)
    assert torch.allclose(out_full, inter[4])

    vis_idx, mask_idx, bool_mask = sample_block_masks(batch_size=4, mask_ratio=0.75)
    assert vis_idx.shape[1] + mask_idx.shape[1] == 64
    assert int(bool_mask[0].sum().item()) == mask_idx.shape[1]

    inter_vis = enc(x, vis_idx=vis_idx, return_intermediates=True)
    assert inter_vis[2].shape == (4, vis_idx.shape[1], 32)
    assert inter_vis[4].shape == (4, vis_idx.shape[1], 32)


def test_vjepa2_vs_vjepa21_losses_and_deep_supervision_gradients():
    torch.manual_seed(1)
    model_v2 = VJEPA21WorldModel(embed_dim=32, num_layers=4, num_heads=4, pred_layers=1)
    model_v21 = VJEPA21WorldModel(embed_dim=32, num_layers=4, num_heads=4, pred_layers=1)

    ft = torch.rand(8, 3, 32, 32)
    ft1 = torch.rand(8, 3, 32, 32)
    vis_idx, mask_idx, _ = sample_block_masks(batch_size=8, mask_ratio=0.75)

    # V-JEPA 2: masked-only final layer -> pred_vis == 0, layer_embed[2..3] get zero grad
    loss_v2, stats_v2 = vjepa2_loss(model_v2, ft, ft1, vis_idx, mask_idx)
    assert torch.isfinite(loss_v2)
    assert stats_v2["pred_vis"] == 0.0
    loss_v2.backward()
    l_emb_grad_v2 = model_v2.predictor.layer_embed.weight.grad
    assert l_emb_grad_v2 is not None
    assert l_emb_grad_v2[4].abs().sum().item() > 0.0
    assert l_emb_grad_v2[2].abs().sum().item() == 0.0
    assert l_emb_grad_v2[3].abs().sum().item() == 0.0

    # V-JEPA 2.1: Dense Predictive Loss + Deep Self-Supervision -> pred_vis > 0, layers 2, 3, 4 all receive gradients
    loss_v21, stats_v21 = vjepa21_dense_deep_loss(model_v21, ft, ft1, vis_idx, mask_idx)
    assert torch.isfinite(loss_v21)
    assert stats_v21["pred_vis"] > 0.0
    loss_v21.backward()

    l_emb_grad_v21 = model_v21.predictor.layer_embed.weight.grad
    assert l_emb_grad_v21 is not None
    for lid in (2, 3, 4):
        assert l_emb_grad_v21[lid].abs().sum().item() > 0.0
    for blk in model_v21.context_encoder.blocks:
        assert blk.mlp[0].weight.grad is not None
        assert blk.mlp[0].weight.grad.abs().sum().item() > 0.0

    # Target encoder stays frozen and updates cleanly via EMA
    for p in model_v21.target_encoder.parameters():
        assert p.grad is None
    before = model_v21.target_encoder.patch_embed.weight.clone()
    with torch.no_grad():
        model_v21.context_encoder.patch_embed.weight.add_(0.5)
    model_v21.update_ema(decay=0.5)
    after = model_v21.target_encoder.patch_embed.weight
    assert not torch.allclose(before, after)


def test_position_debiased_sigreg_penalizes_positional_shortcut():
    # Pure positional shortcut: identical vectors at each patch position across all batch items
    pos_only = torch.randn(1, 64, 32).expand(8, 64, 32).clone()
    idx = torch.arange(64).unsqueeze(0).expand(8, 64)
    isotropic_visual = torch.randn(8, 64, 32)

    loss_shortcut = sigreg_loss(pos_only, patch_idx=idx)
    loss_visual = sigreg_loss(isotropic_visual, patch_idx=idx)
    assert loss_shortcut > loss_visual
