"""End-to-end smoke test for PI₀.₅ + tactile expert (pi05_tac).

Constructs the 3-expert model from scratch (no pretrained weights), runs
forward() on a synthetic batch, then runs predict_action_chunk() to exercise
the cached-denoise inference path. Designed to fit on a single GPU with bf16.

Usage:
    .venv/bin/python demo_pi05_tac.py
"""

from pathlib import Path
import os

# Load .env (HF cache etc.) — mirrors train.py.
from utils.env import load_local_env  # noqa: E402

load_local_env(Path(__file__).with_name(".env"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import torch  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from policy.configuration_pi05_tac import PI05TacConfig  # noqa: E402
from policy.modeling_pi05_tac import PI05TacPolicy  # noqa: E402
from model.utils import make_att_2d_masks  # noqa: E402


def build_synthetic_batch(cfg: PI05TacConfig, device: torch.device,
                          batch_size: int = 2):
    image_resolution = cfg.image_resolution
    action_dim = cfg.output_features[ACTION].shape[0]
    state_dim = cfg.input_features[OBS_STATE].shape[0]
    seq_len_tokens = 12  # arbitrary short prompt

    batch = {
        OBS_STATE: torch.randn(batch_size, state_dim, device=device),
        OBS_LANGUAGE_TOKENS: torch.randint(
            0, 257000, (batch_size, seq_len_tokens), device=device
        ),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(
            batch_size, seq_len_tokens, dtype=torch.bool, device=device
        ),
        ACTION: torch.randn(batch_size, cfg.chunk_size, action_dim, device=device),
    }
    for k in cfg.image_features:
        batch[k] = torch.rand(batch_size, 3, *image_resolution, device=device)
    for k in cfg.tactile_in_keys:
        batch[k] = torch.rand(batch_size, 6, 224, 224, device=device)
        batch[f"{k}.future"] = torch.rand(batch_size, 6, 224, 224, device=device)
    return batch


def cumsum_mask_sanity_check(cfg: PI05TacConfig):
    """Verify the three-tier cumsum mask matches the design (VLM ≤ Tac ≤ Action)."""
    B = 2
    vlm_len, tac_len, act_len = 17, cfg.tactile_tokens_per_sensor, cfg.chunk_size
    total = vlm_len + tac_len + act_len
    pad = torch.ones(B, total, dtype=torch.bool)
    att = torch.zeros(B, total, dtype=torch.bool)
    att[:, vlm_len] = True
    att[:, vlm_len + tac_len] = True
    cs = torch.cumsum(att, dim=1)
    assert (cs[:, :vlm_len] == 0).all()
    assert (cs[:, vlm_len:vlm_len + tac_len] == 1).all()
    assert (cs[:, vlm_len + tac_len:] == 2).all()
    m = make_att_2d_masks(pad, att)[0]
    assert m[0, :vlm_len].all() and not m[0, vlm_len:].any(), "VLM must see only VLM"
    assert (m[vlm_len, :vlm_len + tac_len].all()
            and not m[vlm_len, vlm_len + tac_len:].any()), "Tac must see VLM+Tac"
    assert m[-1].all(), "Action must see everything"
    print("  cumsum mask sanity: PASS")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dtype_str = "bfloat16" if device.type == "cuda" else "float32"
    cfg = PI05TacConfig(
        dtype=dtype_str,
        device=str(device),
        push_to_hub=False,
        chunk_size=20,
        n_action_steps=20,
        num_inference_steps=4,
        tactile_in_keys=["observation.images.tactile.synthetic"],
        n_tactile_sensors=1,
        input_features={
            "observation.images.cam_high": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 224, 224)
            ),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
    )

    print("Cumsum / mask sanity:")
    cumsum_mask_sanity_check(cfg)

    print("\nInstantiating PI05TacPolicy ...")
    policy = PI05TacPolicy(cfg)
    n_params = sum(p.numel() for p in policy.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
    print(f"  total params: {n_params:.1f}M  (trainable: {n_trainable:.1f}M)")
    print(f"  paligemma_with_expert n_experts: {policy.model.paligemma_with_expert.n_experts}")
    print(f"  sparsh frozen: {not any(p.requires_grad for p in policy.model.sparsh.parameters())}")

    batch = build_synthetic_batch(cfg, device, batch_size=2)
    print(f"\nSynthetic batch keys: {sorted(batch.keys())}")

    print("\n[1/2] Training forward ...")
    policy.train()
    loss, loss_dict = policy.forward(batch)
    print(f"  total loss: {loss.item():.4f}")
    print(f"  loss_dict: {{ 'action_loss': {loss_dict['action_loss']:.4f}, "
          f"'tactile_loss': {loss_dict['tactile_loss']:.4f} }}")
    assert torch.isfinite(loss).item(), "loss is non-finite"

    print("\n[2/2] Inference (predict_action_chunk) ...")
    policy.eval()
    with torch.no_grad():
        actions = policy.predict_action_chunk(batch)
    expected_shape = (2, cfg.chunk_size, cfg.output_features[ACTION].shape[0])
    print(f"  predicted chunk shape: {tuple(actions.shape)}  (expected {expected_shape})")
    assert tuple(actions.shape) == expected_shape, "Wrong action chunk shape"
    assert torch.isfinite(actions).all().item(), "non-finite actions"

    print("\nALL CHECKS PASSED ✓")


if __name__ == "__main__":
    main()
