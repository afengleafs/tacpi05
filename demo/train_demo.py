"""Train-style demo: run PI05TacPolicy.forward on a real vtds batch.

Replaces the synthetic-tensor smoke test (demo_pi05_tac.py) with a real batch
pulled from vtds. Wires up:
  - action chunk fetch (chunk_size timestamps for action.left_tcp)
  - tactile pair packing: (B, 4, 3, 240, 240) -> (cur, fut) each (B, 6, 224, 224)
  - vtds key names -> PI05TacPolicy constants (ACTION, OBS_STATE, ...)
  - task string -> PaliGemma tokenizer -> OBS_LANGUAGE_TOKENS / MASK

Usage:
    .venv/bin/python train_demo.py
"""

from pathlib import Path
import os

from utils.env import load_local_env  # noqa: E402

load_local_env(Path(__file__).with_name(".env"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from policy.configuration_pi05_tac import PI05TacConfig  # noqa: E402
from policy.modeling_pi05_tac import PI05TacPolicy  # noqa: E402


TACTILE_PREDICTION_DELTA = 5
CHUNK_SIZE = 20
BATCH_SIZE = 2

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "vtds"
DATASET_REPO = "vt/vtds"

RGB_KEYS = [
    "observation.images.cam_top",
    "observation.images.cam_left",
]
TACTILE_KEYS = [
    "observation.images.tactile.left_gripper_camera_1",
    "observation.images.tactile.left_gripper_camera_2",
]

# PaliGemma tokenizer — used to convert task strings to ids.
TOKENIZER_NAME = "google/paligemma-3b-pt-224"


def pack_tactile_pair(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4, 3, H, W) -> (cur, fut) each (B, 6, 224, 224).

    Channels = [frame_{t-TAU}, frame_t] for cur and
               [frame_{t+DELTA-TAU}, frame_{t+DELTA}] for fut.
    """
    cur = torch.cat([t[:, 0], t[:, 1]], dim=1)
    fut = torch.cat([t[:, 2], t[:, 3]], dim=1)
    cur = F.interpolate(cur, size=(224, 224), mode="bilinear", align_corners=False)
    fut = F.interpolate(fut, size=(224, 224), mode="bilinear", align_corners=False)
    return cur, fut


def remap_batch(raw: dict, tokenizer, device: torch.device) -> dict:
    """Convert a vtds-style batch into the layout PI05TacPolicy expects."""
    out: dict = {}

    out[ACTION] = raw["action.left_tcp"].to(device)                   # (B, chunk, 7)

    state = raw["observation.state.left_tcp"]
    if state.ndim == 3:                                                # (B, 1, 7) -> (B, 7)
        state = state[:, 0]
    out[OBS_STATE] = state.to(device)

    for cam in RGB_KEYS:
        img = raw[cam]
        if img.ndim == 5:                                              # (B, 1, 3, H, W) -> (B, 3, H, W)
            img = img[:, 0]
        out[cam] = img.to(device)

    for k in TACTILE_KEYS:
        cur, fut = pack_tactile_pair(raw[k].to(device))
        out[k] = cur                                                   # (B, 6, 224, 224)
        out[f"{k}.future"] = fut

    enc = tokenizer(raw["task"], padding="longest", return_tensors="pt")
    out[OBS_LANGUAGE_TOKENS] = enc["input_ids"].to(device)
    out[OBS_LANGUAGE_ATTENTION_MASK] = enc["attention_mask"].to(device).bool()

    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO, root=DATASET_ROOT)
    fps = dataset_metadata.fps
    print(f"Dataset fps: {fps}")

    TAU = 1.0 / fps
    DELTA = TACTILE_PREDICTION_DELTA / fps
    TAC_TS = [-TAU, 0.0, DELTA - TAU, DELTA]

    delta_timestamps = {
        "action.left_tcp": [i / fps for i in range(CHUNK_SIZE)],
        "observation.state.left_tcp": [0.0],
        **{k: [0.0] for k in RGB_KEYS},
        **{k: TAC_TS for k in TACTILE_KEYS},
    }

    dataset = LeRobotDataset(
        DATASET_REPO,
        root=DATASET_ROOT,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    cfg = PI05TacConfig(
        dtype="bfloat16" if device.type == "cuda" else "float32",
        device=str(device),
        push_to_hub=False,
        chunk_size=CHUNK_SIZE,
        n_action_steps=CHUNK_SIZE,
        num_inference_steps=4,
        tactile_in_keys=TACTILE_KEYS,
        n_tactile_sensors=len(TACTILE_KEYS),
        tactile_prediction_delta=TACTILE_PREDICTION_DELTA,
        input_features={
            **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
               for k in RGB_KEYS},
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
    )

    print(f"\nLoading tokenizer ({TOKENIZER_NAME}) ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    print("\nInstantiating PI05TacPolicy ...")
    policy = PI05TacPolicy(cfg)
    n_total = sum(p.numel() for p in policy.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
    print(f"  total params: {n_total:.1f}M  (trainable: {n_trainable:.1f}M)")

    print("\nFetching one vtds batch ...")
    raw_batch = next(iter(dataloader))
    print(f"  task: {raw_batch['task']}")
    batch = remap_batch(raw_batch, tokenizer, device)
    print("  remapped batch:")
    for k, v in batch.items():
        if torch.is_tensor(v):
            print(f"    {k}: {tuple(v.shape)} dtype={v.dtype}")

    print("\n[forward] training ...")
    policy.train()
    loss, loss_dict = policy.forward(batch)
    print(f"  total loss : {loss.item():.4f}")
    print(f"  action_loss: {loss_dict['action_loss']:.4f}")
    print(f"  tactile_loss: {loss_dict['tactile_loss']:.4f}")
    assert torch.isfinite(loss).item(), "non-finite loss"

    print("\n[backward] gradient sanity ...")
    loss.backward()
    n_grad = sum(1 for p in policy.parameters() if p.requires_grad and p.grad is not None)
    n_req = sum(1 for p in policy.parameters() if p.requires_grad)
    print(f"  params with non-None grad: {n_grad} / {n_req} trainable")
    assert n_grad > 0, "no gradients propagated"

    print("\nDONE ✓")


if __name__ == "__main__":
    main()
