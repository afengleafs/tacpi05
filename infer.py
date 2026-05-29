"""Held-out validation for PI05Tac on vtds.

CLI usage:
    .venv/bin/python infer.py \\
        --checkpoint outputs/pi05_tac_vtds_lerobot/step_010000 \\
        --val-batches 200

Programmatic usage (from train_vtds.py):
    from infer import evaluate_action_loss
    val_loss = evaluate_action_loss(policy, val_loader, tokenizer, device,
                                     action_lo, action_hi, state_lo, state_hi,
                                     max_batches=50, seed=42)

`evaluate_action_loss` averages the un-weighted action loss
(`loss_dict["action_loss"]` from `PI05TacPolicy.forward`) across a bounded
number of val batches. The RNG is reseeded inside the loop so flow-matching
noise/time draws are reproducible across val passes — under a fixed model the
returned value is deterministic.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import os

from utils.env import load_local_env  # noqa: E402

load_local_env(Path(__file__).with_name(".env"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

from model.state_dict_remap import load_pretrained_weights  # noqa: E402
from policy.configuration_pi05_tac import PI05TacConfig  # noqa: E402
from policy.modeling_pi05_tac import PI05TacPolicy  # noqa: E402

from train_vtds import (  # noqa: E402
    remap_batch,
    get_q01_q99,
    ACTION_KEY,
    STATE_KEY,
    RGB_KEYS,
    TACTILE_KEYS,
    CHUNK_SIZE,
    NUM_INFERENCE_STEPS,
    TACTILE_PREDICTION_DELTA,
    TOKENIZER_NAME,
    DATASET_REPO,
    DATASET_ROOT,
)
from utils.episode_split import split_episodes  # noqa: E402


@torch.no_grad()
def evaluate_action_loss(
    policy: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    tokenizer,
    device: torch.device,
    action_lo: torch.Tensor,
    action_hi: torch.Tensor,
    state_lo: torch.Tensor,
    state_hi: torch.Tensor,
    max_batches: int = 50,
    seed: int = 42,
) -> float:
    """Run val_loader and average un-weighted action_loss across up to max_batches.

    Reseeds torch RNG before iterating so the flow-matching noise/time draws are
    reproducible — under a fixed model and fixed val split, the returned value
    is deterministic. Restores policy.train() if it was training on entry.
    """
    was_training = policy.training
    policy.eval()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    total = 0.0
    n = 0
    for i, raw in enumerate(val_loader):
        if i >= max_batches:
            break
        batch = remap_batch(
            raw, tokenizer, device,
            action_lo, action_hi, state_lo, state_hi,
        )
        _, loss_dict = policy.forward(batch)
        total += float(loss_dict["action_loss"])
        n += 1

    if was_training:
        policy.train()
    return total / max(n, 1)


def build_val_loader(
    val_eps: list[int],
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[torch.utils.data.DataLoader, LeRobotDataset]:
    metadata = LeRobotDatasetMetadata(DATASET_REPO, root=DATASET_ROOT)
    fps = metadata.fps
    tau = 1.0 / fps
    delta = TACTILE_PREDICTION_DELTA / fps
    tac_ts = [-tau, 0.0, delta - tau, delta]
    delta_timestamps = {
        ACTION_KEY: [i / fps for i in range(CHUNK_SIZE)],
        STATE_KEY: [0.0],
        **{k: [0.0] for k in RGB_KEYS},
        **{k: tac_ts for k in TACTILE_KEYS},
    }
    val_dataset = LeRobotDataset(
        DATASET_REPO,
        root=DATASET_ROOT,
        delta_timestamps=delta_timestamps,
        episodes=val_eps,
        video_backend="pyav",
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    return val_loader, val_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Path to a directory containing model.safetensors.")
    p.add_argument("--val-batches", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1000,
                   help="Same --seed used at training time; selects the val split.")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--val-seed", type=int, default=42,
                   help="Seeds noise/time draws inside the val forward.")
    p.add_argument("--tactile-loss-weight", type=float, default=0.1,
                   help="Only affects the combined loss; un-weighted action loss "
                        "is what gets reported.")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_eps, val_eps = split_episodes(DATASET_ROOT, val_frac=args.val_frac, seed=args.seed)
    print(f"Episode split: train={len(train_eps)} val={len(val_eps)}")

    val_loader, val_dataset = build_val_loader(
        val_eps, args.batch_size, args.num_workers, device,
    )
    print(f"val_dataset frames: {len(val_dataset)}  batches: {len(val_loader)}")

    stats = val_dataset.meta.stats
    action_lo, action_hi = get_q01_q99(stats, ACTION_KEY)
    state_lo, state_hi = get_q01_q99(stats, STATE_KEY)

    cfg = PI05TacConfig(
        dtype="bfloat16",
        device=str(device),
        push_to_hub=False,
        chunk_size=CHUNK_SIZE,
        n_action_steps=CHUNK_SIZE,
        num_inference_steps=NUM_INFERENCE_STEPS,
        gradient_checkpointing=False,
        tactile_in_keys=TACTILE_KEYS,
        n_tactile_sensors=len(TACTILE_KEYS),
        tactile_loss_weight=args.tactile_loss_weight,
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

    print(f"Loading tokenizer ({TOKENIZER_NAME}) ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    print("Instantiating PI05TacPolicy ...")
    policy = PI05TacPolicy(cfg)

    print(f"Loading checkpoint from {args.checkpoint} ...")
    load_pretrained_weights(policy, str(args.checkpoint), strict=False, local_files_only=True)
    policy.to(device)
    policy.eval()

    print(f"Running validation: max_batches={args.val_batches}, val_seed={args.val_seed}")
    val_loss = evaluate_action_loss(
        policy, val_loader, tokenizer, device,
        action_lo, action_hi, state_lo, state_hi,
        max_batches=args.val_batches, seed=args.val_seed,
    )
    n_used = min(args.val_batches, len(val_loader))
    print(f"\nval action_loss = {val_loss:.4f}  (over {n_used} batches, "
          f"{n_used * args.batch_size} samples)")


if __name__ == "__main__":
    main()
