"""End-to-end PI05Tac training on vtds, aligned with lerobot pi05 training defaults.

Closes the gaps train_checkpoint.py left open (per the lerobot research pass):

- Quantile normalization of OBS_STATE / ACTION via dataset.meta.stats q01/q99
  (lerobot NormalizerProcessorStep with QUANTILES mapping).
- State digitization -> prepended to the task prompt as
  ``"Task: <task>, State: <bins>;\\nAction: "`` (Pi05PrepareStateTokenizerProcessorStep).
- Tokenizer call: padding="max_length", max_length=200, padding_side="right".
- AdamW(lr=2.5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01) on trainable params.
- Cosine-with-warmup LR schedule (warmup 1000, decay 30000, peak 2.5e-5, end 2.5e-6).
- Gradient clipping at norm 1.0.
- chunk_size = 50, num_inference_steps = 10 (lerobot defaults).
- Periodic checkpoint saves + rolling loss / grad-norm / lr / throughput log.

GPU memory note: full fine-tune (~4.7B trainable) does not fit on a single 40 GB
GPU. By default we freeze the entire paligemma VLM (vision tower + language
model) and Sparsh, so only the action expert + tactile expert + their
projections / pooling / time-MLP are trained. Override with --no-freeze-vlm if
you have a larger GPU (or multi-GPU + DDP) and want a full fine-tune.

Usage:
    .venv/bin/python train_vtds.py [--steps N] [--batch-size N]
"""

from pathlib import Path
import argparse
import math
import os
import time

from utils.env import load_local_env  # noqa: E402

load_local_env(Path(__file__).with_name(".env"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import swanlab  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from model.state_dict_remap import load_pretrained_weights  # noqa: E402
from policy.configuration_pi05_tac import PI05TacConfig  # noqa: E402
from policy.modeling_pi05_tac import PI05TacPolicy  # noqa: E402
from utils.episode_split import split_episodes  # noqa: E402


# ------------------------------- Constants -------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

TACTILE_PREDICTION_DELTA = 5
CHUNK_SIZE = 50
NUM_INFERENCE_STEPS = 10

DATASET_ROOT = PROJECT_ROOT / "vtds"
DATASET_REPO = "vt/vtds"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoint"

TOKENIZER_NAME = "google/paligemma-3b-pt-224"
TOKENIZER_MAX_LENGTH = 200

RGB_KEYS = [
    "observation.images.cam_top",
    "observation.images.cam_left",
]
TACTILE_KEYS = [
    "observation.images.tactile.left_gripper_camera_1",
    "observation.images.tactile.left_gripper_camera_2",
]

ACTION_KEY = "action.left_tcp"
STATE_KEY = "observation.state.left_tcp"

# lerobot pi05 optimizer / scheduler preset
PEAK_LR = 2.5e-5
DECAY_LR = 2.5e-6
WARMUP_STEPS = 1000
DECAY_STEPS = 30000
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0



# --------------------- Normalization + state digitization ---------------------


def get_q01_q99(stats: dict, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    s = stats[key]
    if "q01" not in s or "q99" not in s:
        raise KeyError(
            f"{key} lacks q01/q99; run augment_dataset_quantile_stats.py first"
        )
    return (
        torch.as_tensor(s["q01"], dtype=torch.float32),
        torch.as_tensor(s["q99"], dtype=torch.float32),
    )


def normalize_unit(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Map [lo, hi] -> [-1, 1] using LeRobot QUANTILES rule (no clamp).
    Mirrors NormalizerProcessorStep at normalize_processor.py:362-377. Out-of
    range values intentionally fall outside [-1, 1] to preserve outlier
    magnitude for the flow-matching target.
    """
    denom = hi - lo
    denom = torch.where(denom == 0, torch.full_like(denom, 1e-8), denom)
    return 2.0 * (x - lo) / denom - 1.0


def discretize_state(state_norm: torch.Tensor) -> list[list[int]]:
    """Bin normalized state into 256 buckets via LeRobot's left-inclusive
    digitize rule. Mirrors Pi05PrepareStateTokenizerProcessorStep at
    processor_pi05.py:72-75 (np.digitize with linspace(-1, 1, 257)[:-1]).
    No padding to max_state_dim; each sample emits its real state dim (7).

    Note: torch.bucketize(right=True) matches np.digitize(right=False) — the
    two libraries flip the meaning of the `right` flag.
    """
    edges = torch.linspace(-1.0, 1.0, 257, device=state_norm.device)[:-1]
    bins = torch.bucketize(state_norm, edges, right=True) - 1
    return bins.cpu().tolist()


def build_prompts(tasks: list[str], state_bins: list[list[int]]) -> list[str]:
    return [
        f"Task: {task.strip().replace('_', ' ').replace(chr(10), ' ')}, "
        f"State: {' '.join(str(b) for b in bins)};\nAction: "
        for task, bins in zip(tasks, state_bins)
    ]


# ------------------------------ Tactile packing ------------------------------


def pack_tactile_pair(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4, 3, H, W) -> (cur, fut) each (B, 6, 224, 224)."""
    cur = torch.cat([t[:, 0], t[:, 1]], dim=1)
    fut = torch.cat([t[:, 2], t[:, 3]], dim=1)
    cur = F.interpolate(cur, size=(224, 224), mode="bilinear", align_corners=False)
    fut = F.interpolate(fut, size=(224, 224), mode="bilinear", align_corners=False)
    return cur, fut


# ------------------------------- Batch remap --------------------------------


def remap_batch(
    raw: dict,
    tokenizer,
    device: torch.device,
    action_lo: torch.Tensor,
    action_hi: torch.Tensor,
    state_lo: torch.Tensor,
    state_hi: torch.Tensor,
) -> dict:
    out: dict = {}

    # action: (B, chunk, 7) -> normalize -> [-1, 1]
    action = raw[ACTION_KEY].to(torch.float32)
    out[ACTION] = normalize_unit(
        action, action_lo[None, None], action_hi[None, None]
    ).to(device)

    # state: (B, 1, 7) or (B, 7) -> squeeze + normalize
    state = raw[STATE_KEY]
    if state.ndim == 3:
        state = state[:, 0]
    state = state.to(torch.float32)
    state_norm = normalize_unit(state, state_lo[None], state_hi[None])
    out[OBS_STATE] = state_norm.to(device)

    # RGB: pass-through (image preprocessing happens inside PI05Tac)
    for cam in RGB_KEYS:
        img = raw[cam]
        if img.ndim == 5:
            img = img[:, 0]
        out[cam] = img.to(device)

    # tactile: pack (B, 4, 3, H, W) -> cur + fut, each (B, 6, 224, 224)
    for k in TACTILE_KEYS:
        cur, fut = pack_tactile_pair(raw[k].to(device))
        out[k] = cur
        out[f"{k}.future"] = fut

    # Prompt: "Task: <task>, State: <bin0> <bin1> ...;\nAction: "
    state_bins = discretize_state(state_norm)
    prompts = build_prompts(raw["task"], state_bins)
    enc = tokenizer(
        prompts,
        padding="max_length",
        max_length=TOKENIZER_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    out[OBS_LANGUAGE_TOKENS] = enc["input_ids"].to(device)
    out[OBS_LANGUAGE_ATTENTION_MASK] = enc["attention_mask"].to(device).bool()

    return out


# ---------------------------- LR / checkpointing ----------------------------


def build_lr_lambda(warmup: int, decay: int, peak_lr: float, end_lr: float):
    """Linear warmup -> cosine decay from peak_lr to end_lr."""
    end_ratio = end_lr / peak_lr

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, decay - warmup)
        if progress >= 1.0:
            return end_ratio
        return end_ratio + 0.5 * (1.0 - end_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def save_checkpoint(policy: torch.nn.Module, save_dir: Path, step: int) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().cpu() for k, v in policy.state_dict().items()}
    save_file(state, str(save_dir / "model.safetensors"))
    print(f"  [save] step={step} -> {save_dir / 'model.safetensors'}")


def _report_trainable(policy: torch.nn.Module) -> None:
    """Print a short breakdown of which top-level submodules are trainable."""
    groups: dict[str, tuple[int, int]] = {}
    for name, p in policy.named_parameters():
        top = name.split(".", 3)
        key = ".".join(top[:3]) if len(top) >= 3 else name
        tot, tr = groups.get(key, (0, 0))
        groups[key] = (tot + p.numel(), tr + (p.numel() if p.requires_grad else 0))
    total_tr = sum(tr for _, tr in groups.values())
    total = sum(tot for tot, _ in groups.values())
    print(f"\nTrainable breakdown ({total_tr / 1e6:.1f}M / {total / 1e6:.1f}M):")
    for key, (tot, tr) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        if tr > 0:
            print(f"  trainable {key:60s}  {tr / 1e6:>8.2f}M / {tot / 1e6:>8.2f}M")


# --------------------------------- Main ---------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--peak-lr", type=float, default=PEAK_LR)
    p.add_argument("--decay-lr", type=float, default=DECAY_LR)
    p.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    p.add_argument("--decay-steps", type=int, default=DECAY_STEPS)
    p.add_argument("--log-freq", type=int, default=20)
    p.add_argument("--save-freq", type=int, default=5000)
    p.add_argument("--save-dir", type=Path,
                   default=PROJECT_ROOT / "outputs" / "pi05_tac_vtds")
    p.add_argument("--freeze-vlm", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Freeze the entire paligemma VLM (vision + language). "
                        "Only action_expert + tactile_expert + their projections train.")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--tactile-loss-weight", type=float, default=0.1,
                   help="Weight for the auxiliary tactile prediction loss.")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="Fraction of episodes held out per task for validation.")
    p.add_argument("--val-freq", type=int, default=1000,
                   help="Run validation every N steps; 0 disables.")
    p.add_argument("--val-batches", type=int, default=50,
                   help="Max val batches per validation pass (caps wall-clock cost).")
    p.add_argument("--val-seed", type=int, default=42,
                   help="Seeds noise/time draws inside val forward for stable val curves.")
    p.add_argument("--swanlab", action=argparse.BooleanOptionalAction, default=True,
                   help="Log metrics + config to swanlab. Use --no-swanlab for smoke tests.")
    p.add_argument("--swanlab-project", type=str, default="vtvla")
    p.add_argument("--swanlab-workspace", type=str, default="leafsflowers")
    p.add_argument("--swanlab-run-name", type=str, default=None,
                   help="Experiment name in swanlab. Defaults to save-dir basename "
                        "+ tactile-loss-weight, e.g. 'pi05_tac_vtds_lerobot_tlw0.1'.")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- swanlab init (before heavy work so config is logged even if init crashes later)
    if args.swanlab:
        run_name = args.swanlab_run_name or f"{args.save_dir.name}_tlw{args.tactile_loss_weight}"
        swanlab.init(
            project=args.swanlab_project,
            workspace=args.swanlab_workspace,
            experiment_name=run_name,
            config={
                # cli
                "steps": args.steps,
                "batch_size": args.batch_size,
                "num_workers": args.num_workers,
                "peak_lr": args.peak_lr,
                "decay_lr": args.decay_lr,
                "warmup_steps": args.warmup_steps,
                "decay_steps": args.decay_steps,
                "log_freq": args.log_freq,
                "save_freq": args.save_freq,
                "save_dir": str(args.save_dir),
                "freeze_vlm": args.freeze_vlm,
                "gradient_checkpointing": args.gradient_checkpointing,
                "tactile_loss_weight": args.tactile_loss_weight,
                "seed": args.seed,
                "val_frac": args.val_frac,
                "val_freq": args.val_freq,
                "val_batches": args.val_batches,
                "val_seed": args.val_seed,
                # hardcoded constants
                "chunk_size": CHUNK_SIZE,
                "num_inference_steps": NUM_INFERENCE_STEPS,
                "tactile_prediction_delta": TACTILE_PREDICTION_DELTA,
                "adam_betas": list(ADAM_BETAS),
                "adam_eps": ADAM_EPS,
                "weight_decay": WEIGHT_DECAY,
                "grad_clip_norm": GRAD_CLIP_NORM,
                "tokenizer": TOKENIZER_NAME,
                "tokenizer_max_length": TOKENIZER_MAX_LENGTH,
                "dataset_repo": DATASET_REPO,
                "dataset_root": str(DATASET_ROOT),
                "rgb_keys": RGB_KEYS,
                "tactile_keys": TACTILE_KEYS,
                "action_key": ACTION_KEY,
                "state_key": STATE_KEY,
            },
        )
        print(f"swanlab: project={args.swanlab_project} run={run_name}")

    # ---- dataset
    dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO, root=DATASET_ROOT)
    fps = dataset_metadata.fps
    print(f"Dataset fps: {fps}")

    TAU = 1.0 / fps
    DELTA = TACTILE_PREDICTION_DELTA / fps
    TAC_TS = [-TAU, 0.0, DELTA - TAU, DELTA]

    delta_timestamps = {
        ACTION_KEY: [i / fps for i in range(CHUNK_SIZE)],
        STATE_KEY: [0.0],
        **{k: [0.0] for k in RGB_KEYS},
        **{k: TAC_TS for k in TACTILE_KEYS},
    }

    train_eps, val_eps = split_episodes(DATASET_ROOT, val_frac=args.val_frac, seed=args.seed)
    print(f"Episode split: train={len(train_eps)} val={len(val_eps)}")

    dataset = LeRobotDataset(
        DATASET_REPO,
        root=DATASET_ROOT,
        delta_timestamps=delta_timestamps,
        episodes=train_eps,
        video_backend="pyav",
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    val_dataset = LeRobotDataset(
        DATASET_REPO,
        root=DATASET_ROOT,
        delta_timestamps=delta_timestamps,
        episodes=val_eps,
        video_backend="pyav",
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )
    print(f"val_dataset frames: {len(val_dataset)}  batches: {len(val_loader)}")

    stats = dataset.meta.stats
    action_lo, action_hi = get_q01_q99(stats, ACTION_KEY)
    state_lo, state_hi = get_q01_q99(stats, STATE_KEY)
    print(f"action q01={action_lo.tolist()}")
    print(f"action q99={action_hi.tolist()}")

    if args.swanlab:
        swanlab.config.update({
            "fps": fps,
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "train_dataset_frames": len(dataset),
            "val_dataset_frames": len(val_dataset),
            "action_q01": action_lo.tolist(),
            "action_q99": action_hi.tolist(),
            "state_q01": state_lo.tolist(),
            "state_q99": state_hi.tolist(),
        })

    # ---- policy
    cfg = PI05TacConfig(
        dtype="bfloat16",
        device=str(device),
        push_to_hub=False,
        chunk_size=CHUNK_SIZE,
        n_action_steps=CHUNK_SIZE,
        num_inference_steps=NUM_INFERENCE_STEPS,
        gradient_checkpointing=args.gradient_checkpointing,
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

    print(f"\nLoading tokenizer ({TOKENIZER_NAME}) ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    print("\nInstantiating PI05TacPolicy ...")
    policy = PI05TacPolicy(cfg)
    n_total = sum(p.numel() for p in policy.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
    print(f"  total params: {n_total:.1f}M  (trainable: {n_trainable:.1f}M)")

    print(f"\nLoading pretrained checkpoint from {CHECKPOINT_PATH} ...")
    load_pretrained_weights(policy, str(CHECKPOINT_PATH), strict=False, local_files_only=True)
    policy.to(device)

    if args.freeze_vlm:
        for p in policy.model.paligemma_with_expert.paligemma.parameters():
            p.requires_grad_(False)
        print("\nFroze policy.model.paligemma_with_expert.paligemma (VLM).")

    _report_trainable(policy)

    if args.swanlab:
        # Re-count trainable after freeze so the logged number reflects what actually trains.
        n_trainable_post = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
        swanlab.config.update({
            "total_params_M": float(n_total),
            "trainable_params_M_pre_freeze": float(n_trainable),
            "trainable_params_M": float(n_trainable_post),
        })

    # ---- optimizer + scheduler
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.peak_lr,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(args.warmup_steps, args.decay_steps,
                                  args.peak_lr, args.decay_lr),
    )

    print(
        f"\nTraining {args.steps} steps  batch={args.batch_size}  "
        f"peak_lr={args.peak_lr}  warmup={args.warmup_steps}  decay={args.decay_steps}"
    )
    args.save_dir.mkdir(parents=True, exist_ok=True)

    policy.train()

    # ---- training loop
    step = 0
    loss_sum = action_sum = tac_sum = grad_sum = 0.0
    n_acc = 0
    nonfinite_count = 0
    t_window = time.time()
    dl_iter = iter(dataloader)

    try:
        while step < args.steps:
            try:
                raw_batch = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dataloader)
                raw_batch = next(dl_iter)

            batch = remap_batch(
                raw_batch, tokenizer, device,
                action_lo, action_hi, state_lo, state_hi,
            )

            loss, loss_dict = policy.forward(batch)

            if not torch.isfinite(loss):
                print(f"  [step {step}] non-finite loss, skipping optimizer step")
                optimizer.zero_grad(set_to_none=True)
                nonfinite_count += 1
                if args.swanlab:
                    swanlab.log({"train/nonfinite_count": nonfinite_count}, step=step)
                step += 1
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            loss_sum += loss.item()
            action_sum += float(loss_dict["action_loss"])
            tac_sum += float(loss_dict["tactile_loss"])
            grad_sum += float(grad_norm)
            n_acc += 1
            step += 1

            if step % args.log_freq == 0:
                dt = time.time() - t_window
                samples = n_acc * args.batch_size
                avg_loss = loss_sum / n_acc
                avg_action = action_sum / n_acc
                avg_tac = tac_sum / n_acc
                avg_grad = grad_sum / n_acc
                cur_lr = scheduler.get_last_lr()[0]
                sps = samples / dt
                print(
                    f"step {step:6d}/{args.steps}  "
                    f"loss={avg_loss:.4f}  "
                    f"action={avg_action:.4f}  "
                    f"tactile={avg_tac:.4f}  "
                    f"|g|={avg_grad:.2f}  "
                    f"lr={cur_lr:.2e}  "
                    f"{sps:.1f} samp/s"
                )
                if args.swanlab:
                    swanlab.log({
                        "train/loss": avg_loss,
                        "train/action_loss": avg_action,
                        "train/tactile_loss": avg_tac,
                        "train/grad_norm": avg_grad,
                        "train/lr": cur_lr,
                        "train/samples_per_sec": sps,
                    }, step=step)
                loss_sum = action_sum = tac_sum = grad_sum = 0.0
                n_acc = 0
                t_window = time.time()

            if args.val_freq > 0 and step % args.val_freq == 0:
                # Lazy import: infer.py imports from train_vtds, so a top-level
                # import here would create a circular load when train_vtds runs
                # as __main__.
                from infer import evaluate_action_loss

                t_val = time.time()
                val_loss = evaluate_action_loss(
                    policy, val_loader, tokenizer, device,
                    action_lo, action_hi, state_lo, state_hi,
                    max_batches=args.val_batches, seed=args.val_seed,
                )
                val_elapsed = time.time() - t_val
                n_used = min(args.val_batches, len(val_loader))
                print(
                    f"  [val @ step {step:6d}] action_loss={val_loss:.4f}  "
                    f"({n_used} batches, {val_elapsed:.1f}s)"
                )
                if args.swanlab:
                    swanlab.log({
                        "val/action_loss": val_loss,
                        "val/elapsed_sec": val_elapsed,
                    }, step=step)
                t_window = time.time()

            if step % args.save_freq == 0 or step == args.steps:
                save_checkpoint(policy, args.save_dir / f"step_{step:06d}", step)

        print("\nDONE")
    finally:
        if args.swanlab:
            swanlab.finish()


if __name__ == "__main__":
    main()
