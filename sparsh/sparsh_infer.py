from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms


# ---------------------------------------------------------------------------
# Config — Sparsh V-JEPA base
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = PROJECT_ROOT / "sparsh" / "weights" / "vjepa_vitbase.safetensors"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "tactile_left_gripper_camera_2.png"

# Match training distribution: paper §C.2 — "reshaped to 224 × 224 for ViT processing"
IMAGE_SIZE = (224, 224)            # (H, W)
PATCH_SIZE = 16                    # checkpoint conv kernel is 16×16
NUM_FRAMES = 4                     # clip = [t-6, t-4, t-2, t]
FRAME_STRIDE = 2                   # spacing between sampled frames
TUBELET_SIZE = 2
EMBED_DIM = 768
DEPTH = 12
NUM_HEADS = 12
MLP_RATIO = 4.0

# Sparsh-style background subtraction shifts no-contact to mid-gray (128).
BG_SUBTRACT_SHIFT = 128


# ---------------------------------------------------------------------------
# Sensor presets — informational + consistency check for --bg
# ---------------------------------------------------------------------------
SENSOR_PRESETS = {
    "auto": {
        "needs_bg": None,
        "desc": "Auto: do background subtraction iff --bg is provided.",
    },
    "digit": {
        "needs_bg": True,
        "desc": "DIGIT (markerless) — background subtraction required.",
    },
    "gelsight_mini": {
        "needs_bg": True,
        "desc": "GelSight Mini (markerless) — background subtraction required.",
    },
    "gelsight17": {
        "needs_bg": False,
        "desc": "GelSight'17 (with markers) — markers ARE the static-shear "
                "signal; bg subtraction would erase them.",
    },
}


# ---------------------------------------------------------------------------
# Model (unchanged — defines the ViT-B/16 V-JEPA encoder)
# ---------------------------------------------------------------------------
def create_ndgrid(resolution, device=torch.device("cpu"),
                  normalized_coords=True, dtype=torch.float):
    axes = []
    for res in resolution:
        if normalized_coords:
            axes.append(torch.linspace(-1, 1, res + 1, dtype=dtype, device=device)[:-1])
        else:
            axes.append(torch.arange(0, res, dtype=dtype, device=device))
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, grid.shape[-1])


def drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rand = x.new_empty(shape).bernoulli_(keep)
    if keep > 0.0:
        rand.div_(keep)
    return x * rand


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob or 0.0

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1.0):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, proj_bias=True,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        qkv = (self.qkv(x)
               .reshape(b, n, 3, self.num_heads, c // self.num_heads)
               .permute(2, 0, 3, 1, 4))
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x); x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False,
                 proj_bias=True, ffn_bias=True, drop=0.0, attn_drop=0.0,
                 init_values=1.0, drop_path_rate=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              proj_bias=proj_bias, attn_drop=attn_drop,
                              proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=nn.GELU, drop=drop, bias=ffn_bias)
        self.ls2 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class PatchEmbed3D(nn.Module):
    def __init__(self, num_frames, tubelet_size=2, img_size=IMAGE_SIZE,
                 patch_size=PATCH_SIZE, in_chans=3, embed_dim=EMBED_DIM):
        super().__init__()
        self.img_size = img_size
        self.patch_size = (patch_size, patch_size)
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv3d(
            in_channels=in_chans, out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
        self.num_patches = ((num_frames // tubelet_size)
                            * (img_size[0] // patch_size)
                            * (img_size[1] // patch_size))

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"Expected [B, C, T, H, W], got {tuple(x.shape)}")
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class SinusoidalEmbed(nn.Module):
    def __init__(self, size, stride, embed_dim=EMBED_DIM):
        super().__init__()
        assert len(size) == len(stride)
        patch_grid_size = [s // stride[i] for i, s in enumerate(size)]
        self.embed_dim = embed_dim
        self.patches_resolution = patch_grid_size
        self.num_bands = math.ceil(self.embed_dim / (2 * len(size)))
        resolution = 10000
        frequency_bands = torch.stack(
            [torch.linspace(0, 1.0, steps=self.num_bands + 1)[:-1]
             for _ in range(len(size))], dim=0,
        )
        frequency_bands = resolution ** -frequency_bands
        self.register_buffer("frequency_bands", frequency_bands)
        self.register_buffer("cached_encoding", None, persistent=False)

    def forward(self, device, normalized_coords=False):
        if self.cached_encoding is not None:
            if self.cached_encoding.device == device:
                return self.cached_encoding
            return self.cached_encoding.to(device, non_blocking=True)
        grid = create_ndgrid(self.patches_resolution, device=device,
                             normalized_coords=normalized_coords)
        if grid.dim() < 2:
            grid = grid[..., None]
        features = grid[..., None] * self.get_buffer("frequency_bands")
        encoded_pos = torch.cat([torch.sin(features), torch.cos(features)], dim=-1)
        encoded_pos = encoded_pos.flatten(-2, -1)
        self.cached_encoding = encoded_pos[..., : self.embed_dim]
        return self.cached_encoding


class VisionTransformer(nn.Module):
    def __init__(self, img_size=IMAGE_SIZE, patch_size=PATCH_SIZE,
                 num_frames=NUM_FRAMES, tubelet_size=TUBELET_SIZE,
                 in_chans=3, embed_dim=EMBED_DIM, depth=DEPTH,
                 num_heads=NUM_HEADS, mlp_ratio=MLP_RATIO,
                 qkv_bias=True, ffn_bias=True, proj_bias=True,
                 drop_path_rate=0.0, init_values=1.0, num_register_tokens=1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.num_register_tokens = num_register_tokens

        self.patch_embed = PatchEmbed3D(
            num_frames=num_frames, tubelet_size=tubelet_size,
            img_size=img_size, patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim,
        )
        self.pos_embed = SinusoidalEmbed(
            [num_frames, img_size[0], img_size[1]],
            [tubelet_size, patch_size, patch_size],
            embed_dim=embed_dim,
        )
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))

        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, proj_bias=proj_bias, ffn_bias=ffn_bias,
                  drop_path_rate=dpr[i], init_values=init_values)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Identity()
        nn.init.normal_(self.register_tokens, std=1e-6)

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed(x.device)
        x = torch.cat([self.register_tokens.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, self.num_register_tokens:]

    def forward(self, x):
        return self.forward_features(x)


def build_model():
    return VisionTransformer()


def load_weights(model, weights_path):
    state = load_file(str(weights_path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch. missing={missing}, unexpected={unexpected}"
        )


# ---------------------------------------------------------------------------
# Sparsh-style preprocessing
# ---------------------------------------------------------------------------
def load_image_uint8(path: Path) -> np.ndarray:
    """Load RGB image → uint8 ndarray [H, W, 3]."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def resize_uint8(frame: np.ndarray, size: tuple) -> np.ndarray:
    """size = (H, W). Bilinear (PIL default)."""
    pil = Image.fromarray(frame).resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def subtract_background(frame: np.ndarray, bg: np.ndarray,
                        shift: int = BG_SUBTRACT_SHIFT) -> np.ndarray:
    """Sparsh background subtraction (markerless sensors only).

    Result is uint8 with the no-contact case mapped to `shift` (default 128).
    Do NOT call this on GelSight'17 — markers would be cancelled out.
    """
    if frame.shape != bg.shape:
        raise ValueError(
            f"Shape mismatch: frame {frame.shape} vs bg {bg.shape}"
        )
    diff = frame.astype(np.int32) - bg.astype(np.int32) + shift
    return np.clip(diff, 0, 255).astype(np.uint8)


def preprocess_clip(frame_paths: Sequence[Path],
                    bg_path: Optional[Path],
                    image_size: tuple,
                    device: torch.device) -> torch.Tensor:
    """Build [1, 3, T, H, W] tensor for Sparsh.

      per frame:  load
                  ├─► bg_path is None  → straight to resize
                  └─► bg_path is not None → subtract bg first
                  → resize to image_size → ToTensor

    Frames must be passed in time order [t-6, t-4, t-2, t].
    """
    bg = load_image_uint8(bg_path) if bg_path is not None else None
    to_tensor = transforms.ToTensor()

    frames: list[torch.Tensor] = []
    for p in frame_paths:
        img = load_image_uint8(p)

        if bg is not None:
            bg_aligned = bg if bg.shape == img.shape \
                else resize_uint8(bg, (img.shape[0], img.shape[1]))
            img = subtract_background(img, bg_aligned)

        img = resize_uint8(img, image_size)   # → 224×224
        frames.append(to_tensor(img))          # [3, H, W] in [0, 1]

    clip = torch.stack(frames, dim=1)          # [3, T, H, W]
    return clip.unsqueeze(0).to(device)        # [1, 3, T, H, W]


# ---------------------------------------------------------------------------
# Optional helper: sample 4 frames from a video at stride=2
# ---------------------------------------------------------------------------
def sample_frames_from_video(video_path: Path,
                             num_frames: int = NUM_FRAMES,
                             stride: int = FRAME_STRIDE,
                             tmp_dir: Optional[Path] = None) -> list[Path]:
    """Read a video, dump frames [..., t-2*stride, t-stride, t] to tmp PNGs,
    return their paths in time order. Uses OpenCV if available, else
    falls back to imageio."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < (num_frames - 1) * stride + 1:
            raise ValueError(
                f"Video too short: {total} frames, need at least "
                f"{(num_frames - 1) * stride + 1}"
            )
        target_indices = [total - 1 - (num_frames - 1 - i) * stride
                          for i in range(num_frames)]
        out_dir = tmp_dir or video_path.parent / f".{video_path.stem}_frames"
        out_dir.mkdir(exist_ok=True)
        paths = []
        for k, idx in enumerate(target_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Failed to read frame {idx}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            p = out_dir / f"frame_{k:02d}_idx{idx}.png"
            Image.fromarray(rgb).save(p)
            paths.append(p)
        cap.release()
        return paths
    except ImportError:
        import imageio.v3 as iio
        video = iio.imread(video_path)         # [T, H, W, 3]
        total = video.shape[0]
        if total < (num_frames - 1) * stride + 1:
            raise ValueError(f"Video too short: {total} frames")
        target_indices = [total - 1 - (num_frames - 1 - i) * stride
                          for i in range(num_frames)]
        out_dir = tmp_dir or video_path.parent / f".{video_path.stem}_frames"
        out_dir.mkdir(exist_ok=True)
        paths = []
        for k, idx in enumerate(target_indices):
            p = out_dir / f"frame_{k:02d}_idx{idx}.png"
            Image.fromarray(video[idx]).save(p)
            paths.append(p)
        return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def resolve_frame_paths(args: argparse.Namespace) -> list[Path]:
    if args.video is not None:
        if not args.video.exists():
            raise FileNotFoundError(args.video)
        return sample_frames_from_video(args.video, NUM_FRAMES, FRAME_STRIDE)

    if args.frames is not None:
        if len(args.frames) != NUM_FRAMES:
            raise ValueError(
                f"--frames expects exactly {NUM_FRAMES} paths in time order "
                f"[t-6, t-4, t-2, t]; got {len(args.frames)}"
            )
        return list(args.frames)

    if args.image is None:
        raise ValueError("Provide --frames, --video, or --image")
    if not args.image.exists():
        raise FileNotFoundError(args.image)
    print(f"[info] only --image given; replicating it {NUM_FRAMES} times. "
          f"V-JEPA's temporal signal will be zero — use --frames or --video "
          f"for real inference.")
    return [args.image] * NUM_FRAMES


def resolve_bg_path(args: argparse.Namespace) -> Optional[Path]:
    """Cross-check --bg against --sensor preset."""
    preset = SENSOR_PRESETS[args.sensor]
    needs_bg = preset["needs_bg"]

    if needs_bg is True and args.bg is None:
        raise ValueError(
            f"sensor='{args.sensor}': {preset['desc']} "
            f"Please pass --bg <reference_no_contact_image>."
        )
    if needs_bg is False and args.bg is not None:
        print(f"[warn] sensor='{args.sensor}': {preset['desc']} "
              f"Ignoring the --bg you passed.")
        return None
    if args.bg is not None and not args.bg.exists():
        raise FileNotFoundError(args.bg)
    return args.bg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Sparsh V-JEPA features")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--frames", type=Path, nargs="+", default=None,
                     help=f"{NUM_FRAMES} frame paths in time order: "
                          f"t-6, t-4, t-2, t")
    src.add_argument("--video", type=Path, default=None,
                     help="Video path; last 4 frames at stride=2 will be sampled")
    src.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH,
                     help="Single-image fallback (replicated; no temporal signal)")
    parser.add_argument("--sensor",
                        choices=list(SENSOR_PRESETS.keys()),
                        default="auto",
                        help="Sensor type — controls whether --bg is required. "
                             "Use 'gelsight17' for marker-based sensors.")
    parser.add_argument("--bg", type=Path, default=None,
                        help="Reference no-contact image of the SAME sensor "
                             "(only for markerless DIGIT / GelSight Mini)")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_PATH,
                        help="Path to vjepa_vitbase.safetensors")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .pt file path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(args.weights)

    print(f"[info] sensor preset: {args.sensor} — "
          f"{SENSOR_PRESETS[args.sensor]['desc']}")

    frame_paths = resolve_frame_paths(args)
    for p in frame_paths:
        if not p.exists():
            raise FileNotFoundError(p)

    bg_path = resolve_bg_path(args)
    print(f"[info] background subtraction: {'ON' if bg_path else 'OFF'}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device).eval()
    load_weights(model, args.weights)

    clip = preprocess_clip(frame_paths, bg_path, IMAGE_SIZE, device)
    with torch.inference_mode():
        patch_tokens = model(clip)              # [B, N_patches, 768]
        pooled_feature = patch_tokens.mean(1)   # [B, 768]

    last = frame_paths[-1]
    output_path = args.output or last.with_name(f"{last.stem}.sparsh_feature.pt")
    torch.save(
        {
            "frames": [str(p) for p in frame_paths],
            "bg": str(bg_path) if bg_path else None,
            "sensor": args.sensor,
            "weights": str(args.weights),
            "image_size": IMAGE_SIZE,
            "patch_size": PATCH_SIZE,
            "tubelet_size": TUBELET_SIZE,
            "patch_tokens": patch_tokens.detach().cpu(),
            "pooled_feature": pooled_feature.detach().cpu(),
        },
        output_path,
    )

    print(f"clip:           {tuple(clip.shape)}     "
          f"(expect [1, 3, 4, 224, 224])")
    print(f"patch_tokens:   {tuple(patch_tokens.shape)} "
          f"(expect [1, 392, 768])")
    print(f"pooled_feature: {tuple(pooled_feature.shape)}")
    print(f"pooled_head:    {pooled_feature[0, :16].detach().cpu().tolist()}")
    print(f"saved:          {output_path}")


if __name__ == "__main__":
    main()
