from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = PROJECT_ROOT / "sparsh" / "weights" / "vjepa_vitbase.safetensors"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "tactile_left_gripper_camera_2.png"
IMAGE_SIZE = (320, 240)
PATCH_SIZE = 16
NUM_FRAMES = 4
TUBELET_SIZE = 2
EMBED_DIM = 768
DEPTH = 12
NUM_HEADS = 12
MLP_RATIO = 4.0


def create_ndgrid(
    resolution: List[int],
    device: torch.device = torch.device("cpu"),
    normalized_coords: bool = True,
    dtype: torch.dtype = torch.float,
) -> torch.Tensor:
    axes = []
    for res in resolution:
        if normalized_coords:
            axes.append(torch.linspace(-1, 1, res + 1, dtype=dtype, device=device)[:-1])
        else:
            axes.append(torch.arange(0, res, dtype=dtype, device=device))
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, grid.shape[-1])



def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float | None = None):
        super().__init__()
        self.drop_prob = drop_prob or 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1.0):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: float | None = 1.0,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.ls1 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=drop,
            bias=ffn_bias,
        )
        self.ls2 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class PatchEmbed3D(nn.Module):
    def __init__(
        self,
        num_frames: int,
        tubelet_size: int = 2,
        img_size: tuple[int, int] = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        in_chans: int = 3,
        embed_dim: int = EMBED_DIM,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = (patch_size, patch_size)
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
        self.num_patches = (
            (num_frames // tubelet_size)
            * (img_size[0] // patch_size)
            * (img_size[1] // patch_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [B, C, T, H, W], got {tuple(x.shape)}")
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class SinusoidalEmbed(nn.Module):
    def __init__(self, size: List[int], stride: List[int], embed_dim: int = EMBED_DIM):
        super().__init__()
        assert len(size) == len(stride)
        patch_grid_size = [s // stride[i] for i, s in enumerate(size)]
        self.embed_dim = embed_dim
        self.patches_resolution = patch_grid_size
        self.num_bands = math.ceil(self.embed_dim / (2 * len(size)))
        resolution = 10000
        frequency_bands = torch.stack(
            [
                torch.linspace(0, 1.0, steps=self.num_bands + 1)[:-1]
                for _ in range(len(size))
            ],
            dim=0,
        )
        frequency_bands = resolution**-frequency_bands
        self.register_buffer("frequency_bands", frequency_bands)
        self.register_buffer("cached_encoding", None, persistent=False)

    def forward(self, device: torch.device, normalized_coords: bool = False):
        if self.cached_encoding is not None:
            if self.cached_encoding.device == device:
                return self.cached_encoding
            return self.cached_encoding.to(device, non_blocking=True)

        grid = create_ndgrid(
            self.patches_resolution,
            device=device,
            normalized_coords=normalized_coords,
        )
        if grid.dim() < 2:
            grid = grid[..., None]

        features = grid[..., None] * self.get_buffer("frequency_bands")
        encoded_pos = torch.cat([torch.sin(features), torch.cos(features)], dim=-1)
        encoded_pos = encoded_pos.flatten(-2, -1)
        self.cached_encoding = encoded_pos[..., : self.embed_dim]
        return self.cached_encoding


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: tuple[int, int] = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        num_frames: int = NUM_FRAMES,
        tubelet_size: int = TUBELET_SIZE,
        in_chans: int = 3,
        embed_dim: int = EMBED_DIM,
        depth: int = DEPTH,
        num_heads: int = NUM_HEADS,
        mlp_ratio: float = MLP_RATIO,
        qkv_bias: bool = True,
        ffn_bias: bool = True,
        proj_bias: bool = True,
        drop_path_rate: float = 0.0,
        init_values: float | None = 1.0,
        num_register_tokens: int = 1,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.num_register_tokens = num_register_tokens

        self.patch_embed = PatchEmbed3D(
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.pos_embed = SinusoidalEmbed(
            [num_frames, img_size[0], img_size[1]],
            [tubelet_size, patch_size, patch_size],
            embed_dim=embed_dim,
        )
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))

        drop_path_rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    drop_path_rate=drop_path_rates[i],
                    init_values=init_values,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Identity()

        nn.init.normal_(self.register_tokens, std=1e-6)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x + self.pos_embed(x.device)
        x = torch.cat([self.register_tokens.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, self.num_register_tokens :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


def build_model() -> VisionTransformer:
    return VisionTransformer()


def load_weights(model: nn.Module, weights_path: Path) -> None:
    state = load_file(str(weights_path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. missing={missing}, unexpected={unexpected}")


def preprocess_image(image_path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE[0], IMAGE_SIZE[1]), antialias=True),
            transforms.ToTensor(),
        ]
    )
    image_tensor = transform(image)  # [3, H, W]
    clip = image_tensor.unsqueeze(1).repeat(1, NUM_FRAMES, 1, 1)  # [3, T, H, W]
    return clip.unsqueeze(0).to(device)  # [1, 3, T, H, W]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Sparsh V-JEPA features")
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Input image path",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_PATH,
        help="Path to vjepa_vitbase.safetensors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .pt file path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(args.image)
    if not args.weights.exists():
        raise FileNotFoundError(args.weights)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device).eval()
    load_weights(model, args.weights)

    clip = preprocess_image(args.image, device)
    with torch.inference_mode():
        patch_tokens = model(clip)
        pooled_feature = patch_tokens.mean(dim=1)

    output_path = args.output or args.image.with_name(f"{args.image.stem}.sparsh_feature.pt")
    torch.save(
        {
            "image": str(args.image),
            "weights": str(args.weights),
            "patch_tokens": patch_tokens.detach().cpu(),
            "pooled_feature": pooled_feature.detach().cpu(),
        },
        output_path,
    )

    print(f"image: {tuple(clip.shape)}")
    print(f"patch_tokens: {tuple(patch_tokens.shape)}")
    print(f"pooled_feature: {tuple(pooled_feature.shape)}")
    print(f"pooled_feature_head: {pooled_feature[0, :16].detach().cpu().tolist()}")
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
