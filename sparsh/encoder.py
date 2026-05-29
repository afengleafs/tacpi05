"""Importable Sparsh-MAE ViT-Base encoder.

Pure model classes extracted from sparsh_mae_infer.py — no CLI, no PIL/numpy
preprocessing. Inputs are already-stacked tensors of shape (B, 6, 224, 224)
(two RGB frames concatenated along the channel dim per the Sparsh-MAE recipe).
Outputs (B, 196, 768) patch features.

The original sparsh_mae_infer.py CLI is preserved untouched; this file is a
clean re-implementation of the same nn.Module subclasses so that the policy
can construct a frozen Sparsh encoder without going through file paths.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file


IMAGE_SIZE = (224, 224)
PATCH_SIZE = 16
IN_CHANS_PER_FRAME = 3
NUM_FRAMES = 2
EMBED_DIM = 768
DEPTH = 12
NUM_HEADS = 12
MLP_RATIO = 4.0


def create_ndgrid(resolution: Sequence[int], device=torch.device("cpu"),
                  normalized_coords: bool = True,
                  dtype: torch.dtype = torch.float) -> torch.Tensor:
    axes = []
    for res in resolution:
        if normalized_coords:
            axes.append(torch.linspace(-1, 1, res + 1, dtype=dtype, device=device)[:-1])
        else:
            axes.append(torch.arange(0, res, dtype=dtype, device=device))
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, grid.shape[-1])


def drop_path(x: torch.Tensor, drop_prob: float = 0.0,
              training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rand = x.new_empty(shape).bernoulli_(keep)
    if keep > 0.0:
        rand.div_(keep)
    return x * rand


class DropPath(nn.Module):
    def __init__(self, drop_prob: float | None = None):
        super().__init__()
        self.drop_prob = drop_prob or 0.0

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1.0):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int | None = None,
                 out_features: int | None = None, act_layer=nn.GELU,
                 drop: float = 0.0, bias: bool = True):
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
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 proj_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0):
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
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, proj_bias: bool = True,
                 ffn_bias: bool = True, drop: float = 0.0,
                 attn_drop: float = 0.0, init_values: float = 1.0,
                 drop_path_rate: float = 0.0):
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


class PatchEmbed2D(nn.Module):
    def __init__(self, img_size=IMAGE_SIZE, patch_size: int = PATCH_SIZE,
                 in_chans: int = 2 * IN_CHANS_PER_FRAME,
                 embed_dim: int = EMBED_DIM):
        super().__init__()
        self.img_size = img_size
        self.patch_size = (patch_size, patch_size)
        self.in_chans = in_chans
        self.proj = nn.Conv2d(in_channels=in_chans, out_channels=embed_dim,
                              kernel_size=patch_size, stride=patch_size)
        self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected [B, C, H, W], got {tuple(x.shape)}")
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class SinusoidalEmbed(nn.Module):
    def __init__(self, size, stride, embed_dim: int = EMBED_DIM):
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

    def forward(self, device, normalized_coords: bool = False):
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
    def __init__(self, img_size=IMAGE_SIZE, patch_size: int = PATCH_SIZE,
                 in_chans: int = 2 * IN_CHANS_PER_FRAME,
                 embed_dim: int = EMBED_DIM, depth: int = DEPTH,
                 num_heads: int = NUM_HEADS, mlp_ratio: float = MLP_RATIO,
                 qkv_bias: bool = True, ffn_bias: bool = True,
                 proj_bias: bool = True, drop_path_rate: float = 0.0,
                 init_values: float = 1.0):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed2D(
            img_size=img_size, patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim,
        )
        self.pos_embed = SinusoidalEmbed(
            [img_size[0], img_size[1]],
            [patch_size, patch_size],
            embed_dim=embed_dim,
        )

        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, proj_bias=proj_bias, ffn_bias=ffn_bias,
                  drop_path_rate=dpr[i], init_values=init_values)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Identity()

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed(x.device)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x):
        return self.forward_features(x)


DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "mae_vitbase.safetensors"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SparshMAEEncoder(nn.Module):
    """Frozen Sparsh-MAE ViT-Base encoder.

    Input  : (B, 6, 224, 224)  two RGB frames concatenated on the channel dim
    Output : (B, 196, 768)     patch features after final LayerNorm
    """

    def __init__(self, weights_path: str | Path | None = None,
                 freeze: bool = True,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.vit = VisionTransformer()
        path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Sparsh-MAE weights not found at {path}")
        state = load_file(str(path), device="cpu")
        missing, unexpected = self.vit.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Sparsh-MAE checkpoint mismatch. missing={missing}, "
                f"unexpected={unexpected}"
            )
        self.vit.to(dtype=dtype)
        self._frozen = freeze
        if freeze:
            for p in self.parameters():
                p.requires_grad = False
            self.vit.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._frozen:
            with torch.no_grad():
                return self.vit(x)
        return self.vit(x)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen:
            self.vit.eval()
        return self
