from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from torchvision import transforms
from huggingface_hub import hf_hub_download


HF_REPO_ID = "facebook/sparsh-vjepa-base"
HF_FILENAME = "vjepa_vitbase.safetensors"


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
        self.drop_prob = drop_prob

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
        act_layer=nn.GELU,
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
        hidden_features = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=hidden_features,
            act_layer=act_layer,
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
        img_size: Tuple[int, int] = (320, 240),
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_size = img_size
        self.patch_size = (patch_size, patch_size)
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        grid_h = img_size[0] // patch_size
        grid_w = img_size[1] // patch_size
        self.num_patches = grid_h * grid_w * (num_frames // tubelet_size)

        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [B, C, T, H, W], got {tuple(x.shape)}")
        _, _, t, h, w = x.shape
        if t != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} frames, got {t}")
        if h % self.patch_size[0] != 0 or w % self.patch_size[1] != 0:
            raise ValueError("Input size must be divisible by patch size")

        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: Tuple[int, int] = (320, 240),
        patch_size: int = 16,
        num_frames: int = 4,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        ffn_bias: bool = True,
        proj_bias: bool = True,
        drop_path_rate: float = 0.0,
        init_values: float | None = 1.0,
        num_register_tokens: int = 0,
    ):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.embed_dim = embed_dim
        self.num_register_tokens = num_register_tokens

        self.patch_embed = PatchEmbed3D(
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens > 0
            else None
        )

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

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.patch_embed(x)
        x = x + self.pos_embed
        if self.register_tokens is not None:
            x = torch.cat(
                [self.register_tokens.expand(x.shape[0], -1, -1), x],
                dim=1,
            )

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        patch_tokens = x[:, self.num_register_tokens :]
        return {"x_norm_patchtokens": patch_tokens}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["x_norm_patchtokens"]


def candidate_prefixes() -> Iterable[str]:
    return (
        "",
        "model.",
        "module.",
        "backbone.",
        "encoder.",
        "context_encoder.",
        "context_encoder.backbone.",
        "context_encoder.module.backbone.",
        "module.backbone.",
        "target_encoder.",
        "target_encoder.backbone.",
    )


def remap_state_dict_keys(
    state_dict: Dict[str, torch.Tensor], model_keys: set[str]
) -> Dict[str, torch.Tensor]:
    best_state = state_dict
    best_score = (-1, 0)

    for prefix in candidate_prefixes():
        transformed = {
            (key[len(prefix) :] if prefix and key.startswith(prefix) else key): value
            for key, value in state_dict.items()
        }
        matched = sum(1 for key in transformed.keys() if key in model_keys)
        unexpected = sum(1 for key in transformed.keys() if key not in model_keys)
        score = (matched, -unexpected)
        if score > best_score:
            best_score = score
            best_state = transformed

    return best_state


def load_weights(model: nn.Module, weights_path: Path) -> None:
    if weights_path.suffix == ".safetensors":
        raw_state = load_safetensors(str(weights_path), device="cpu")
    else:
        checkpoint = torch.load(weights_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model", "module"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    checkpoint = checkpoint[key]
                    break
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)!r}")
        raw_state = checkpoint

    model_keys = set(model.state_dict().keys())
    mapped_state = remap_state_dict_keys(raw_state, model_keys)
    missing, unexpected = model.load_state_dict(mapped_state, strict=False)

    if len(missing) > 0:
        print(f"Missing keys: {len(missing)}")
    if len(unexpected) > 0:
        print(f"Unexpected keys: {len(unexpected)}")
    print(f"Loaded weights from {weights_path}")


def build_model() -> VisionTransformer:
    return VisionTransformer(
        img_size=(320, 240),
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        init_values=1.0,
        num_register_tokens=0,
    )


def preprocess_image(image_path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    if image.height < image.width:
        image = image.transpose(ROTATE_270)
    if not math.isclose(image.height / image.width, 4.0 / 3.0, rel_tol=0.0, abs_tol=1e-6):
        target_height = int(image.height / (4.0 / 3.0))
        top = max((image.height - target_height) // 2, 0)
        image = image.crop((0, top, image.width, top + target_height))
    transform = transforms.Compose(
        [
            transforms.Resize((320, 240), antialias=True),
            transforms.ToTensor(),
        ]
    )
    image_tensor = transform(image)  # [3, H, W]
    clip = image_tensor.unsqueeze(1).repeat(1, 4, 1, 1)  # [3, T, H, W]
    clip = clip.unsqueeze(0).to(device)  # [1, 3, T, H, W]
    return clip


def resolve_weights_path(local_weights: str | None) -> Path:
    if local_weights:
        return Path(local_weights)

    return Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sparsh V-JEPA feature demo")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional local path to vjepa_vitbase.safetensors",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Where to save the pooled feature tensor (.pt). Defaults next to the image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    model.eval()

    try:
        weights_path = resolve_weights_path(args.weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not resolve HF weights. Pass --weights /path/to/vjepa_vitbase.safetensors "
            "if you already have the file locally."
        ) from exc

    load_weights(model, weights_path)

    clip = preprocess_image(image_path, device)
    with torch.inference_mode():
        patch_tokens = model(clip)
        pooled_feature = patch_tokens.mean(dim=1)

    output_path = (
        Path(args.output)
        if args.output
        else image_path.with_name(f"{image_path.stem}.sparsh_feature.pt")
    )
    torch.save(
        {
            "patch_tokens": patch_tokens.cpu(),
            "pooled_feature": pooled_feature.cpu(),
        },
        output_path,
    )

    print(f"image: {tuple(clip.shape)}")
    print(f"patch_tokens: {tuple(patch_tokens.shape)}")
    print(f"pooled_feature: {tuple(pooled_feature.shape)}")
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
