from dataclasses import dataclass
from typing import Literal

from model.gemma_config import get_gemma_config


@dataclass
class TacExpertConfig:
    variant: str = "gemma_300m"
    vocab_size: int = 257152
    hidden_activation: str = "gelu_pytorch_tanh"
    dtype: Literal["bfloat16", "float32"] = "float32"

    use_adarms: bool = False
    adarms_cond_dim: int | None = None

    width: int = 0
    depth: int = 0
    mlp_dim: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0

    def __post_init__(self):
        gemma_cfg = get_gemma_config(self.variant)
        self.width = gemma_cfg.width
        self.depth = gemma_cfg.depth
        self.mlp_dim = gemma_cfg.mlp_dim
        self.num_heads = gemma_cfg.num_heads
        self.num_kv_heads = gemma_cfg.num_kv_heads
        self.head_dim = gemma_cfg.head_dim

        if self.use_adarms and self.adarms_cond_dim is None:
            self.adarms_cond_dim = self.width

        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"Invalid dtype: {self.dtype}")
