from dataclasses import dataclass, field
from lerobot.configs.policies import PreTrainedConfig

from .configuration_pi05 import PI05Config


@PreTrainedConfig.register_subclass("pi05_tac")
@dataclass
class PI05TacConfig(PI05Config):
    tactile_expert_variant: str = "gemma_300m"
    tactile_feat_dim: int = 768
    n_tactile_sensors: int = 1
    # Number of tokens per sensor fed into the joint-attention backbone. This
    # is the *post-pool* count — Sparsh emits 196 patches/sensor, then
    # AttentivePool distills them to this many summary tokens.
    tactile_tokens_per_sensor: int = 32
    tactile_pool_heads: int = 8
    freeze_sparsh: bool = True
    tactile_loss_weight: float = 0.1
    tactile_prediction_delta: int = 5
    sparsh_weights_path: str = "sparsh/weights/mae_vitbase.safetensors"
    tactile_in_keys: list[str] = field(default_factory=list)
    tactile_use_adarms: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.tactile_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(
                f"Invalid tactile_expert_variant: {self.tactile_expert_variant}"
            )
        if self.tactile_feat_dim % self.tactile_pool_heads != 0:
            raise ValueError(
                f"tactile_feat_dim ({self.tactile_feat_dim}) must be divisible by "
                f"tactile_pool_heads ({self.tactile_pool_heads})."
            )


__all__ = ["PI05TacConfig"]
