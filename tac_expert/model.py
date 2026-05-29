from typing import Literal

import torch
from torch import nn

from transformers.models.auto import CONFIG_MAPPING
from lerobot.policies.pi_gemma import PiGemmaForCausalLM

from .config import TacExpertConfig


class TacExpertModel(nn.Module):

    def __init__(self, config: TacExpertConfig):
        super().__init__()
        self.config = config

        gemma_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=config.head_dim,
            hidden_size=config.width,
            intermediate_size=config.mlp_dim,
            num_attention_heads=config.num_heads,
            num_hidden_layers=config.depth,
            num_key_value_heads=config.num_kv_heads,
            vocab_size=config.vocab_size,
            hidden_activation=config.hidden_activation,
            dtype="float32",
            use_adarms=config.use_adarms,
            adarms_cond_dim=config.adarms_cond_dim,
        )

        self.gemma = PiGemmaForCausalLM(config=gemma_config_hf)

        self._cast_dtype(config.dtype)

    def _cast_dtype(self, precision: Literal["bfloat16", "float32"]):
        if precision == "float32":
            self.to(dtype=torch.float32)
            return
        if precision != "bfloat16":
            raise ValueError(f"Invalid precision: {precision}")

        self.to(dtype=torch.bfloat16)

        params_to_keep_float32 = [
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.gemma.model.embed_tokens(tokens)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        use_cache: bool | None = None,
        adarms_cond: torch.Tensor | None = None,
    ):
        return self.gemma.model.forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            adarms_cond=adarms_cond,
        )
