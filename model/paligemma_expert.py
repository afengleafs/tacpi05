from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from lerobot.utils.import_utils import _transformers_available

from policy.configuration_pi05 import DEFAULT_IMAGE_SIZE

if TYPE_CHECKING or _transformers_available:
    from transformers.cache_utils import DynamicCache
    from transformers.models.auto import CONFIG_MAPPING
    from transformers.models.gemma import modeling_gemma

    from lerobot.policies.pi_gemma import (
        PaliGemmaForConditionalGenerationWithPiGemma,
        PiGemmaForCausalLM,
        _gated_residual,
        layernorm_forward,
    )
else:
    CONFIG_MAPPING = None
    modeling_gemma = None
    PiGemmaForCausalLM = None
    _gated_residual = None
    layernorm_forward = None
    PaliGemmaForConditionalGenerationWithPiGemma = None
    DynamicCache = None


def compute_layer_complete(
    layer_idx,
    inputs_embeds,
    attention_mask,
    position_ids,
    adarms_cond,
    models,
    past_key_values=None,
    prefix_len_for_cache: int | None = None,
):
    """Run one joint-attention layer across N experts.

    Args:
        inputs_embeds: list of length N. Entry i is either a tensor of shape
            (B, seq_i, hidden) processed by ``models[i]``, or ``None`` (skip
            this expert this layer — currently unused; all entries are
            tensors when this function is invoked).
        models: parallel list of N submodules (e.g. paligemma.model.language_model,
            tactile_expert.model, gemma_expert.model). ``models[0]`` is always
            the VLM language model — it owns the shared RoPE and the attention
            module passed to ``eager_attention_forward``.
        past_key_values: optional HF ``DynamicCache``. When given together with
            ``prefix_len_for_cache``, the per-layer K/V for the first
            ``prefix_len_for_cache`` tokens (post-RoPE) is stored. The action
            expert's segment is intentionally NOT cached.
        prefix_len_for_cache: how many leading tokens of the concatenated
            sequence to cache. Typically ``sum(e.shape[1] for e in inputs_embeds[:-1])``.
    """
    query_states = []
    key_states = []
    value_states = []
    gates = []
    for i, hidden_states in enumerate(inputs_embeds):
        layer = models[i].layers[layer_idx]
        hidden_states, gate = layernorm_forward(layer.input_layernorm, hidden_states, adarms_cond[i])
        gates.append(gate)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
        query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states.append(query_state)
        key_states.append(key_state)
        value_states.append(value_state)
    query_states = torch.cat(query_states, dim=2)
    key_states = torch.cat(key_states, dim=2)
    value_states = torch.cat(value_states, dim=2)
    dummy_tensor = torch.zeros(
        query_states.shape[0],
        query_states.shape[2],
        query_states.shape[-1],
        device=query_states.device,
        dtype=query_states.dtype,
    )
    vlm_lm = models[0]
    cos, sin = vlm_lm.rotary_emb(dummy_tensor, position_ids)
    query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
        query_states, key_states, cos, sin, unsqueeze_dim=1
    )

    # Store post-RoPE prefix K/V into the cache so that downstream cached
    # denoising can attend over [VLM ⊕ Tactile] segments without recomputing.
    if past_key_values is not None and prefix_len_for_cache is not None:
        past_key_values.update(
            key_states[:, :, :prefix_len_for_cache, :].contiguous(),
            value_states[:, :, :prefix_len_for_cache, :].contiguous(),
            layer_idx,
        )

    batch_size = query_states.shape[0]
    vlm_self_attn = vlm_lm.layers[layer_idx].self_attn
    scaling = vlm_self_attn.scaling
    att_output, _ = modeling_gemma.eager_attention_forward(
        vlm_self_attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling,
    )
    head_dim = vlm_self_attn.head_dim
    # 1 * 8 * head_dim = num_kv_heads * num_heads * head_dim, hardcoded for the
    # gemma_2b / gemma_300m configs used here (num_kv_heads=1, num_heads=8).
    att_output = att_output.reshape(batch_size, -1, 1 * 8 * head_dim)
    outputs_embeds = []
    start_pos = 0
    for i, hidden_states in enumerate(inputs_embeds):
        layer = models[i].layers[layer_idx]
        end_pos = start_pos + hidden_states.shape[1]
        if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
            att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
        out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
        out_emb = _gated_residual(hidden_states, out_emb, gates[i])
        after_first_residual = out_emb.clone()
        out_emb, gate = layernorm_forward(layer.post_attention_layernorm, out_emb, adarms_cond[i])
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out_emb = out_emb.to(dtype=torch.bfloat16)
        out_emb = layer.mlp(out_emb)
        out_emb = _gated_residual(after_first_residual, out_emb, gate)
        outputs_embeds.append(out_emb)
        start_pos = end_pos
    return outputs_embeds


class PaliGemmaWithExpertModel(nn.Module):
    """Joint-attention container hosting a frozen-ish VLM and 1 or 2 small
    Gemma experts. The classical PI₀.₅ configuration is 2 experts (VLM +
    action). The tactile-extended configuration adds a third expert
    (VLM + tactile + action). When ``tactile_expert_config`` is None this
    class is byte-for-byte equivalent to the original 2-expert version.
    """

    def __init__(
        self,
        vlm_config,
        action_expert_config,
        tactile_expert_config=None,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
        image_size: int = DEFAULT_IMAGE_SIZE,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
    ):
        super().__init__()
        self.has_tactile = tactile_expert_config is not None
        self.n_experts = 3 if self.has_tactile else 2
        if use_adarms is None:
            use_adarms = [False, False, True] if self.has_tactile else [False, True]
        if len(use_adarms) != self.n_experts:
            raise ValueError(
                f"use_adarms must have length {self.n_experts}, got {len(use_adarms)}"
            )
        self.use_adarms = list(use_adarms)
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.image_size = image_size
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.dtype = "float32"

        action_use_adarms = use_adarms[-1]
        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            dtype="float32",
            use_adarms=action_use_adarms,
            adarms_cond_dim=action_expert_config.width if action_use_adarms else None,
        )

        self.paligemma = PaliGemmaForConditionalGenerationWithPiGemma(config=vlm_config_hf)
        self.gemma_expert = PiGemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None

        if self.has_tactile:
            tactile_use_adarms = use_adarms[1]
            tactile_expert_config_hf = CONFIG_MAPPING["gemma"](
                head_dim=tactile_expert_config.head_dim,
                hidden_size=tactile_expert_config.width,
                intermediate_size=tactile_expert_config.mlp_dim,
                num_attention_heads=tactile_expert_config.num_heads,
                num_hidden_layers=tactile_expert_config.depth,
                num_key_value_heads=tactile_expert_config.num_kv_heads,
                vocab_size=257152,
                hidden_activation="gelu_pytorch_tanh",
                dtype="float32",
                use_adarms=tactile_use_adarms,
                adarms_cond_dim=tactile_expert_config.width if tactile_use_adarms else None,
            )
            self.tactile_expert = PiGemmaForCausalLM(config=tactile_expert_config_hf)
            self.tactile_expert.model.embed_tokens = None

        # All experts must share depth (per-layer joint attention is structural).
        depths = [
            self.paligemma.config.text_config.num_hidden_layers,
            self.gemma_expert.config.num_hidden_layers,
        ]
        if self.has_tactile:
            depths.append(self.tactile_expert.config.num_hidden_layers)
        if len(set(depths)) != 1:
            raise ValueError(f"All experts must share num_hidden_layers; got {depths}")

        self.to_bfloat16_for_selected_params(precision)
        self._set_requires_grad()

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            "vision_tower",
            "multi_modal_projector",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def _set_requires_grad(self):
        if self.freeze_vision_encoder:
            self.paligemma.model.vision_tower.eval()
            for param in self.paligemma.model.vision_tower.parameters():
                param.requires_grad = False
        if self.train_expert_only:
            self.paligemma.eval()
            for param in self.paligemma.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision_encoder:
            self.paligemma.model.vision_tower.eval()
        if self.train_expert_only:
            self.paligemma.eval()

    def embed_image(self, image: torch.Tensor):
        out_dtype = image.dtype
        if image.dtype != torch.float32:
            image = image.to(torch.float32)
        image_outputs = self.paligemma.model.get_image_features(image)
        features = image_outputs.pooler_output * self.paligemma.config.text_config.hidden_size**0.5
        if features.dtype != out_dtype:
            features = features.to(out_dtype)
        return features

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.model.language_model.embed_tokens(tokens)

    def _models_list(self):
        """Order: VLM, [tactile,] action. Stable across forward calls."""
        out = [self.paligemma.model.language_model]
        if self.has_tactile:
            out.append(self.tactile_expert.model)
        out.append(self.gemma_expert.model)
        return out

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: list[torch.FloatTensor | None] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor | None] | None = None,
    ):
        n_experts = self.n_experts
        if inputs_embeds is None or len(inputs_embeds) != n_experts:
            raise ValueError(
                f"inputs_embeds must be a list of length {n_experts}; "
                f"got {None if inputs_embeds is None else len(inputs_embeds)}"
            )
        if adarms_cond is None:
            adarms_cond = [None] * n_experts
        if len(adarms_cond) != n_experts:
            raise ValueError(
                f"adarms_cond must have length {n_experts}; got {len(adarms_cond)}"
            )

        # Pad outputs list so callers can always index by expert order.
        empty_outputs: list[torch.Tensor | None] = [None] * n_experts

        # Fast path 1: VLM-only prefix encoding (build prefix cache via the
        # native HF forward). Used by both 2-expert and 3-expert variants.
        if inputs_embeds[0] is not None and all(e is None for e in inputs_embeds[1:]):
            prefix_output = self.paligemma.model.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0],
            )
            outs = list(empty_outputs)
            outs[0] = prefix_output.last_hidden_state
            return outs, prefix_output.past_key_values

        # Fast path 2: action-expert-only cached denoising.
        if inputs_embeds[-1] is not None and all(e is None for e in inputs_embeds[:-1]):
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[-1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[-1],
            )
            outs = list(empty_outputs)
            outs[-1] = suffix_output.last_hidden_state
            return outs, None

        # Joint path: every segment is non-None.
        if any(e is None for e in inputs_embeds):
            raise ValueError(
                "Joint forward requires all inputs_embeds entries to be non-None. "
                "Use fast paths for prefix-only / cached-denoise calls."
            )

        models = self._models_list()
        num_layers = self.paligemma.config.text_config.num_hidden_layers

        cache = None
        prefix_len_for_cache: int | None = None
        if use_cache:
            cache = DynamicCache()
            # Cache K/V of every segment EXCEPT the last (action) one.
            prefix_len_for_cache = sum(e.shape[1] for e in inputs_embeds[:-1])

        use_gradient_checkpointing = (
            hasattr(self.gemma_expert.model, "gradient_checkpointing")
            and self.gemma_expert.model.gradient_checkpointing
            and self.training
        ) or (hasattr(self, "gradient_checkpointing") and self.gradient_checkpointing and self.training)

        for layer_idx in range(num_layers):
            if use_gradient_checkpointing:
                inputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_layer_complete,
                    layer_idx,
                    inputs_embeds,
                    attention_mask,
                    position_ids,
                    adarms_cond,
                    models,
                    cache,
                    prefix_len_for_cache,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                inputs_embeds = compute_layer_complete(
                    layer_idx,
                    inputs_embeds,
                    attention_mask,
                    position_ids,
                    adarms_cond,
                    models,
                    past_key_values=cache,
                    prefix_len_for_cache=prefix_len_for_cache,
                )

        def compute_final_norms(inputs_embeds, adarms_cond):
            outputs_embeds = []
            for i, hidden_states in enumerate(inputs_embeds):
                out_emb, _ = layernorm_forward(models[i].norm, hidden_states, adarms_cond[i])
                outputs_embeds.append(out_emb)
            return outputs_embeds

        if use_gradient_checkpointing:
            outputs_embeds = torch.utils.checkpoint.checkpoint(
                compute_final_norms,
                inputs_embeds,
                adarms_cond,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            outputs_embeds = compute_final_norms(inputs_embeds, adarms_cond)

        return outputs_embeds, cache
