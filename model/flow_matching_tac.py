"""PI₀.₅ flow-matching with a tactile expert inserted between VLM and action.

Mirrors model/flow_matching.py (PI05Pytorch) but with three joint-attention
segments — VLM (prefix-LM) ⊕ Tactile (prefix-LM, conditioned on Sparsh-MAE
features) ⊕ Action (suffix, flow-matching). The auxiliary tactile loss is MSE
between the tactile expert's projected outputs and the frozen Sparsh features
of the t+Δ tactile frames.

Backward compatibility: the original PI05Pytorch in model/flow_matching.py is
untouched; this file is sibling, not subclass.
"""

from __future__ import annotations

import copy
import logging
import math
from typing import TypedDict, Unpack

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.utils.constants import OPENPI_ATTENTION_MASK_VALUE

from policy.configuration_pi05_tac import PI05TacConfig
from sparsh import AttentivePool, SparshMAEEncoder

from .gemma_config import get_gemma_config
from .paligemma_expert import PaliGemmaWithExpertModel
from .utils import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    sample_beta,
)


class ActionSelectKwargs(TypedDict, total=False):
    inference_delay: int | None
    prev_chunk_left_over: Tensor | None
    execution_horizon: int | None


class PI05TacPytorch(nn.Module):
    """Three-expert PI₀.₅ with a tactile expert + Sparsh-MAE encoder."""

    def __init__(self, config: PI05TacConfig, rtc_processor: RTCProcessor | None = None):
        super().__init__()
        self.config = config
        self.rtc_processor = rtc_processor

        paligemma_config = get_gemma_config(config.paligemma_variant)
        action_expert_config = get_gemma_config(config.action_expert_variant)
        tactile_expert_config = get_gemma_config(config.tactile_expert_variant)

        if config.image_resolution[0] != config.image_resolution[1]:
            raise ValueError(
                f"PaliGemma expects square image resolution, invalid resolution: {config.image_resolution}"
            )

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            tactile_expert_config=tactile_expert_config,
            use_adarms=[False, config.tactile_use_adarms, True],
            precision=config.dtype,
            image_size=config.image_resolution[0],
            freeze_vision_encoder=config.freeze_vision_encoder,
            train_expert_only=config.train_expert_only,
        )

        self.action_in_proj = nn.Linear(config.max_action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, config.max_action_dim)

        self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
        self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        self.tactile_in_proj = nn.Linear(config.tactile_feat_dim, tactile_expert_config.width)
        self.tactile_out_proj = nn.Linear(tactile_expert_config.width, config.tactile_feat_dim)

        # Sparsh encoder is always fp32 — it's frozen and the precision loss
        # from a bf16 frozen pass is unwarranted.
        self.sparsh = SparshMAEEncoder(
            weights_path=config.sparsh_weights_path,
            freeze=config.freeze_sparsh,
            dtype=torch.float32,
        )

        # Per-sensor attentive pool: 196 patches → K summary tokens. Shared
        # weights across sensors; sensor identity is preserved by sequence
        # order + RoPE positions downstream.
        self.tactile_pool = AttentivePool(
            dim=config.tactile_feat_dim,
            num_queries=config.tactile_tokens_per_sensor,
            num_heads=config.tactile_pool_heads,
        )

        # Mirror PI05Pytorch: projection layers stay fp32 even in bf16 mode.
        # The PaliGemmaWithExpertModel (joint attention) is bf16; we cast
        # projection outputs to bf16 just before feeding them into joint attn.
        self.gradient_checkpointing_enabled = False

        if config.compile_model:
            torch.set_float32_matmul_precision("high")
            self.sample_actions = torch.compile(self.sample_actions, mode=config.compile_mode)
            self.forward = torch.compile(self.forward, mode=config.compile_mode)

    # ------------------------------------------------------------------ utils

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.model.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.model.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        if self.paligemma_with_expert.has_tactile:
            self.paligemma_with_expert.tactile_expert.model.gradient_checkpointing = True
        logging.info("Enabled gradient checkpointing for PI05TacPytorch model")

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.model.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.model.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        if self.paligemma_with_expert.has_tactile:
            self.paligemma_with_expert.tactile_expert.model.gradient_checkpointing = False
        logging.info("Disabled gradient checkpointing for PI05TacPytorch model")

    def _rtc_enabled(self):
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(
            self.config.time_sampling_beta_alpha, self.config.time_sampling_beta_beta, bsize, device
        )
        time = time_beta * self.config.time_sampling_scale + self.config.time_sampling_offset
        return time.to(dtype=torch.float32, device=device)

    # ---------------------------------------------------------------- embed

    def embed_prefix_vlm(
        self, images, img_masks, tokens, masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Image + language → VLM-segment embeddings, pad mask, att mask.

        Identical to PI05Pytorch.embed_prefix; renamed because the tactile
        variant has a second prefix segment handled in embed_tactile.
        """
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_mask in zip(images, img_masks, strict=True):
            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)
            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        def lang_embed_func(tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, tokens)
        embs.append(lang_emb)
        pad_masks.append(masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(pad_masks.shape[0], len(att_masks))

        return embs, pad_masks, att_masks

    def _run_sparsh(self, tactile_imgs: Tensor) -> Tensor:
        """Apply Sparsh + attentive pool to a (B, S, 6, H, W) batch.

        Returns (B, S * K, feat_dim) fp32 summary features, where K =
        ``config.tactile_tokens_per_sensor`` (post-pool count). The same pool
        weights apply per sensor; the future-target path calls this under
        ``torch.no_grad()`` so pool params only receive gradient from the
        current path.
        """
        if tactile_imgs.ndim != 5:
            raise ValueError(
                f"Expected tactile_imgs shape (B, S, 6, H, W), got {tuple(tactile_imgs.shape)}"
            )
        B, S, C, H, W = tactile_imgs.shape
        flat = tactile_imgs.reshape(B * S, C, H, W).to(torch.float32)
        feat = self.sparsh(flat)               # (B*S, 196, D)
        feat = self.tactile_pool(feat)          # (B*S, K, D)
        return feat.reshape(B, S * feat.shape[1], feat.shape[2])

    def embed_tactile(
        self, tactile_imgs: Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tactile images → tactile-segment embeddings, pad mask, att mask, raw feat.

        ``tactile_imgs``: (B, S, 6, 224, 224). The leading att_masks bit is set
        so that ``cumsum`` jumps by exactly 1 at the start of this segment,
        producing the prefix-LM-then-LM cumsum tier (see make_att_2d_masks).
        """
        feat = self._run_sparsh(tactile_imgs)  # fp32
        emb = self.tactile_in_proj(feat.to(self.tactile_in_proj.weight.dtype))

        B, N, _ = emb.shape
        pad = torch.ones(B, N, dtype=torch.bool, device=emb.device)
        att = torch.zeros(B, N, dtype=torch.bool, device=emb.device)
        att[:, 0] = True
        return emb, pad, att, feat

    def embed_suffix(self, noisy_actions, timestep):
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=self.config.min_period,
            max_period=self.config.max_period,
            device=timestep.device,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        def time_mlp_func(time_emb):
            x = self.time_mlp_in(time_emb)
            x = F.silu(x)
            x = self.time_mlp_out(x)
            return F.silu(x)

        adarms_cond = self._apply_checkpoint(time_mlp_func, time_emb)
        action_time_emb = action_emb

        bsize, action_time_dim = action_time_emb.shape[:2]
        pad_masks = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        att_masks_list = [1] + ([0] * (self.config.chunk_size - 1))
        att_masks = torch.tensor(att_masks_list, dtype=torch.bool, device=action_time_emb.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks_list))

        return action_time_emb, pad_masks, att_masks, adarms_cond

    # ---------------------------------------------------------------- forward

    def _maybe_cast_to_model_dtype(self, *tensors):
        target = self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
        out = []
        for t in tensors:
            if t is not None and t.dtype != target and t.is_floating_point():
                out.append(t.to(dtype=target))
            else:
                out.append(t)
        return out

    def forward(
        self,
        images, img_masks, tokens, masks, actions,
        tactile_current_imgs: Tensor, tactile_future_imgs: Tensor,
        noise=None, time=None,
    ) -> tuple[Tensor, dict]:
        """Training forward.

        Returns (action_loss_per_dim, {"tactile_loss": Tensor}). The policy
        wrapper aggregates the scalar total loss.
        """
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        vlm_emb, vlm_pad, vlm_att = self.embed_prefix_vlm(images, img_masks, tokens, masks)
        tac_emb, tac_pad, tac_att, _ = self.embed_tactile(tactile_current_imgs)
        suffix_emb, suffix_pad, suffix_att, adarms_cond = self.embed_suffix(x_t, time)

        vlm_emb, tac_emb, suffix_emb = self._maybe_cast_to_model_dtype(vlm_emb, tac_emb, suffix_emb)

        pad_masks = torch.cat([vlm_pad, tac_pad, suffix_pad], dim=1)
        att_masks = torch.cat([vlm_att, tac_att, suffix_att], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Auxiliary target: frozen Sparsh features at t + Δ, detached.
        with torch.no_grad():
            target_feat = self._run_sparsh(tactile_future_imgs).detach()

        def forward_func(vlm_emb, tac_emb, suffix_emb, att_2d_masks_4d, position_ids, adarms_cond):
            outs, _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[vlm_emb, tac_emb, suffix_emb],
                use_cache=False,
                adarms_cond=[None, None, adarms_cond],
            )
            return outs[1], outs[2]

        tac_out, suffix_out = self._apply_checkpoint(
            forward_func, vlm_emb, tac_emb, suffix_emb, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.chunk_size:].to(dtype=torch.float32)

        def action_out_proj_func(x):
            return self.action_out_proj(x)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
        action_loss_per_dim = F.mse_loss(u_t, v_t, reduction="none")

        def tactile_out_proj_func(x):
            return self.tactile_out_proj(x)

        tac_out = tac_out.to(dtype=torch.float32)
        pred_feat = self._apply_checkpoint(tactile_out_proj_func, tac_out)
        tactile_loss = F.mse_loss(pred_feat, target_feat.to(pred_feat.dtype))

        return action_loss_per_dim, {"tactile_loss": tactile_loss}

    # ---------------------------------------------------------------- inference

    @torch.no_grad()
    def sample_actions(
        self,
        images, img_masks, tokens, masks,
        tactile_current_imgs: Tensor,
        noise=None, num_steps=None,
        **kwargs: Unpack[ActionSelectKwargs],
    ) -> Tensor:
        if num_steps is None:
            num_steps = self.config.num_inference_steps

        bsize = tokens.shape[0]
        device = tokens.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        vlm_emb, vlm_pad, vlm_att = self.embed_prefix_vlm(images, img_masks, tokens, masks)
        tac_emb, tac_pad, tac_att, _ = self.embed_tactile(tactile_current_imgs)

        # Build prefix KV cache via the dummy-action joint forward path. The
        # action expert's K/V are produced but ignored (the cache only stores
        # the first vlm_len + tac_len positions).
        dummy_action = torch.zeros(
            bsize, self.config.chunk_size, self.config.max_action_dim,
            device=device, dtype=torch.float32,
        )
        dummy_time = torch.ones(bsize, dtype=torch.float32, device=device)
        suffix_emb, suffix_pad, suffix_att, dummy_adarms = self.embed_suffix(dummy_action, dummy_time)

        vlm_emb_c, tac_emb_c, suffix_emb_c = self._maybe_cast_to_model_dtype(
            vlm_emb, tac_emb, suffix_emb
        )

        pad_masks = torch.cat([vlm_pad, tac_pad, suffix_pad], dim=1)
        att_masks = torch.cat([vlm_att, tac_att, suffix_att], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        self.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        if self.paligemma_with_expert.has_tactile:
            self.paligemma_with_expert.tactile_expert.model.config._attn_implementation = "eager"

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[vlm_emb_c, tac_emb_c, suffix_emb_c],
            use_cache=True,
            adarms_cond=[None, None, dummy_adarms],
        )

        prefix_pad_masks = torch.cat([vlm_pad, tac_pad], dim=1)

        dt = -1.0 / num_steps
        x_t = noise
        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)

            def denoise_step_partial_call(input_x_t, current_timestep=time_tensor):
                return self.denoise_step(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    x_t=input_x_t,
                    timestep=current_timestep,
                )

            if self._rtc_enabled():
                inference_delay = kwargs.get("inference_delay")
                prev_chunk_left_over = kwargs.get("prev_chunk_left_over")
                execution_horizon = kwargs.get("execution_horizon")
                v_t = self.rtc_processor.denoise_step(
                    x_t=x_t,
                    prev_chunk_left_over=prev_chunk_left_over,
                    inference_delay=inference_delay,
                    time=time,
                    original_denoise_step_partial=denoise_step_partial_call,
                    execution_horizon=execution_horizon,
                )
            else:
                v_t = denoise_step_partial_call(x_t)

            x_t = x_t + dt * v_t

            if self.rtc_processor is not None and self.rtc_processor.is_debug_enabled():
                self.rtc_processor.track(time=time, x_t=x_t, v_t=v_t)

        return x_t

    def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep):
        suffix_emb, suffix_pad, suffix_att, adarms_cond = self.embed_suffix(x_t, timestep)
        (suffix_emb_c,) = self._maybe_cast_to_model_dtype(suffix_emb)

        suffix_len = suffix_pad.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad, suffix_att)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1

        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

        past_key_values = copy.deepcopy(past_key_values)
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, None, suffix_emb_c],
            use_cache=False,
            adarms_cond=[None, None, adarms_cond],
        )

        suffix_out = outputs_embeds[-1]
        suffix_out = suffix_out[:, -self.config.chunk_size:].to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)


__all__ = ["PI05TacPytorch", "ActionSelectKwargs"]
