import builtins
from collections import deque
from pathlib import Path
from typing import Unpack

import torch
from torch import Tensor

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy, T
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
)

from model.flow_matching_tac import ActionSelectKwargs, PI05TacPytorch
from model.state_dict_remap import load_pretrained_weights
from model.utils import pad_vector, resize_with_pad_torch

from .configuration_pi05_tac import PI05TacConfig


class PI05TacPolicy(PreTrainedPolicy):

    config_class = PI05TacConfig
    name = "pi05_tac"

    def __init__(self, config: PI05TacConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.init_rtc_processor()
        self.model = PI05TacPytorch(config, rtc_processor=self.rtc_processor)

        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        self.model.to(config.device)

        self.reset()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T],
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = True,
        **kwargs,
    ) -> T:
        if pretrained_name_or_path is None:
            raise ValueError("pretrained_name_or_path is required")
        if config is None:
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=pretrained_name_or_path,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
                **kwargs,
            )
        model = cls(config, **kwargs)
        return load_pretrained_weights(
            model,
            pretrained_name_or_path,
            strict=strict,
            cache_dir=cache_dir,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            revision=revision,
            local_files_only=local_files_only,
        )

    def get_optim_params(self) -> dict:
        return self.parameters()

    def reset(self):
        self._action_queue = deque(maxlen=self.config.n_action_steps)
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}

    def init_rtc_processor(self):
        self.rtc_processor = None
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)
            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def _preprocess_images(self, batch: dict[str, Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        images, img_masks = [], []
        device = next(self.parameters()).device

        present = [k for k in self.config.image_features if k in batch]
        missing = [k for k in self.config.image_features if k not in batch]
        if not present:
            raise ValueError(
                f"All image features missing. (batch={list(batch.keys())}; "
                f"image_features={list(self.config.image_features.keys())})"
            )

        for key in present:
            img = batch[key]
            if img.device != device:
                img = img.to(device)
            if img.dtype != torch.float32:
                img = img.to(torch.float32)
            is_channels_first = img.shape[1] == 3
            if is_channels_first:
                img = img.permute(0, 2, 3, 1)
            if img.shape[1:3] != self.config.image_resolution:
                img = resize_with_pad_torch(img, *self.config.image_resolution)
            img = img * 2.0 - 1.0
            if is_channels_first:
                img = img.permute(0, 3, 1, 2)
            images.append(img)
            bsize = img.shape[0]
            img_masks.append(torch.ones(bsize, dtype=torch.bool, device=device))

        for _ in range(len(missing)):
            images.append(torch.ones_like(img) * -1)
            img_masks.append(torch.zeros_like(img_masks[-1]))

        return images, img_masks

    def _preprocess_tactile(
        self, batch: dict[str, Tensor], require_future: bool
    ) -> tuple[Tensor, Tensor | None]:
        """Stack per-sensor (B, 6, H, W) batch entries into (B, S, 6, H, W).

        Expected per sensor key K (string in cfg.tactile_in_keys):
          - ``K``           : current 6-channel stacked frame pair
          - ``K + ".future"``: t+Δ stacked pair (training only)

        Both entries must already be 6-channel concat-on-channel tensors. The
        actual two-frame stacking + bg-subtract should be done upstream (data
        processor or dataset). For the smoke test, synthetic tensors are fed
        directly.
        """
        device = next(self.parameters()).device
        keys = self.config.tactile_in_keys
        if not keys:
            raise ValueError(
                "config.tactile_in_keys is empty — no tactile inputs declared."
            )

        cur_list = []
        fut_list = []
        for k in keys:
            if k not in batch:
                raise KeyError(f"Missing tactile key '{k}' in batch.")
            cur_list.append(batch[k].to(device))
            if require_future:
                fk = f"{k}.future"
                if fk not in batch:
                    raise KeyError(
                        f"Missing future tactile key '{fk}' in batch (training requires it)."
                    )
                fut_list.append(batch[fk].to(device))

        cur = torch.stack(cur_list, dim=1)
        fut = torch.stack(fut_list, dim=1) if require_future else None
        return cur, fut

    def prepare_action(self, batch):
        return pad_vector(batch[ACTION], self.config.max_action_dim)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        assert not self._rtc_enabled(), (
            "RTC is not supported for select_action, use predict_action_chunk"
        )
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]
    ) -> Tensor:
        self.eval()
        images, img_masks = self._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        tac_cur, _ = self._preprocess_tactile(batch, require_future=False)

        actions = self.model.sample_actions(
            images, img_masks, tokens, masks, tac_cur, **kwargs
        )
        original_action_dim = self.config.output_features[ACTION].shape[0]
        return actions[:, :, :original_action_dim]

    def forward(
        self, batch: dict[str, Tensor], reduction: str = "mean"
    ) -> tuple[Tensor, dict]:
        images, img_masks = self._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.prepare_action(batch)
        tac_cur, tac_fut = self._preprocess_tactile(batch, require_future=True)

        losses_per_dim, aux = self.model.forward(
            images, img_masks, tokens, masks, actions, tac_cur, tac_fut
        )

        original_action_dim = self.config.output_features[ACTION].shape[0]
        losses_per_dim = losses_per_dim[:, :, :original_action_dim]

        tactile_loss = aux["tactile_loss"]
        loss_dict = {
            "loss_per_dim": losses_per_dim.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
            "tactile_loss": tactile_loss.detach().item(),
        }

        if reduction == "none":
            per_sample_action = losses_per_dim.mean(dim=(1, 2))
            per_sample_total = per_sample_action + self.config.tactile_loss_weight * tactile_loss
            loss_dict["action_loss"] = per_sample_action.mean().item()
            loss_dict["loss"] = per_sample_total.mean().item()
            return per_sample_total, loss_dict

        action_loss = losses_per_dim.mean()
        total_loss = action_loss + self.config.tactile_loss_weight * tactile_loss
        loss_dict["action_loss"] = action_loss.item()
        loss_dict["loss"] = total_loss.item()
        return total_loss, loss_dict

    def _get_default_peft_targets(self) -> dict[str, any]:
        common_projections = (
            "state_proj|action_in_proj|action_out_proj"
            "|action_time_mlp_in|action_time_mlp_out"
            "|tactile_in_proj|tactile_out_proj"
        )
        target_modules = (
            rf"(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj"
            rf"|.*\.tactile_expert\..*\.self_attn\.(q|v)_proj"
            rf"|model\.({common_projections}))"
        )
        return {"target_modules": target_modules, "modules_to_save": []}


__all__ = ["PI05TacPolicy"]
