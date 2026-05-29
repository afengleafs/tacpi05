from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn


# Keys that are legitimately absent from pi05_base checkpoints when the policy
# instantiates the tactile-extended variant. Reporting them as "missing" is
# noise — they're random-initialized on purpose.
_TACTILE_OK_MISSING_PREFIXES = (
    "paligemma_with_expert.tactile_expert.",
    "tactile_in_proj.",
    "tactile_out_proj.",
    "tactile_pool.",
    "sparsh.",
)


def _resolve_paligemma_with_expert(policy):
    """Return the PaliGemmaWithExpertModel container regardless of whether
    ``policy`` is the top-level PI05Policy/PI05TacPolicy wrapper or the inner
    PI05Pytorch/PI05TacPytorch module."""
    if hasattr(policy, "paligemma_with_expert"):
        return policy.paligemma_with_expert
    if hasattr(policy, "model") and hasattr(policy.model, "paligemma_with_expert"):
        return policy.model.paligemma_with_expert
    return None


def fix_pytorch_state_dict_keys(
    state_dict, policy
):
    fixed_state_dict = {}
    pwe = _resolve_paligemma_with_expert(policy)

    for key, value in state_dict.items():
        new_key = key

        # AdaRMS-shape mismatch: pi05_base may carry plain RMSNorm scalars for
        # both experts; with AdaRMS-on they live as (3 × width) tensors.
        m = re.match(
            r"paligemma_with_expert\.(gemma_expert|tactile_expert)\.model\.layers\.\d+\."
            r"(input_layernorm|post_attention_layernorm)\.weight",
            key,
        )
        if m:
            expert_name = m.group(1)
            expert = getattr(pwe, expert_name, None) if pwe is not None else None
            if expert is not None and getattr(expert.config, "use_adarms", False):
                logging.warning(f"Skipping layer norm key (adaRMS mismatch): {key}")
                continue

        m = re.match(
            r"paligemma_with_expert\.(gemma_expert|tactile_expert)\.model\.norm\.weight",
            key,
        )
        if m:
            expert_name = m.group(1)
            expert = getattr(pwe, expert_name, None) if pwe is not None else None
            if expert is not None and getattr(expert.config, "use_adarms", False):
                logging.warning(f"Skipping norm key (adaRMS mismatch): {key}")
                continue

        if key.startswith("action_time_mlp_in."):
            new_key = key.replace("action_time_mlp_in.", "time_mlp_in.")
        elif key.startswith("action_time_mlp_out."):
            new_key = key.replace("action_time_mlp_out.", "time_mlp_out.")
        if key.startswith("state_proj."):
            logging.warning(f"Skipping state_proj key in pi05 mode: {key}")
            continue

        if "patch_embedding" in key:
            logging.warning(f"Vision embedding key might need handling: {key}")

        if (
            key == "model.paligemma_with_expert.paligemma.lm_head.weight"
            or key == "paligemma_with_expert.paligemma.lm_head.weight"
        ):
            fixed_state_dict[
                "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
            ] = value.clone()

        fixed_state_dict[new_key] = value

    return fixed_state_dict


def _resolve_safetensors(pretrained_name_or_path: str | Path, kwargs: dict):
    from safetensors.torch import load_file
    from transformers.utils import cached_file

    resolved_file = cached_file(
        pretrained_name_or_path,
        "model.safetensors",
        cache_dir=kwargs.get("cache_dir"),
        force_download=kwargs.get("force_download", False),
        resume_download=kwargs.get("resume_download"),
        proxies=kwargs.get("proxies"),
        token=kwargs.get("token"),
        revision=kwargs.get("revision"),
        local_files_only=kwargs.get("local_files_only", False),
    )
    return load_file(resolved_file)


def _split_tactile_expected_missing(missing_keys: list[str]) -> tuple[list[str], list[str]]:
    """Bucket missing keys into (truly_missing, tactile_expected_missing).

    Keys are compared after stripping an optional leading ``model.`` so that
    both ``model.paligemma_with_expert.tactile_expert.*`` and the un-prefixed
    form fall through.
    """
    expected: list[str] = []
    truly: list[str] = []
    for k in missing_keys:
        stripped = k[len("model.") :] if k.startswith("model.") else k
        if any(stripped.startswith(p) for p in _TACTILE_OK_MISSING_PREFIXES):
            expected.append(k)
        else:
            truly.append(k)
    return truly, expected


def load_pretrained_weights(
    policy: "nn.Module",
    pretrained_name_or_path: str | Path,
    strict: bool = True,
    **kwargs,
) -> "nn.Module":
    try:
        print(f"Loading model from: {pretrained_name_or_path}")
        try:
            original_state_dict = _resolve_safetensors(pretrained_name_or_path, kwargs)
            print("✓ Loaded state dict from model.safetensors")
        except Exception as e:
            print(f"Could not load state dict from remote files: {e}")
            print("Returning model without loading pretrained weights")
            return policy

        fixed_state_dict = fix_pytorch_state_dict_keys(original_state_dict, policy)

        remapped_state_dict = {}
        remap_count = 0

        for key, value in fixed_state_dict.items():
            if not key.startswith("model."):
                new_key = f"model.{key}"
                remapped_state_dict[new_key] = value
                remap_count += 1
            else:
                remapped_state_dict[key] = value

        if remap_count > 0:
            print(f"Remapped {remap_count} state dict keys")

        missing_keys, unexpected_keys = policy.load_state_dict(remapped_state_dict, strict=strict)

        truly_missing, tactile_expected = _split_tactile_expected_missing(missing_keys)
        _report_keys("Missing keys (truly)", truly_missing)
        _report_keys("Missing keys (tactile, expected)", tactile_expected)
        _report_keys("Unexpected keys when loading state dict", unexpected_keys)

        if not truly_missing and not unexpected_keys:
            print("All non-tactile keys loaded successfully!")

    except Exception as e:
        print(f"Warning: Could not load state dict: {e}")

    return policy


def _report_keys(label: str, keys: list[str]) -> None:
    if not keys:
        return
    print(f"{label}: {len(keys)} keys")
    head = keys[:5]
    for key in head:
        print(f"  - {key}")
    if len(keys) > 5:
        print(f"  ... and {len(keys) - 5} more")
