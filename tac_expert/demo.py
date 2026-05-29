import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from tac_expert import TacExpertConfig, TacExpertModel


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = TacExpertConfig(variant="gemma_300m", dtype="float32")
    print("TacExpertConfig:")
    print(f"  variant      = {config.variant}")
    print(f"  width        = {config.width}")
    print(f"  depth        = {config.depth}")
    print(f"  mlp_dim      = {config.mlp_dim}")
    print(f"  num_heads    = {config.num_heads}")
    print(f"  num_kv_heads = {config.num_kv_heads}")
    print(f"  head_dim     = {config.head_dim}")
    print(f"  dtype        = {config.dtype}")

    model = TacExpertModel(config).to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nLoaded gemma_300m TacExpertModel on {device} with {num_params/1e6:.2f}M params")

    batch_size, seq_len = 1, 8
    inputs_embeds = torch.randn(batch_size, seq_len, config.width, device=device)

    with torch.no_grad():
        out = model(inputs_embeds=inputs_embeds)

    print(f"\nForward pass:")
    print(f"  input  shape = {tuple(inputs_embeds.shape)}")
    print(f"  output shape = {tuple(out.last_hidden_state.shape)}")
    print(f"  output dtype = {out.last_hidden_state.dtype}")


if __name__ == "__main__":
    main()
