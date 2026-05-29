# TACPI05

TACPI05 extends the LeRobot PI05 / pi0.5 policy with tactile perception. The base PI05 model predicts action chunks from images, language, and robot state using a PaliGemma vision-language prefix and a Gemma action expert trained with flow matching. This repository adds a tactile expert between the VLM prefix and action suffix, using Sparsh-MAE features as tactile tokens and as an auxiliary prediction target.

## Project Layout

```text
.
├── model/
│   ├── flow_matching_tac.py    # PI05TacPytorch tactile extension
│   ├── paligemma_expert.py     # Joint-attention container for VLM + experts
│   └── state_dict_remap.py     # Weight loading/remapping for pi05 checkpoints
├── policy/
│   ├── configuration_pi05_tac.py
│   └── modeling_pi05_tac.py
├── sparsh/
│   ├── encoder.py              # Importable Sparsh-MAE encoder
│   └── weights/                # Local Sparsh checkpoints, ignored by git
├── scripts/
│   └── train_vtds.sh           # Main training entrypoint
├── train_vtds.py               # End-to-end PI05Tac training loop
├── checkpoint/                 # Local PI05 base checkpoint, ignored by git
└── vtds/                       # Local LeRobot-format dataset, ignored by git
```

## Environment Setup With uv

This project uses a local virtual environment at `.venv/`. The checked-in `requirements.txt` is a frozen copy of the working environment.

```bash
cd /data/feng/tacpi05

uv venv --python 3.14.5 --prompt tacpi05 .venv

UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
uv pip install --python .venv/bin/python --no-deps -r requirements.txt
```

`--no-deps` is intentional for reproducing the current environment exactly. The frozen environment contains `swanlab==0.7.19` and `rich==15.0.0`, which a dependency resolver may otherwise reject even though the existing environment works.

Activate the environment when working interactively:

```bash
source .venv/bin/activate
```

## Download Model Weights

The large checkpoints are ignored by git. Download them into the exact local paths expected by the code.

### PI05 Base Checkpoint

`train_vtds.py` loads the PI05 base checkpoint from `checkpoint/`, specifically:

```text
/data/feng/tacpi05/checkpoint/model.safetensors
```

Download `config.json` and `model.safetensors` from `lerobot/pi05_base`:

```bash
cd /data/feng/tacpi05
mkdir -p checkpoint

.venv/bin/hf download lerobot/pi05_base \
  config.json model.safetensors \
  --local-dir checkpoint
```

### Sparsh-MAE Tactile Checkpoint

`PI05TacConfig.sparsh_weights_path` defaults to:

```text
sparsh/weights/mae_vitbase.safetensors
```

which resolves to:

```text
/data/feng/tacpi05/sparsh/weights/mae_vitbase.safetensors
```

Download it from `facebook/sparsh-mae-base`:

```bash
cd /data/feng/tacpi05
mkdir -p sparsh/weights

.venv/bin/hf download facebook/sparsh-mae-base \
  mae_vitbase.safetensors \
  --local-dir sparsh/weights
```

Optional: if Hugging Face access is slow, set an endpoint before downloading:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## Main Training Entrypoint

Use `scripts/train_vtds.sh` as the primary launch script:

```bash
cd /data/feng/tacpi05
./scripts/train_vtds.sh
```

The script:

- changes into the project root;
- uses `.venv/bin/python` by default;
- writes logs under `outputs/pi05_tac_vtds/logs`;
- saves checkpoints under `outputs/pi05_tac_vtds`;
- launches `train_vtds.py` with the lerobot-aligned PI05Tac defaults.

Override any training flag from the command line:

```bash
./scripts/train_vtds.sh --steps 1000 --batch-size 4
./scripts/train_vtds.sh --tactile-loss-weight 0.05
./scripts/train_vtds.sh --no-freeze-vlm
```

Default launch parameters include:

```text
steps=30000
batch_size=32
num_workers=4
peak_lr=2.5e-5
decay_lr=2.5e-6
warmup_steps=1000
decay_steps=30000
save_freq=5000
tactile_loss_weight=0.1
seed=1000
```

## PI05TacPytorch Architecture

`PI05TacPytorch` in `model/flow_matching_tac.py` keeps the PI05 flow-matching action head but inserts a tactile branch between the VLM prefix and action suffix:

```text
RGB images + language
        │
        ▼
PaliGemma VLM segment
        │
        ├──────────────┐
        ▼              │
Sparsh-MAE tactile encoder
        │
        ▼
AttentivePool tactile tokens
        │
        ▼
Gemma tactile expert segment
        │
        ▼
Gemma action expert segment
        │
        ▼
flow-matching action velocity
```

The important difference from base PI05 is the three-segment joint attention:

```text
VLM prefix  ⊕  tactile prefix  ⊕  action suffix
```

### Components

`PaliGemmaWithExpertModel`

- In base PI05, it contains two experts: VLM + action.
- In PI05Tac, it contains three experts: VLM + tactile + action.
- All experts must have the same number of layers because each layer performs joint attention across all active segments.

`SparshMAEEncoder`

- Loads `sparsh/weights/mae_vitbase.safetensors`.
- Takes tactile image pairs stacked as `(B, 6, 224, 224)`.
- Produces patch features shaped `(B, 196, 768)`.
- It is frozen by default.

`AttentivePool`

- Compresses Sparsh patch tokens from 196 tokens per sensor to `tactile_tokens_per_sensor`.
- The default is 32 tactile tokens per sensor.

Tactile projections

- `tactile_in_proj`: maps Sparsh feature dim 768 into the tactile Gemma expert width.
- `tactile_out_proj`: maps tactile expert outputs back to 768 for the auxiliary tactile loss.

Action projections

- `action_in_proj`: maps padded action vectors into the action expert width.
- `action_out_proj`: maps action expert outputs back to action dimensions.

Time conditioning

- `time_mlp_in/out` convert the sampled flow-matching timestep into the AdaRMS condition for the action expert.
- The tactile expert currently uses no AdaRMS by default (`tactile_use_adarms=False`).

### Training Forward Pass

`PI05TacPytorch.forward` receives:

- RGB image embeddings and language tokens;
- current tactile images;
- future tactile images at `t + tactile_prediction_delta`;
- action chunks.

The forward path is:

1. Sample noise and flow-matching time.
2. Mix clean actions and noise into `x_t`.
3. Embed RGB/language with the PaliGemma VLM segment.
4. Encode current tactile images with frozen Sparsh-MAE.
5. Pool tactile features and feed them into the tactile expert.
6. Embed noisy actions and timestep into the action expert.
7. Run joint attention over `[VLM, tactile, action]`.
8. Predict action velocity with `action_out_proj`.
9. Predict future tactile features with `tactile_out_proj`.

The returned losses are:

```text
action_loss = MSE(predicted_action_velocity, noise - action)
tactile_loss = MSE(predicted_future_tactile_feature, frozen_sparsh_future_feature)
total_loss = action_loss + tactile_loss_weight * tactile_loss
```

`tactile_loss_weight` defaults to `0.1` in the main training script.

### Inference Path

At inference time, PI05Tac:

1. Builds VLM embeddings from images and language.
2. Builds tactile prefix embeddings from current tactile images.
3. Runs one dummy joint forward pass to cache prefix K/V for `[VLM, tactile]`.
4. Iteratively denoises the action suffix for `num_inference_steps`.
5. Returns the sampled action chunk.

This mirrors PI05 action sampling, but the cached prefix includes tactile tokens in addition to the VLM tokens.

## Dataset Assumptions

The main training script expects a LeRobot-format dataset at:

```text
vtds/
```

Important keys are defined in `train_vtds.py`:

```text
RGB:
  observation.images.cam_top
  observation.images.cam_left

Tactile:
  observation.images.tactile.left_gripper_camera_1
  observation.images.tactile.left_gripper_camera_2

Action:
  action.left_tcp

State:
  observation.state.left_tcp
```

The training code expects quantile statistics (`q01`, `q99`) for state and action normalization.

## Useful Commands

Run the main training script:

```bash
./scripts/train_vtds.sh
```

Run a short smoke training:

```bash
./scripts/train_vtds.sh --steps 10 --batch-size 1 --num-workers 0 --no-swanlab
```

Evaluate a saved checkpoint:

```bash
.venv/bin/python infer.py \
  --checkpoint outputs/pi05_tac_vtds/step_010000 \
  --val-batches 50
```

## External References

- PI05 base checkpoint: https://huggingface.co/lerobot/pi05_base
- LeRobot PI05 implementation: https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/pi05
- Physical Intelligence PI05 paper/blog: https://www.physicalintelligence.company/download/pi05.pdf
- Sparsh-MAE checkpoint: https://huggingface.co/facebook/sparsh-mae-base
