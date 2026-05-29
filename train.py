from pathlib import Path
import os
from utils.env import load_local_env


load_local_env(Path(__file__).with_name(".env"))
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import dataset_to_policy_features

from policy.processor_pi05 import make_pi05_pre_post_processors as make_pre_post_processors
from policy.configuration_pi05 import PI05Config
from policy.modeling_pi05 import PI05Policy




PROJECT_ROOT = Path(__file__).resolve().parent

output_directory = Path("outputs/train/pi05")
output_directory.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda")

training_steps = 5
log_freq = 1

dataset_root = PROJECT_ROOT / "data" / "lerobot" / "libero_10"
dataset_metadata = LeRobotDatasetMetadata("lerobot/libero_10", root=dataset_root)

print(dataset_metadata)

features = dataset_to_policy_features(dataset_metadata.features)
output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
input_features = {key: ft for key, ft in features.items() if key not in output_features}

print(output_features)

print(input_features)

cfg = PI05Config(
    device=device,
    input_features=input_features, 
    output_features=output_features,
    push_to_hub=False)


pi05_policy = PI05Policy(cfg)

print(pi05_policy)

preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_metadata.stats)

delta_timestamps: dict[str, list[float]] = {}

print(cfg.input_features)

for key in cfg.input_features:
        if key.startswith("observation."):
            delta_timestamps[key] = [0.0]

for key in cfg.output_features:         
        if key.startswith("action"):
            delta_timestamps[key] = [i / dataset_metadata.fps for i in cfg.action_delta_indices]

dataset = LeRobotDataset(
        "lerobot/libero_10",
        root=dataset_root,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )

dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

batch = next(iter(dataloader))

pi05_policy.train()

loss, loss_dict = pi05_policy.forward(preprocessor(batch))


print(loss, loss_dict)

