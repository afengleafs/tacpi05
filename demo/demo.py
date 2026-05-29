from pathlib import Path
import os

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from lerobot.configs.types import FeatureType
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import dataset_to_policy_features

device = torch.device("cuda")

PROJECT_ROOT = Path(__file__).resolve().parent
dataset_root = PROJECT_ROOT / "vtds"
dataset_metadata = LeRobotDatasetMetadata("vt/vtds", root=dataset_root)

fps = dataset_metadata.fps

print(fps)

print(dataset_metadata)

TACTILE_PREDICTION_DELTA = 5
TAU = 1.0 / fps
DELTA = TACTILE_PREDICTION_DELTA / fps
TAC_TS = [-TAU, 0.0, DELTA - TAU, DELTA]

TACTILE_KEYS = [
    "observation.images.tactile.left_gripper_camera_1",
    "observation.images.tactile.left_gripper_camera_2",
]

delta_timestamps: dict[str, list[float]] = {
    "action.left_tcp": [0.0],
    "observation.state.left_tcp": [0.0],
    "observation.images.cam_top": [0.0],
    "observation.images.cam_left": [0.0],
    **{k: TAC_TS for k in TACTILE_KEYS},
}


dataset = LeRobotDataset(
        "vt/vtds",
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

print(batch["task"])

print("\n[raw shapes]")
for key in delta_timestamps:
    print(f"  {key}: {batch[key].shape}")


def pack_tactile_pair(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4, 3, H, W) -> (cur, fut) each (B, 6, 224, 224).

    Channels = [frame_{t-TAU} RGB, frame_t RGB] for cur,
               [frame_{t+DELTA-TAU} RGB, frame_{t+DELTA} RGB] for fut.
    """
    if t.ndim != 5 or t.shape[1] != 4 or t.shape[2] != 3:
        raise ValueError(f"Expected (B, 4, 3, H, W), got {tuple(t.shape)}")
    cur = torch.cat([t[:, 0], t[:, 1]], dim=1)
    fut = torch.cat([t[:, 2], t[:, 3]], dim=1)
    cur = F.interpolate(cur, size=(224, 224), mode="bilinear", align_corners=False)
    fut = F.interpolate(fut, size=(224, 224), mode="bilinear", align_corners=False)
    return cur, fut


for k in TACTILE_KEYS:
    cur, fut = pack_tactile_pair(batch[k])
    batch[k] = cur
    batch[f"{k}.future"] = fut

print("\n[after tactile packing]")
for k in TACTILE_KEYS:
    print(f"  {k}: {batch[k].shape}")
    print(f"  {k}.future: {batch[f'{k}.future'].shape}")

# output_dir = PROJECT_ROOT / "demo_img"
# output_dir.mkdir(parents=True, exist_ok=True)

# image_keys = [
#     "observation.images.cam_top",
#     "observation.images.cam_left",
#     "observation.images.tactile.left_gripper_camera_1",
#     "observation.images.tactile.left_gripper_camera_2",
# ]

# for image_key in image_keys:
#     image = batch[image_key]
#     print(image_key, image.shape)

#     output_name = image_key.removeprefix("observation.images.").replace(".", "_")
#     output_path = output_dir / f"{output_name}.png"
#     save_image(image[0].detach().cpu(), output_path)
#     print(f"Saved {image_key} to {output_path}")
