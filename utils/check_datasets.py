from __future__ import annotations

import json
import traceback
from pathlib import Path

import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = [
    PROJECT_ROOT / "merged_Flip_the_shoe_tongue_over",
    PROJECT_ROOT / "merged_insert_tube",
    PROJECT_ROOT / "usb",
]


def _section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def _check_files(root: Path) -> dict:
    info = json.loads((root / "meta" / "info.json").read_text())
    report = {
        "declared_episodes": info["total_episodes"],
        "declared_frames": info["total_frames"],
        "fps": info["fps"],
        "video_keys": [],
        "parquet_files": [],
        "video_files": {},
        "stats_features": [],
        "stats_missing_quantiles": [],
    }

    for name, feat in info["features"].items():
        if feat.get("dtype") in ("video", "image"):
            report["video_keys"].append(name)

    pqs = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    report["parquet_files"] = [str(p.relative_to(root)) for p in pqs]

    rows_total = 0
    for p in pqs:
        try:
            md = pq.read_metadata(p)
            rows_total += md.num_rows
        except Exception as exc:
            report.setdefault("parquet_errors", []).append(f"{p.name}: {exc}")
    report["parquet_rows_total"] = rows_total

    for vk in report["video_keys"]:
        vids = sorted((root / "videos" / vk).glob("chunk-*/file-*.mp4"))
        report["video_files"][vk] = len(vids)
        zero_sized = [v for v in vids if v.stat().st_size == 0]
        if zero_sized:
            report.setdefault("video_zero_sized", []).append(
                f"{vk}: {[v.name for v in zero_sized]}"
            )

    stats = json.loads((root / "meta" / "stats.json").read_text())
    report["stats_features"] = sorted(stats.keys())
    for f, s in stats.items():
        if not isinstance(s, dict):
            continue
        if "q01" not in s or "q99" not in s:
            report["stats_missing_quantiles"].append(f)

    return report


def _check_metadata(root: Path) -> LeRobotDatasetMetadata | None:
    try:
        meta = LeRobotDatasetMetadata(repo_id=root.name, root=root)
        print(f"[OK] LeRobotDatasetMetadata: episodes={meta.total_episodes} frames={meta.total_frames}")
        return meta
    except Exception:
        print("[FAIL] LeRobotDatasetMetadata:")
        traceback.print_exc()
        return None


def _check_dataset(root: Path) -> None:
    try:
        ds = LeRobotDataset(repo_id=root.name, root=root, video_backend="pyav")
        print(f"[OK] LeRobotDataset built: len={len(ds)}")
    except Exception:
        print("[FAIL] LeRobotDataset constructor:")
        traceback.print_exc()
        return

    for idx in (0, len(ds) // 2, len(ds) - 1):
        try:
            sample = ds[idx]
            shapes = {k: tuple(v.shape) for k, v in sample.items() if hasattr(v, "shape")}
            print(f"[OK] ds[{idx}] keys={len(sample)} sample shapes={shapes}")
        except Exception:
            print(f"[FAIL] ds[{idx}]:")
            traceback.print_exc()


def main() -> None:
    for root in DATASETS:
        _section(f"Dataset: {root}")
        if not root.exists():
            print("[FAIL] path does not exist")
            continue

        file_report = _check_files(root)
        print("File-level report:")
        print(json.dumps(file_report, indent=2, ensure_ascii=False))
        if file_report["parquet_rows_total"] != file_report["declared_frames"]:
            print(
                f"[WARN] parquet rows {file_report['parquet_rows_total']} != "
                f"info.total_frames {file_report['declared_frames']}"
            )

        meta = _check_metadata(root)
        if meta is None:
            continue

        _check_dataset(root)


if __name__ == "__main__":
    main()
