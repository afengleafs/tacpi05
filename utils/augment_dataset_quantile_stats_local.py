"""Add q01/q99 statistics to the local LIBERO-10 LeRobot dataset.

The PI05 processor uses ``NormalizationMode.QUANTILES`` for state and action
features, so ``meta/stats.json`` must contain ``q01`` and ``q99`` entries.
This local script computes those values directly from the dataset parquet files
without decoding videos.

Usage:
    python utils/augment_dataset_quantile_stats_local.py
    python utils/augment_dataset_quantile_stats_local.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm


DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "data" / "lerobot" / "libero_10"
DEFAULT_FEATURES = ("observation.state", "action")
QUANTILES = {"q01": 0.01, "q99": 0.99}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")


def _parquet_files(dataset_root: Path) -> list[Path]:
    files = sorted((dataset_root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")
    return files


def _feature_width(info: dict, feature: str) -> int:
    try:
        shape = info["features"][feature]["shape"]
    except KeyError as exc:
        raise KeyError(f"Feature {feature!r} is missing from meta/info.json") from exc
    if len(shape) != 1:
        raise ValueError(f"Feature {feature!r} must be a 1D numeric vector, got shape={shape}")
    return int(shape[0])


def _column_to_2d_array(table: pq.Table, feature: str, width: int) -> np.ndarray:
    values = table[feature].combine_chunks().to_pylist()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"Feature {feature!r} expected shape (*, {width}), got {array.shape}")
    return array


def compute_feature_quantiles(dataset_root: Path, features: tuple[str, ...]) -> dict[str, dict[str, list[float]]]:
    info = _read_json(dataset_root / "meta" / "info.json")
    files = _parquet_files(dataset_root)
    widths = {feature: _feature_width(info, feature) for feature in features}
    collected = {feature: [] for feature in features}

    logging.info("Scanning %s parquet files under %s", len(files), dataset_root)
    for path in tqdm(files, desc="Reading parquet files"):
        table = pq.read_table(path, columns=list(features))
        for feature in features:
            collected[feature].append(_column_to_2d_array(table, feature, widths[feature]))

    quantile_stats: dict[str, dict[str, list[float]]] = {}
    for feature, chunks in collected.items():
        data = np.concatenate(chunks, axis=0)
        quantile_stats[feature] = {
            name: np.quantile(data, q, axis=0).astype(float).tolist() for name, q in QUANTILES.items()
        }
        logging.info("Computed %s quantiles from %s rows", feature, data.shape[0])

    return quantile_stats


def augment_stats_json(dataset_root: Path, features: tuple[str, ...], overwrite: bool) -> None:
    stats_path = dataset_root / "meta" / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing stats file: {stats_path}")

    stats = _read_json(stats_path)
    missing_features = [feature for feature in features if feature not in stats]
    if missing_features:
        raise KeyError(f"Features missing from stats.json: {missing_features}")

    if not overwrite:
        pending = [
            feature
            for feature in features
            if "q01" not in stats[feature] or "q99" not in stats[feature]
        ]
        if not pending:
            logging.info("stats.json already contains q01/q99 for %s", ", ".join(features))
            return
        features = tuple(pending)

    quantile_stats = compute_feature_quantiles(dataset_root, features)
    for feature, values in quantile_stats.items():
        stats[feature].update(values)

    _write_json(stats_path, stats)
    logging.info("Updated %s with q01/q99 for %s", stats_path, ", ".join(quantile_stats))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"LeRobot dataset root. Default: {DEFAULT_DATASET_ROOT}",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=list(DEFAULT_FEATURES),
        help="1D numeric features to augment. Default: observation.state action",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute q01/q99 even when they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    augment_stats_json(args.root.expanduser().resolve(), tuple(args.features), args.overwrite)


if __name__ == "__main__":
    main()
