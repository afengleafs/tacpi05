"""Per-task stratified 90/10 train/val split for the vtds LeRobotDataset.

Reads <dataset_root>/meta/episodes/chunk-000/file-000.parquet to obtain the
(episode_index, task) pairs, shuffles within each task using a seeded RNG, then
takes the trailing val_frac slice of each task's shuffled list as the val set.

The chosen split is cached to <dataset_root>/.split_cache/seed_{seed}_val_{val_frac}.json
so that train_vtds.py and infer.py always agree on which episodes are val
(even across machines, as long as the seed matches).
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def _episodes_parquet(dataset_root: Path) -> Path:
    candidates = sorted((dataset_root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            f"No episodes parquet under {dataset_root / 'meta' / 'episodes'}"
        )
    return candidates[0]


def _load_episode_tasks(parquet_path: Path) -> list[tuple[int, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["episode_index", "tasks"])
    episode_indices = table.column("episode_index").to_pylist()
    task_lists = table.column("tasks").to_pylist()
    out: list[tuple[int, str]] = []
    for idx, tasks in zip(episode_indices, task_lists):
        if not tasks:
            raise ValueError(f"episode {idx} has empty task list")
        out.append((int(idx), str(tasks[0])))
    return out


def split_episodes(
    dataset_root: Path,
    val_frac: float = 0.1,
    seed: int = 1000,
) -> tuple[list[int], list[int]]:
    """Return (train_eps, val_eps), each sorted ascending.

    Stratifies by the first task of each episode so val carries every task.
    Deterministic given (dataset_root, val_frac, seed). On first call writes
    a JSON cache at <dataset_root>/.split_cache/seed_{seed}_val_{val_frac}.json;
    subsequent calls with the same args load from cache.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1); got {val_frac}")

    cache_dir = dataset_root / ".split_cache"
    cache_path = cache_dir / f"seed_{seed}_val_{val_frac}.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        return sorted(data["train"]), sorted(data["val"])

    parquet_path = _episodes_parquet(dataset_root)
    pairs = _load_episode_tasks(parquet_path)

    per_task: dict[str, list[int]] = {}
    for idx, task in pairs:
        per_task.setdefault(task, []).append(idx)

    rng = random.Random(seed)
    train_eps: list[int] = []
    val_eps: list[int] = []
    for task in sorted(per_task):
        eps = sorted(per_task[task])
        rng.shuffle(eps)
        n_val = max(1, round(len(eps) * val_frac))
        val_eps.extend(eps[:n_val])
        train_eps.extend(eps[n_val:])

    train_eps = sorted(train_eps)
    val_eps = sorted(val_eps)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"train": train_eps, "val": val_eps}, indent=2))

    return train_eps, val_eps
