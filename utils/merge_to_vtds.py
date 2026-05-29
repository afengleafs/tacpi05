import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset
from lerobot.datasets import aggregate as _aggregate
from lerobot.datasets.dataset_tools import merge_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    PROJECT_ROOT / "merged_Flip_the_shoe_tongue_over",
    PROJECT_ROOT / "merged_insert_tube",
    PROJECT_ROOT / "usb",
]
OUTPUT_REPO_ID = "vtds"
OUTPUT_DIR = PROJECT_ROOT / "vtds"


_orig_append_or_create_parquet_file = _aggregate.append_or_create_parquet_file


def _df_to_table_preserving_src_schema(df: pd.DataFrame, src_path: Path) -> pa.Table:
    src_table = pq.read_table(src_path)
    if src_table.num_rows != len(df):
        raise ValueError(
            f"Row count mismatch: src {src_table.num_rows} != df {len(df)} for {src_path}"
        )
    columns = []
    for field in src_table.schema:
        name = field.name
        if name in df.columns:
            try:
                arr = pa.array(df[name].to_numpy(), type=field.type)
            except (pa.lib.ArrowTypeError, pa.lib.ArrowInvalid, pa.lib.ArrowNotImplementedError):
                arr = src_table.column(name)
        else:
            arr = src_table.column(name)
        columns.append(arr)
    return pa.Table.from_arrays(columns, schema=src_table.schema)


def patched_append_or_create_parquet_file(
    df,
    src_path,
    idx,
    max_mb,
    chunk_size,
    default_path,
    contains_images=False,
    aggr_root=None,
    hf_features=None,
):
    if contains_images:
        return _orig_append_or_create_parquet_file(
            df,
            src_path,
            idx,
            max_mb,
            chunk_size,
            default_path,
            contains_images=contains_images,
            aggr_root=aggr_root,
            hf_features=hf_features,
        )

    dst_chunk, dst_file = idx["chunk"], idx["file"]
    dst_path = aggr_root / default_path.format(chunk_index=dst_chunk, file_index=dst_file)

    if not dst_path.exists():
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        table = _df_to_table_preserving_src_schema(df, src_path)
        pq.write_table(table, dst_path)
        return idx, (dst_chunk, dst_file)

    src_size = _aggregate.get_parquet_file_size_in_mb(src_path)
    dst_size = _aggregate.get_parquet_file_size_in_mb(dst_path)

    if dst_size + src_size >= max_mb:
        idx["chunk"], idx["file"] = _aggregate.update_chunk_file_indices(
            idx["chunk"], idx["file"], chunk_size
        )
        dst_chunk, dst_file = idx["chunk"], idx["file"]
        new_path = aggr_root / default_path.format(chunk_index=dst_chunk, file_index=dst_file)
        new_path.parent.mkdir(parents=True, exist_ok=True)
        table = _df_to_table_preserving_src_schema(df, src_path)
        pq.write_table(table, new_path)
        return idx, (dst_chunk, dst_file)

    existing_table = pq.read_table(dst_path)
    new_table = _df_to_table_preserving_src_schema(df, src_path)
    combined = pa.concat_tables([existing_table, new_table])
    pq.write_table(combined, dst_path)
    return idx, (dst_chunk, dst_file)


_aggregate.append_or_create_parquet_file = patched_append_or_create_parquet_file


def _load(root: Path) -> LeRobotDataset:
    return LeRobotDataset(repo_id=root.name, root=root, video_backend="pyav")


def main() -> None:
    datasets = [_load(p) for p in SOURCES]
    for ds in datasets:
        print(f"[load] {ds.repo_id}: episodes={ds.num_episodes} frames={ds.num_frames}")

    if OUTPUT_DIR.exists():
        print(f"[clean] removing existing {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    merged = merge_datasets(
        datasets=datasets,
        output_repo_id=OUTPUT_REPO_ID,
        output_dir=OUTPUT_DIR,
    )
    print(
        f"[done] merged into {OUTPUT_DIR} -> episodes={merged.num_episodes} "
        f"frames={merged.num_frames}"
    )


if __name__ == "__main__":
    main()
