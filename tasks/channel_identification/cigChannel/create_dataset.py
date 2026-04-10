"""Create the processed cigChannel channels dataset.

Tutorial
--------
1. Put original files in the input folder:
   - data/original/cigChannel/Assorted_Channel_Seismic_300-349
   - data/original/cigChannel/Assorted_Channel_Seismic_350-399
   - data/original/cigChannel/Assorted_Channel_Labels_300-349
   - data/original/cigChannel/Assorted_Channel_Labels_350-399
2. Run create_dataset.py to generate train/val/test splits in the output folder.
3. Use plot_dataset.py to visualize generated samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

DEFAULT_STORED_FORMAT = ["X", "Y", "Z"]


def _default_stats(data: np.ndarray) -> dict[str, float | str | list[int]]:
    """Compute basic descriptive statistics for one array.

    Parameters
    ----------
    data : np.ndarray
        Input array used to summarize distribution and shape.

    Returns
    -------
    dict[str, float | str | list[int]]
        Dictionary containing min, max, mean, std, median, dtype, and shape.
    """
    return {
        "min": float(np.min(data)),
        "max": float(np.max(data)),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "median": float(np.median(data)),
        "dtype": str(data.dtype),
        "shape": list(data.shape),
    }


def get_statistics(data: np.ndarray, label: np.ndarray) -> dict[str, dict[str, object]]:
    """Compute split statistics for seismic samples and corresponding labels.

    Parameters
    ----------
    data : np.ndarray
        Seismic sample tensor.
    label : np.ndarray
        Label tensor aligned with ``data``.

    Returns
    -------
    dict[str, dict[str, object]]
        Dictionary with ``data`` and ``label`` entries containing scalar stats,
        shape, and label-frequency metadata.
    """
    print("Calculating statistics...", end=" ", flush=True)
    data_stats = _default_stats(data)
    label_stats = _default_stats(label)

    unique_labels = np.unique(label, return_counts=True)
    label_stats["num_labels"] = int(len(unique_labels[0]))
    label_stats["unique_labels"] = dict(
        zip(unique_labels[0].tolist(), unique_labels[1].tolist())
    )
    label_stats["unique_labels_percent"] = {
        k: float(v / np.prod(label.shape))
        for k, v in label_stats["unique_labels"].items()
    }
    print("Done.")
    return {"data": data_stats, "label": label_stats}


def load_data(data_path: Path, shape=(256, 256, 256), dtype=np.float32) -> np.ndarray:
    print(
        f"Loading .dat files from {data_path} with expected shape {shape}...",
        end=" ",
        flush=True,
    )
    data = {}
    for d_path in data_path.glob("*.dat"):
        d = np.fromfile(d_path, dtype=dtype).reshape(shape)
        data[d_path.stem] = d
    print("Done.")
    return data


def remap_labels(arr: np.ndarray) -> np.ndarray:
    return (arr != 0).astype(np.uint8)


def random_split(
    files: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    """Split files into train/validation/test subsets."""
    print("Performing random split...", end=" ", flush=True)
    files_temp, files_test = train_test_split(
        files, test_size=test_ratio, random_state=seed
    )
    val_size_adjusted = val_ratio / (1 - test_ratio)
    files_train, files_val = train_test_split(
        files_temp,
        test_size=val_size_adjusted,
        random_state=seed,
    )
    print(
        f"There are {len(files_train)} train, {len(files_val)} val, and {len(files_test)} test files."
    )
    print(f"Selected files (train): {sorted(files_train)}")
    print(f"Selected files (val): {sorted(files_val)}")
    print(f"Selected files (test): {sorted(files_test)}")
    print("Done.")
    return {"train": files_train, "val": files_val, "test": files_test}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset generation.

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Create processed cigChannels channel dataset"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        nargs="+",
        required=True,
        help="Directories containing seismic .dat files.",
    )
    parser.add_argument(
        "--label_dir",
        type=str,
        nargs="+",
        required=True,
        help="Directories containing label .dat files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where processed_data will be written.",
    )
    parser.add_argument(
        "--partition_method",
        type=str,
        choices=["random"],
        default="random",
        help="Partitioning strategy.",
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.1, help="Validation ratio."
    )
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Test ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    """Run the full cigChannel dataset creation workflow.

    Returns
    -------
    None
        Executes side effects (folder creation, file writing, and logs).
    """
    args = parse_args()
    print(f"Using arguments: {args}")

    partition_name = f"partition_method_{args.partition_method}"
    output_partition_dir = Path(args.output_dir) / partition_name
    try:
        output_partition_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output directory {output_partition_dir} already exists. "
            "Remove it or choose another output path."
        ) from exc

    print("Step 1 - Load data arrays")
    data_paths = [Path(d) for d in args.data_dir]
    label_paths = [Path(d) for d in args.label_dir]

    for d in data_paths:
        if not d.is_dir():
            raise ValueError(
                f"Data directory {d} does not exist or is not a directory."
            )
    for d in label_paths:
        if not d.is_dir():
            raise ValueError(
                f"Label directory {d} does not exist or is not a directory."
            )

    data, labels = {}, {}
    for d in data_paths:
        data.update(load_data(d, shape=(256, 256, 256), dtype=np.float32))
    for d in label_paths:
        labels.update(load_data(d, shape=(256, 256, 256), dtype=np.uint16))

    # Check if data and label keys match
    if set(data.keys()) != set(labels.keys()):
        raise ValueError(
            f"Data and label keys do not match. "
            f"Data keys: {sorted(data.keys())}, Label keys: {sorted(labels.keys())}"
        )

    print(f"Loaded {len(data)} samples. Keys: {sorted(data.keys())}")

    print("Step 2 - Remap labels to binary format")
    for k in sorted(labels.keys()):
        labels[k] = remap_labels(labels[k])

    print("Step 3 - Reorder dimensions for storage")
    # Reorder once so each saved slice is indexed along X for downstream readers.
    permute = (2, 0, 1)  # Z, X, Y -> X, Z, Y
    for k in sorted(data.keys()):
        data[k] = np.transpose(data[k], permute)
    for k in sorted(labels.keys()):
        labels[k] = np.transpose(labels[k], permute)

    stored_format = [DEFAULT_STORED_FORMAT[i] for i in permute]

    print("Step 4 - Split train/val/test")
    keys = sorted(list(data.keys()))
    splits = random_split(keys, args.val_ratio, args.test_ratio, args.seed)

    # Create a single numpy array by stacking all samples along a new dimension
    # The data is (N, 256, 256, 256), we flatten first two dimensions to to tuen into:
    # (N*256, 256, 256) so each slice along the first dimension is indexed along X.
    train_data = np.stack([data[k] for k in splits["train"]], axis=0).reshape(
        -1, 256, 256
    )
    train_label = np.stack([labels[k] for k in splits["train"]], axis=0).reshape(
        -1, 256, 256
    )
    val_data = np.stack([data[k] for k in splits["val"]], axis=0).reshape(-1, 256, 256)
    val_label = np.stack([labels[k] for k in splits["val"]], axis=0).reshape(
        -1, 256, 256
    )
    test_data = np.stack([data[k] for k in splits["test"]], axis=0).reshape(
        -1, 256, 256
    )
    test_label = np.stack([labels[k] for k in splits["test"]], axis=0).reshape(
        -1, 256, 256
    )

    print(
        f"Stacked shapes: train_data={train_data.shape}, train_label={train_label.shape}"
    )
    print(f"Stacked shapes: val_data={val_data.shape}, val_label={val_label.shape}")
    print(f"Stacked shapes: test_data={test_data.shape}, test_label={test_label.shape}")

    print("Step 5 - Save processed arrays")
    for split_name, (d, l) in zip(
        ["train", "val", "test"],
        [(train_data, train_label), (val_data, val_label), (test_data, test_label)],
    ):
        split_data_dir = output_partition_dir / split_name / "data"
        split_labels_dir = output_partition_dir / split_name / "label"
        split_data_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)

        for i in tqdm(
            range(d.shape[0]), desc=f"Saving {split_name} data", total=d.shape[0]
        ):
            np.save(split_data_dir / f"{i:05d}.npy", d[i])
            np.save(split_labels_dir / f"{i:05d}.npy", l[i])

    print("Step 6 - Compute and save statistics")
    stats = {
        "stored_format": stored_format,
        "split_train": get_statistics(train_data, train_label),
        "split_val": get_statistics(val_data, val_label),
        "split_test": get_statistics(test_data, test_label),
    }
    stats_output = Path(args.output_dir) / f"{partition_name}_stats.json"
    with open(stats_output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(stats, indent=4))
    print(f"Saved statistics to {stats_output}")
    print(f"Done. Processed dataset available at {output_partition_dir}")


if __name__ == "__main__":
    main()
