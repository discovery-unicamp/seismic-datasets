import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tqdm

default_stored_format = ["Y", "X", "Z"]  # Original format of the data


def _default_stats(data):
    """
    Computes basic statistics for the given data array.

    Parameters
    ----------
    data : numpy.ndarray
        The data array to compute statistics for.

    Returns
    -------
    dict
        A dictionary containing statistics like min, max, mean, std, median, dtype, and shape.
    """
    return {
        "min": float(np.min(data)),
        "max": float(np.max(data)),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "median": float(np.median(data)),
        "dtype": str(data.dtype),
        "shape": data.shape,
    }


def get_statistics(data, label):
    """
    Calculates statistics for both the data and label arrays.

    Parameters
    ----------
    data : numpy.ndarray
        The data array to calculate statistics for.
    label : numpy.ndarray
        The label array to calculate statistics for.

    Returns
    -------
    dict
        A dictionary containing statistics for both the data and label arrays.
    """
    print("Calculating statistics...", end=" ", flush=True)
    data_stats = _default_stats(data)
    label_stats = _default_stats(label)

    unique_labels = np.unique(label, return_counts=True)
    label_stats["num_labels"] = len(unique_labels[0])
    label_stats["unique_labels"] = dict(
        zip(unique_labels[0].tolist(), unique_labels[1].tolist())
    )
    label_stats["unique_labels_percent"] = {
        k: float(v / np.prod(label.shape))
        for k, v in label_stats["unique_labels"].items()
    }
    print("Done.")
    return {"data": data_stats, "label": label_stats}


def load_data(file_path, arr="arr_0"):
    """
    Loads the data from a given file path.

    Parameters
    ----------
    file_path : str
        The path to the data file.
    arr : str, optional
        The array key to load from the .npz file (default is 'arr_0').

    Returns
    -------
    numpy.ndarray
        The loaded data array.
    """
    print(f"Loading data from {file_path}...", end=" ", flush=True)
    data = np.load(file_path)[arr]
    print("Done.")
    return data


def save_patches(data, label, output_dir, prefix):
    data_dir = Path(output_dir) / "data"
    label_dir = Path(output_dir) / "label"
    data_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm.tqdm(
        range(data.shape[0]),
        desc=f"Saving patches to {output_dir}",
        total=data.shape[0],
    ):
        data_patch = data[i].astype(np.float32)
        label_patch = label[i]
        data_file = data_dir / f"{prefix}_{i:04d}.npy"
        label_file = label_dir / f"{prefix}_{i:04d}.npy"
        np.save(data_file, data_patch)
        np.save(label_file, label_patch)

    print(f"Saved {data.shape[0]} patches to {output_dir}.")


def combine_stats(stats_dict):
    """
    Combines the statistics of multiple datasets into a single set of statistics.

    Parameters
    ----------
    stats_dict : dict
        A dictionary containing statistics for each dataset. The key is the dataset name
        and the value is a dictionary with 'data' and 'label' statistics.

    Returns
    -------
    dict
        A dictionary containing the combined statistics for both data and labels.
    """
    total_count = 0
    weighted_mean_data = 0
    weighted_variance_data = 0
    weighted_mean_label = 0
    weighted_variance_label = 0

    combined_data_stats = {
        "min": float("inf"),
        "max": float("-inf"),
        "mean": 0,
        "std": 0,
        "median": 0,
        "dtypes": [],
        "shapes": [],
    }

    combined_label_stats = {
        "min": float("inf"),
        "max": float("-inf"),
        "mean": 0,
        "std": 0,
        "median": 0,
        "num_labels": 0,
        "unique_labels": {},
        "unique_labels_percent": {},
        "dtypes": [],
        "shapes": [],
    }

    for dataset, dataset_stats in stats_dict.items():
        data_stats = dataset_stats["data"]
        label_stats = dataset_stats["label"]

        # Calculate weighted mean and variance for data
        data_count = np.prod(data_stats["shape"])  # number of elements
        total_count += data_count

        # Update the overall min and max for the data
        combined_data_stats["min"] = min(combined_data_stats["min"], data_stats["min"])
        combined_data_stats["max"] = max(combined_data_stats["max"], data_stats["max"])

        # Update weighted mean and variance
        weighted_mean_data += data_stats["mean"] * data_count
        weighted_variance_data += data_count * (
            data_stats["std"] ** 2 + data_stats["mean"] ** 2
        )

        # Update the overall min, max, and other stats for the label
        combined_label_stats["min"] = min(
            combined_label_stats["min"], label_stats["min"]
        )
        combined_label_stats["max"] = max(
            combined_label_stats["max"], label_stats["max"]
        )

        # Update weighted mean and variance for label
        label_count = np.prod(label_stats["shape"])  # number of elements
        weighted_mean_label += label_stats["mean"] * label_count
        weighted_variance_label += label_count * (
            label_stats["std"] ** 2 + label_stats["mean"] ** 2
        )

        # Merge unique labels and their counts for label statistics
        for unique_label, count in label_stats["unique_labels"].items():
            if unique_label in combined_label_stats["unique_labels"]:
                combined_label_stats["unique_labels"][unique_label] += count
            else:
                combined_label_stats["unique_labels"][unique_label] = count

        # Merge the percentage of unique labels
        for label, percent in label_stats["unique_labels_percent"].items():
            combined_label_stats["unique_labels_percent"][label] = percent

        # Add dtype and shape to the combined lists
        if data_stats["dtype"] not in combined_data_stats["dtypes"]:
            combined_data_stats["dtypes"].append(data_stats["dtype"])
        if label_stats["dtype"] not in combined_label_stats["dtypes"]:
            combined_label_stats["dtypes"].append(label_stats["dtype"])

        if data_stats["shape"] not in combined_data_stats["shapes"]:
            combined_data_stats["shapes"].append(data_stats["shape"])
        if label_stats["shape"] not in combined_label_stats["shapes"]:
            combined_label_stats["shapes"].append(label_stats["shape"])

    # Calculate final combined mean and std for data and label
    combined_data_stats["mean"] = weighted_mean_data / total_count
    combined_data_stats["std"] = np.sqrt(
        weighted_variance_data / total_count - combined_data_stats["mean"] ** 2
    )

    combined_label_stats["mean"] = weighted_mean_label / total_count
    combined_label_stats["std"] = np.sqrt(
        weighted_variance_label / total_count - combined_label_stats["mean"] ** 2
    )

    # Calculate median for both data and label (using combined min/max)
    combined_data_stats["median"] = (
        combined_data_stats["min"] + combined_data_stats["max"]
    ) / 2
    combined_label_stats["median"] = (
        combined_label_stats["min"] + combined_label_stats["max"]
    ) / 2

    return {"data": combined_data_stats, "label": combined_label_stats}


def plot_data_label_slice(data, label, output_path):
    """
    Plots a slice of data and its corresponding label, and saves the plot to a file.

    Parameters
    ----------
    data : numpy.ndarray
        The data to plot.
    label : numpy.ndarray
        The corresponding label to plot.
    output_path : str
        The path to save the plot.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure object.
    """
    print(f"Plotting data and label slice to {output_path}...", end=" ")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(data, cmap="seismic")
    axes[0].set_title("Seismic Data Slice")

    axes[1].imshow(label, cmap="jet", vmin=0, vmax=np.max(label))
    axes[1].set_title("Facies Label Slice")
    axes[1].colorbar = plt.colorbar(axes[1].images[0], ax=axes[1])

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print("Done.")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Seismic Data Processing")

    parser.add_argument(
        "--data_dir",
        type=str,
        default="original_data/Thebe_npz",
        help="Directory containing the data and label files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="processed_data",
        help="Directory to store split data.",
    )
    parser.add_argument(
        "--partition_method",
        type=str,
        choices=["predefined"],
        default="predefined",
        help="Partitioning method. Options: ['predefined'].",
    )
    parser.add_argument(
        "--figures_output_dir",
        type=str,
        default="figures",
        help="Directory to save figures.",
    )

    args = parser.parse_args()

    print(f"Using arguments: {args}")

    partition_method = f"partition_method_{args.partition_method}"
    data_dir = Path(args.data_dir)
    figures_output_dir = Path(args.figures_output_dir) / partition_method
    figures_output_dir.mkdir(parents=True, exist_ok=True)

    stats = {}

    output_dir = Path(args.output_dir) / partition_method
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Output directory {output_dir} already exists. Please remove it or choose a different directory."
        )

    # This dataset has predefined splits, thus we just use them.
    for split in ["train", "val", "test"]:
        split_stats = {}
        split_dir = data_dir / split
        output_split_dir = output_dir / split
        output_split_dir.mkdir(parents=True, exist_ok=True)

        # For each data file in the split directory)
        for data_file in sorted(split_dir.rglob("seis*.npz")):
            label_file = Path(str(data_file).replace("seis", "fault"))
            name = int(data_file.stem.replace(f"seis{split}", ""))

            ####################################################################
            # 1. Data load
            ####################################################################
            print(
                f"Found data file: {data_file}, label file: {label_file}, name: {name}"
            )

            # Load data and label
            data = load_data(data_file).astype(np.float32)
            label = load_data(label_file).astype(np.uint8)

            # Permute for fast acess
            permute = (0, 2, 1)
            data = np.transpose(data, permute)
            label = np.transpose(label, permute)
            stored_format = [default_stored_format[i] for i in permute]  # type: ignore
            stats["stored_format"] = stored_format

            ####################################################################
            # 2. Statistics
            ####################################################################
            split_stats[name] = get_statistics(data, label)

            ####################################################################
            # 3. Save patches and figures
            ####################################################################
            save_patches(data, label, output_split_dir, f"{name}")
            for slice_no in [0, data.shape[0] // 2, data.shape[0] - 1]:
                plot_data_label_slice(
                    data[slice_no],
                    label[slice_no],
                    figures_output_dir
                    / f"{split}_data_label_slice_{name}_{slice_no:04d}.png",
                )

        # Combine all split statistics
        combined_stats = combine_stats(split_stats)
        stats[f"split_{split}"] = combined_stats

    stats_output_file = output_dir / f"{partition_method}_stats.json"
    json_stats = json.dumps(stats, indent=4)
    print(f"Data and Label Statistics:\n{json_stats}")
    with open(stats_output_file, "w") as f:
        f.write(json_stats)
        print(f"Statistics saved to {stats_output_file}")


if __name__ == "__main__":
    main()
