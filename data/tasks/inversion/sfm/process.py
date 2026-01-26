import json
import numpy as np
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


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
    print("Done.")
    return {"data": data_stats, "label": label_stats}


def load_dat_files(directory, dtype=np.float32, reshape=(224, 224)):
    """Load all .dat files from a directory and return as a list of arrays."""
    dir_path = Path(directory)
    dat_list = []
    print(f"Loading .dat files from {directory}...", end=" ", flush=True)
    for filepath in sorted(dir_path.rglob("*.dat"), key=lambda x: int(x.stem)):
        data = np.fromfile(filepath, dtype=dtype)
        data = data.reshape(reshape)
        dat_list.append(data)
    print(f"Done (found {len(dat_list)} files)")
    return np.array(dat_list, dtype=dtype)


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
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(data, cmap="seismic")
    axes[0].set_title("Seismic Data Slice")

    axes[1].imshow(label, cmap="jet", vmin=0, vmax=np.max(label))
    axes[1].set_title("Reflection Slice")
    axes[1].colorbar = plt.colorbar(axes[1].images[0], ax=axes[1])

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print("Done.")
    return fig


def random_split_indices(sample_indices, val_ratio, seed):
    print(
        f"Performing random split with val_ratio={val_ratio}, seed={seed} (len indices={len(sample_indices)})...",
        end=" ",
    )
    X_train, X_test = train_test_split(
        sample_indices, test_size=val_ratio, random_state=seed
    )
    print(f"Done.")
    return X_train, X_test


def main():
    parser = argparse.ArgumentParser(description="Seismic Data Processing")

    parser.add_argument(
        "--root_dir",
        type=str,
        default="original_data/Inversion",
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
        choices=["random"],
        default="random",
        help="Partitioning method. Options: ['random'].",
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.1, help="Validation set ratio."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--figures_output_dir",
        type=str,
        default="figures",
        help="Directory to save figures.",
    )
    parser.add_argument(
        "--num_train_files",
        type=int,
        default=2200,
        help="Number of train files to use.",
    )
    parser.add_argument(
        "--num_test_files", type=int, default=4000, help="Number of test files to use."
    )

    args = parser.parse_args()

    print(f"Using arguments: {args}")

    root_dir = Path(args.root_dir)
    partition_method = f"partition_method_{args.partition_method}"

    train_data_dir = root_dir / "seismic"
    train_label_dir = root_dir / "label"
    test_data_dir = root_dir / "SEAMseismic"
    test_label_dir = root_dir / "SEAMreflect"

    output_dir = Path(args.output_dir) / partition_method
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        raise FileExistsError(
            f"Output directory {output_dir} already exists. Please remove it or choose a different directory."
        )

    ############################################################################
    # 1. Data load
    ############################################################################
    X_train = load_dat_files(train_data_dir)[: args.num_train_files]
    y_train = load_dat_files(train_label_dir)[: args.num_train_files]

    X_test = load_dat_files(test_data_dir)[: args.num_test_files]
    y_test = load_dat_files(test_label_dir)[: args.num_test_files]

    ############################################################################
    # 2. Data split
    ##########################################################################
    if args.partition_method == "random":
        indices = np.arange(len(X_train))
        X_train_indices, X_val_indices = random_split_indices(
            indices, val_ratio=args.val_ratio, seed=args.seed
        )
        X_val = X_train[X_val_indices]
        y_val = y_train[X_val_indices]
        X_train = X_train[X_train_indices]
        y_train = y_train[X_train_indices]
        print(
            f"  >> Train.shape: {X_train.shape}, val.shape: {X_val.shape}, test.shape: {X_test.shape}"
        )

    else:
        raise ValueError(
            f"Unsupported partition method: {args.partition_method}. Supported methods: ['random']"
        )

    ############################################################################
    # 2. Data statistics
    ############################################################################
    stats = {}
    stats["split_train"] = get_statistics(X_train, y_train)
    stats["split_val"] = get_statistics(X_val, y_val)
    stats["split_test"] = get_statistics(X_test, y_test)

    stats_output_file = Path(args.output_dir) / f"{partition_method}_stats.json"
    json_stats = json.dumps(stats, indent=4)
    print(f"Data and Label Statistics:\n{json_stats}")
    with open(stats_output_file, "w") as f:
        f.write(json_stats)
        print(f"Statistics saved to {stats_output_file}")

    ############################################################################
    # 3. Save processed data
    ############################################################################

    for split_name, (X_split, y_split) in {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }.items():
        print(f"Processing {split_name} set with {X_split.shape[0]} samples...")

        split_dir = output_dir / split_name
        data_split_dir = split_dir / "data"
        label_split_dir = split_dir / "label"
        data_split_dir.mkdir(parents=True, exist_ok=True)
        label_split_dir.mkdir(parents=True, exist_ok=True)

        for i in range(X_split.shape[0]):
            data_file = data_split_dir / f"{i:04d}.npy"
            label_file = label_split_dir / f"{i:04d}.npy"
            np.save(data_file, X_split[i])
            np.save(label_file, y_split[i])

        print(f"Saved {split_name} data and labels to {split_dir}")

    ##########################################################################
    # 4. Save figures
    ##########################################################################
    figures_output_dir = Path(args.figures_output_dir) / partition_method
    for split_name, (X_split, y_split) in {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }.items():
        split_figures_dir = figures_output_dir
        split_figures_dir.mkdir(parents=True, exist_ok=True)

        for slice_no in [0, X_split.shape[0] // 2, X_split.shape[0] - 1]:
            output_path = (
                split_figures_dir / f"{split_name}_data_label_slice_{slice_no:04d}.png"
            )
            plot_data_label_slice(
                X_split[slice_no],
                y_split[slice_no],
                output_path,
            )


if __name__ == "__main__":
    main()
