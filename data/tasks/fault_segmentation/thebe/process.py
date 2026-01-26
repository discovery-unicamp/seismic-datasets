import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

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


def plot_data_label_patch(data, label, output_path):
    """
    Plots a patch of data and its corresponding label, and saves the plot to a file.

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


def extract_patches(data, label, patch_size, step_size, mask_percentage):
    """
    Extracts patches from the data and label arrays.

    Parameters
    ----------
    data : numpy.ndarray
        The data array to extract patches from.
    label : numpy.ndarray
        The label array to extract patches from.
    patch_size : int
        The size of the patches to extract (assumed square).
    step_size : int
        The step size for moving the patch extraction window.
    mask_percentage : float
        The percentage of the patch that must be non-zero in the label to be included.

    Returns
    -------
    list of numpy.ndarray, list of numpy.ndarray
        Lists of extracted data patches and label patches.
    """
    data_patches = []
    label_patches = []
    names = []

    # Iterate over first dimension
    for section in range(data.shape[0]):
        # Slide over the 2D slice
        for i in range(0, data.shape[1] - patch_size + 1, step_size):
            for j in range(0, data.shape[2] - patch_size + 1, step_size):
                data_patch = data[section, i : i + patch_size, j : j + patch_size]
                label_patch = label[section, i : i + patch_size, j : j + patch_size]

                # Check mask percentage
                if (
                    np.sum(label_patch > 0) / (patch_size * patch_size)
                    >= mask_percentage
                ):
                    data_patches.append(data_patch)
                    label_patches.append(label_patch)
                    names.append(f"{section:04d}_{i:04d}_{j:04d}")

    return data_patches, label_patches, names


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
        "--patch_size",
        type=int,
        default=96,
        help="Size of the patches to extract. Patch is quadratic.",
    )
    parser.add_argument(
        "--step_size",
        type=int,
        default=48,
    )
    parser.add_argument(
        "--mask_percentage",
        type=float,
        default=0.03,
        help="Percentage of mask to select patches.",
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
        split_dir = data_dir / split
        output_split_dir = output_dir / split
        output_split_dir.mkdir(parents=True, exist_ok=True)

        npy_data_patches = []
        npy_label_patches = []
        npy_names = []

        # For each data file in the split directory
        for data_file in sorted(split_dir.rglob("seis*.npz")):
            label_file = Path(str(data_file).replace("seis", "fault"))
            seismic_file_idx = int(data_file.stem.replace(f"seis{split}", ""))

            ####################################################################
            # 1. Data load
            ####################################################################
            print(
                f"Found data file: {data_file}, label file: {label_file}, Seismic File Index: {seismic_file_idx}"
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
            # 1.5 Extract patches
            ####################################################################
            data_patches, label_patches, names = extract_patches(
                data, label, args.patch_size, args.step_size, args.mask_percentage
            )
            npy_data_patches.extend(data_patches)
            npy_label_patches.extend(label_patches)
            npy_names.extend([f"{seismic_file_idx:04d}_{n}" for n in names])
            print(f"Extracted {len(data_patches)} patches from data file: {data_file}")

        ####################################################################
        # 2. Statistics
        ####################################################################
        npy_data_patches = np.array(npy_data_patches)
        npy_label_patches = np.array(npy_label_patches)
        stats[f"split_{split}"] = get_statistics(npy_data_patches, npy_label_patches)

        ####################################################################
        # 3. Save patches
        ####################################################################
        npy_data_dir = output_split_dir / "data"
        npy_label_dir = output_split_dir / "label"

        npy_data_dir.mkdir(parents=True, exist_ok=True)
        npy_label_dir.mkdir(parents=True, exist_ok=True)

        for i in range(len(npy_names)):
            data_patch = npy_data_patches[i]
            label_patch = npy_label_patches[i]
            seismic_file_idx = npy_names[i]
            data_file = npy_data_dir / f"{seismic_file_idx}.npy"
            label_file = npy_label_dir / f"{seismic_file_idx}.npy"
            np.save(data_file, data_patch)
            np.save(label_file, label_patch)

            if i in [0, len(npy_names) // 2, len(npy_names) - 1]:
                fig_output_path = figures_output_dir / f"{split}_{seismic_file_idx}.png"
                plot_data_label_patch(
                    data_patch,
                    label_patch,
                    fig_output_path,
                )

        print(f"Saved {len(npy_names)} patches to {output_split_dir}.")

    stats_output_file = Path(args.output_dir) / f"{partition_method}_stats.json"
    json_stats = json.dumps(stats, indent=4)
    print(f"Data and Label Statistics:\n{json_stats}")
    with open(stats_output_file, "w") as f:
        f.write(json_stats)
        print(f"Statistics saved to {stats_output_file}")


if __name__ == "__main__":
    main()
