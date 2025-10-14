import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

default_stored_format = ["Z", "X", "Y"]  # Original format of the data


class DataSplitter:
    """
    Class for splitting data into train, validation, and test sets.

    Attributes
    ----------
    val_ratio : float
        The ratio of data to be used for the validation set.
    test_ratio : float
        The ratio of data to be used for the test set.

    Methods
    -------
    partition_end_split(data, label)
        Splits the data into train, validation, and test sets using the "end" partition method.
    partition(data, label, method='end')
        Splits the data based on the chosen partition method.
    """

    def __init__(self, val_ratio=0.1, test_ratio=0.2, step=1):
        """
        Initializes the DataSplitter with validation and test ratios.

        Parameters
        ----------
        val_ratio : float or int, optional, default=0.1
            The ratio of the dataset to use for the validation set. If an 
            integer is provided, it is treated as the number of samples.
        test_ratio : float or int, optional, default=0.2
            The ratio of the dataset to use for the test set. If an
            integer is provided, it is treated as the number of samples.
        """
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.step = step
        
        assert isinstance(self.val_ratio, (float, int))
        assert isinstance(self.test_ratio, (float, int))
        

    def partition_end_split(self, data, label):
        """
        Splits the data into train, validation, and test sets by taking the last portions.

        Parameters
        ----------
        data : numpy.ndarray
            The data to split into train, validation, and test sets.
        label : numpy.ndarray
            The labels to split into train, validation, and test sets.

        Returns
        -------
        dict
            A dictionary containing the split data and labels: 'train', 'val', 'test'.
        """
        print(
            "Splitting data into train, validation, and test sets...",
            end=" ",
            flush=True,
        )
        total_samples = data.shape[0]
        indices = np.arange(total_samples)

        # Test is the last portion
        if isinstance(self.test_ratio, float):
            test_size = int(total_samples * self.test_ratio)
        else:
            test_size = self.test_ratio
        
        test_indices = indices[-test_size::self.step]
        remaining_indices = indices[:-test_size]

        # Validation is the last portion of the remaining data
        if isinstance(self.val_ratio, float):
            val_size = int(len(remaining_indices) * self.val_ratio)
        else:
            val_size = self.val_ratio
            
        val_indices = remaining_indices[-val_size::self.step]
        train_indices = remaining_indices[:-val_size:self.step]

        train_data, train_label = data[train_indices], label[train_indices]
        val_data, val_label = data[val_indices], label[val_indices]
        test_data, test_label = data[test_indices], label[test_indices]
        print("Done.")
        return {
            "train": (train_data, train_label),
            "val": (val_data, val_label),
            "test": (test_data, test_label),
        }

    def partition(self, data, label, method="end"):
        """
        Selects the partition method and applies it to the data.

        Parameters
        ----------
        data : numpy.ndarray
            The data to split into train, validation, and test sets.
        label : numpy.ndarray
            The labels to split into train, validation, and test sets.
        method : str, optional, default='end'
            The partition method to use. Currently only 'end' is supported.

        Returns
        -------
        dict
            A dictionary containing the split data and labels: 'train', 'val', 'test'.
        """
        if method == "end":
            return self.partition_end_split(data, label)
        else:
            raise ValueError(f"Unknown partition method: {method}")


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


def load_data(file_path):
    """
    Loads the data from a given file path.

    Parameters
    ----------
    file_path : str
        The path to the data file.

    Returns
    -------
    numpy.ndarray
        The loaded data array.
    """
    print(f"Loading data from {file_path}...", end=" ", flush=True)
    data = np.load(file_path)
    print("Done.")
    return data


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


def remap_labels(label_array: np.ndarray) -> np.ndarray:
    """
    Remaps labels from the original set of labels to a new set.

    Parameters
    ----------
    label_array : numpy.ndarray
        The label array to remap.

    Returns
    -------
    numpy.ndarray
        The remapped label array.
    """
    print("Remapping labels...", end=" ", flush=True)
    label_map = {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
        5: 4,
        6: 5,
    }

    remapped = np.copy(label_array)
    for original, new in label_map.items():
        remapped[label_array == original] = new
    print("Done.")
    return remapped


def save_split_data(path, split_name, data, label):
    """
    Saves the split data and labels to disk.

    Parameters
    ----------
    path : str
        The directory to save the split data.
    split_name : str
        The name of the split (e.g., "train", "val", "test").
    data : numpy.ndarray
        The data to save.
    label : numpy.ndarray
        The corresponding labels to save.
    """
    split_dir = Path(path) / split_name
    data_dir = split_dir / "data"
    label_dir = split_dir / "label"
    data_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving {split_name} data to {split_dir}...", end=" ", flush=True)
    for i in range(data.shape[0]):
        np.save(data_dir / f"il_{i:03d}.npy", data[i])
        np.save(label_dir / f"il_{i:03d}.npy", label[i])
    print(f"Done. Saved {data.shape[0]} samples.")


def main():
    """
    Main function to run the data processing and splitting pipeline.

    This function performs the following steps:
    1. Loads the data and label files.
    2. Calculates the statistics for the data and labels.
    3. Splits the data into train, validation, and test sets.
    4. Saves the split data and generates plots for each split.
    5. Outputs the calculated statistics to a JSON file.
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Seismic Data Processing")

    # Command-line arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default="original_data",
        help="Directory with original data.",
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
        choices=["end"],
        default="end",
        help="Partitioning method. Options: ['end'].",
    )
    parser.add_argument(
        "--val_ratio",
        type=lambda x: float(x) if '.' in x else int(x),
        default=0.1,
        help="Validation set samples (float for ratio or int for number of samples)."
    )
    parser.add_argument(
        "--test_ratio",
        type=lambda x: float(x) if '.' in x else int(x),
        default=0.2,
        help="Test set samples (float for ratio or int for number of samples)."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Step size for slicing data"
    )
    parser.add_argument(
        "--figures_output_dir",
        type=str,
        default="figures",
        help="Directory to save figures.",
    )

    args = parser.parse_args()

    print(f"Using arguments: {args}")
    # Set seed
    np.random.seed(args.seed)
    
    # ----- Quick checks on arguments -----

    # Create output directory based on partition method
    partition_name = f"partition_method_{args.partition_method}"
    output_dir = Path(args.output_dir) / partition_name
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Output directory {output_dir} already exists. Please remove it or choose a different directory."
        )    

    ############################################################################
    # 1. Data load
    ############################################################################
    print("Loading data files...")

    # Load data and labels
    original_data_dir = Path(args.data_dir)
    data = load_data(original_data_dir / "data_train.npy")
    label = load_data(original_data_dir / "labels_train.npy")
    label = remap_labels(label)

    print(f"Original data shape: {data.shape}, label shape: {label.shape}")

    # Permute for fast access
    permute = (2, 0, 1)  # From Z, X, Y to Y, Z, X
    data = np.transpose(data, permute)
    label = np.transpose(label, permute)
    stored_format = [default_stored_format[i] for i in permute]  # type: ignore
    print(
        f"Data shape: {data.shape}, Label shape: {label.shape} (Stored format: {stored_format})"
    )

    ############################################################################
    # 2. Data statistics and splitting
    ############################################################################
    print("Calculating dataset statistics and performing data splitting...")

    stats = {}
    stats["partition_method"] = args.partition_method
    stats["stored_format"] = stored_format  # type: ignore
    stats["split_all"] = get_statistics(data, label)

    # Initialize DataSplitter with user input partition strategy
    splitter = DataSplitter(val_ratio=args.val_ratio, test_ratio=args.test_ratio, step=args.step)
    split_data = splitter.partition(data, label, method=args.partition_method)

    ############################################################################
    # 3. Save processed data and statistics
    ############################################################################
    print("Saving processed data and statistics...")



    # Loop over each split, calculate statistics, save data and generate plots
    for split, (d, l) in split_data.items():
        # Calculate and store statistics for each split
        split_stats = get_statistics(d, l)
        stats[f"split_{split}"] = split_stats

        # Save split data to disk
        save_split_data(output_dir, split, d, l)

        # Generate and save plots for a few slices in the split
        figures_output_dir = Path(args.figures_output_dir) / partition_name
        figures_output_dir.mkdir(parents=True, exist_ok=True)
        for slice_no in [0, d.shape[0] // 2, d.shape[0] - 1]:
            plot_data_label_slice(
                d[slice_no],
                l[slice_no],
                figures_output_dir / f"{split}_data_label_slice_{slice_no:03d}.png",
            )

    stats_output_file = Path(args.output_dir) / f"{partition_name}_stats.json"
    json_stats = json.dumps(stats, indent=4)
    print(f"Data and Label Statistics:\n{json_stats}")
    with open(stats_output_file, "w") as f:
        f.write(json_stats)
        print(f"Statistics saved to {stats_output_file}")

    print(f"OK. Processed data is in {output_dir}")


if __name__ == "__main__":
    main()
