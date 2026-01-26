import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import scipy.io
from sklearn.model_selection import train_test_split
import tqdm
from PIL import Image

default_stored_format = ["Z", "X", "Y"]  # Original format of the data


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


def load_label(file_path):
    """
    Loads the label from a given file path.

    Parameters
    ----------
    file_path : str
        The path to the label file.

    Returns
    -------
    numpy.ndarray
        The loaded label array.
    """
    data = Image.open(file_path)
    data = np.array(data.getdata())
    data = data.reshape((101, 101))
    data = data.astype(np.uint8)
    return data


def remap_label(label):
    # label is an nd array, any value < 128 is 0, else 1
    label = np.where(label < 128, 0, 1)
    return label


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
    data = Image.open(file_path)
    data = np.array(data.getdata())
    data = data[:, 0]  # Use only one channel (grayscale)
    data = data.reshape((101, 101))
    data = data.astype(np.float32)
    return data


def random_split(X, val_ratio=0.1, test_ratio=0.2, seed=42):
    """
    Splits the dataset into training, validation, and test sets using stratified random sampling.

    Parameters
    ----------
    X : numpy.ndarray
        The input data array.
    y : numpy.ndarray
        The labels corresponding to the data.
    val_ratio : float
        The proportion of the dataset to include in the validation set.
    test_ratio : float
        The proportion of the dataset to include in the test set.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        A dictionary containing the train, validation, and test splits.
    """
    print("Performing random split...", end=" ", flush=True)

    X_temp, X_test = train_test_split(X, test_size=test_ratio, random_state=seed)
    val_size_adjusted = val_ratio / (1 - test_ratio)
    X_train, X_val = train_test_split(
        X_temp, test_size=val_size_adjusted, random_state=seed
    )
    print("Done.")
    return {
        "train": X_train,
        "val": X_val,
        "test": X_test,
    }


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Seismic Data Processing")

    # Command-line arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default="original_data/tgs",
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
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Test set ratio.")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    args = parser.parse_args()

    print(f"Using arguments: {args}")

    ############################################################################
    # 1. Data load
    ############################################################################
    data_path = Path(args.data_dir) / "train_images"
    labels_path = Path(args.data_dir) / "train_masks"
    X = []
    y = []
    all_files = list(data_path.rglob("*.png"))
    print(f"Found {len(all_files)} data files.")
    
    ############################################################################
    # 2. Data split
    ############################################################################
    splits = random_split(
        all_files, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )

    stats = dict()
    partition_method = f"partition_method_{args.partition_method}"
    output_dir = Path(args.output_dir) / partition_method
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Walk through each split and process files
    for split_name, files in splits.items():
        print(f"Processing {split_name} set with {len(files)} files...")
        
        # Create directory for the split data and labels
        split_dir = output_dir / split_name
        data_split_dir = split_dir / "data"
        label_split_dir = split_dir / "label"
        data_split_dir.mkdir(parents=True, exist_ok=True)
        label_split_dir.mkdir(parents=True, exist_ok=True)
        # Lists to hold data and labels for statistics
        split_x = []
        split_y = []

        # Save each file in the split
        for file_path in tqdm.tqdm(files, desc=f"Processing {split_name} files"):
            # Load data and label
            # Labels are remaped to 0 (non-salt) and 1 (salt)
            label_path = labels_path / file_path.name
            data = load_data(file_path)
            label = load_label(label_path)
            label = remap_label(label)
            split_x.append(data)
            split_y.append(label)
            X.append(data)
            y.append(label)
            # Save data and label
            np.save(data_split_dir / f"{file_path.stem}.npy", data)
            np.save(label_split_dir / f"{file_path.stem}.npy", label)
        stats[f"split_{split_name}"] = get_statistics(np.array(split_x), np.array(split_y))

        print(f"Saved {len(split_x)} files to {split_dir}")

    # Create the full dataset and compute overall statistics
    X = np.array(X)
    y = np.array(y)
    stats["split_all"] = get_statistics(X, y)

    # Save statistics to a JSON file
    stats_output_file = Path(args.output_dir) / f"{partition_method}_stats.json"
    json_stats = json.dumps(stats, indent=4)
    print(f"Data and Label Statistics:\n{json_stats}")
    with open(stats_output_file, "w") as f:
        f.write(json_stats)
        print(f"Statistics saved to {stats_output_file}")


if __name__ == "__main__":
    main()
