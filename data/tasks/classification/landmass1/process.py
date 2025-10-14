import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import scipy.io
from sklearn.model_selection import train_test_split
import tqdm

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
    data = scipy.io.loadmat(file_path)["img"]
    return data


def remap_label(label):
    remap = {
        "chaotic": 0,
        "fault": 1,
        "horizon": 2,
        "salt dome": 3,
    }
    return remap[label]


def stratified_random_split(X, y, val_ratio=0.1, test_ratio=0.2, seed=42):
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
    print("Performing stratified random split...", end=" ", flush=True)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=seed
    )

    val_adjusted_ratio = val_ratio / (1 - test_ratio)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_adjusted_ratio, stratify=y_temp, random_state=seed
    )

    print("Done.")

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Seismic Data Processing")

    # Command-line arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/LANDMASS1",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="processed_data/",
        help="Directory to store processed data.",
    )
    parser.add_argument(
        "--partition_method",
        type=str,
        choices=["random"],
        default="random",
        help="Partitioning method. Options: ['random'].",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.1, help="Validation set ratio."
    )
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Test set ratio.")
    args = parser.parse_args()

    print(f"Using arguments: {args}")
    
    # ----- Quick checks on arguments -----
    
    # Specify output directory based on partition method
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
    # Glob all .mat files in the data directory (recursively) and load them
    # to X (data) and y (label - from parent folder name)
    print("Loading data files...")
    
    data_path = Path(args.data_dir)
    X = []
    y = []
    all_files = list(data_path.rglob("*.mat"))
    print(f"Found {len(all_files)} .mat files in {data_path}")
    for f in tqdm.tqdm(all_files, desc="Loading data files"):
        data = load_data(f)
        label = remap_label(f.parent.name)
        X.append(data)
        y.append(label)
    X = np.array(X)
    y = np.array(y)
    indices = np.arange(X.shape[0])
    print(f"Data shape: {X.shape}, Label shape: {y.shape}")
    
    
    ############################################################################
    # 2. Data statistics and splitting
    ############################################################################
    print("Calculating dataset statistics and performing data splitting...")
    
    # Calculate statistics for the entire dataset
    stats = {}
    stats["partition_method"] = args.partition_method
    stats["split_all"] = get_statistics(X, y)
    
    # Perform data splitting based on the specified partition method
    if args.partition_method == "random":
        splits = stratified_random_split(
            indices, y, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
        )
    else:
        raise ValueError(f"Unsupported partition method: {args.partition_method}")
    

    
    ############################################################################
    # 3. Save processed data and statistics
    ############################################################################
    print("Saving processed data and statistics...")
    
    # Iterate over each split and save the data and labels
    # We save data as .npy files and labels as .txt files into data/ and label/ folders respectively
    # within each split folder (train/, val/, test/)
    # Same name is used for data and label files for easy matching
    for split_name, (X_split, y_split) in splits.items():
        # Create directories for the split
        split_data_dir = output_dir / split_name / "data"
        split_label_dir = output_dir / split_name / "label"
        split_data_dir.mkdir(parents=True, exist_ok=True)
        split_label_dir.mkdir(parents=True, exist_ok=True)

        split_data = []
        split_label = []
        # Iterate over each sample and save into respective folders
        for i, idx in tqdm.tqdm(
            enumerate(X_split), desc=f"Saving split {split_name}", total=len(X_split)
        ):
            data = X[idx]
            label = y[idx]            
            np.save(split_data_dir / f"{idx:04d}.npy", data)
            with open(split_label_dir / f"{idx:04d}.txt", "w") as f:
                f.write(str(label))
                
            # We append to lists to calculate statistics later
            split_data.append(data)
            split_label.append(label)

        # Calculate and store statistics for the split
        stats[f"split_{split_name}"] = get_statistics(np.array(split_data), np.array(split_label))

    # Save statistics to a JSON file
    stats_output_file = Path(args.output_dir) / f"{partition_name}_stats.json"
    json_stats = json.dumps(stats, indent=4)
    print(f"Data and Label Statistics:\n{json_stats}")
    with open(stats_output_file, "w") as f:
        f.write(json_stats)
        print(f"Statistics saved to {stats_output_file}")
        
    print(f"OK. Processed data is in {output_dir}")


if __name__ == "__main__":
    main()
