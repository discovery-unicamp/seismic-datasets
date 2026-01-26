import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tqdm
import zarr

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


def load_data(file_path):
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
    data = zarr.load(file_path)
    print("Done.")
    return data


def save_patches(data, output_dir):
    label_dir = Path(output_dir)
    label_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm.tqdm(
        range(data.shape[0]),
        desc=f"Saving patches to {output_dir}",
        total=data.shape[0],
    ):
        label_patch = data[i].astype(np.float32)
        label_file = label_dir / f"{i:04d}.npy"
        np.save(label_file, label_patch)

    print(f"Saved {data.shape[0]} patches to {output_dir}.")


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
    axes[1].set_title("Attribute Slice")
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
        default="original_data/Parihaka.n/S1/data",
        help="Directory containing the data and label files.",
    )
    parser.add_argument(
        "--attributes_dir",
        type=str,
        default="original_data/Parihaka.n/S1/attributes/",
        help="Directory containing the label files.",
    )
    
    parser.add_argument(
        "--attribute",
        type=str,
        choices=[
            "envelope",
            "glcmdissimilarity",
            "gst3D-azm",
            "semblance2"
        ],
        nargs="+",
        default=[
            "envelope",
            "glcmdissimilarity",
            "gst3D-azm",
            "semblance2"
        ],
        help="Attribute(s) to process. Defaults to all available attributes.",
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
    # Just to save data once
    save_data = True
    
    output_dir = Path(args.output_dir) / partition_method 

    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Output directory {output_dir} already exists. Please remove it or choose a different directory."
        )    

    for attribute in args.attribute:
        
        label_dir = Path(args.attributes_dir) / attribute
        figures_output_dir = Path(args.figures_output_dir) / partition_method / attribute
        figures_output_dir.mkdir(parents=True, exist_ok=True)

        
        stats = {}

           
        print(f">> Processing attribute: {attribute}. Data from: {data_dir}, Labels from {label_dir}, outputs to {output_dir} and figures to {figures_output_dir}")

        # This dataset has predefined splits, thus we just use them.
        for split in ["train", "val", "test"]:
            split_stats = {}
            data_file = data_dir / split
            label_file = label_dir / split
            output_original_dir = output_dir / "data" / split
            output_split_dir = output_dir / "attributes" / attribute / split
            

            ####################################################################
            # 1. Data load
            ####################################################################

            # Load data and label
            data = load_data(data_file).astype(np.float32)
            label = load_data(label_file).astype(np.float32)
            
            # Permute for fast acess
            permute = (0, 2, 1)
            data = np.transpose(data, permute)
            label = np.transpose(label, permute)
            stored_format = [default_stored_format[i] for i in permute]  # type: ignore
            stats["stored_format"] = stored_format

            ####################################################################
            # 2. Statistics
            ####################################################################
            stats[f"split_{split}"] = get_statistics(data, label)

            ####################################################################
            # 3. Save patches and figures
            ####################################################################
            if save_data:
                save_patches(data, output_original_dir)
            save_patches(label, output_split_dir)
            
            for slice_no in [0, data.shape[0] // 2, data.shape[0] - 1]:
                plot_data_label_slice(
                    data[slice_no],
                    label[slice_no],
                    figures_output_dir
                    / f"{split}_data_label_slice_{slice_no:04d}.png",
                )

        # Just to not save data multiple times
        save_data = False
        # Save overall statistics
        stats_output_file = output_dir / f"{partition_method}_{attribute}_stats.json"
        json_stats = json.dumps(stats, indent=4)
        print(f"Data and Label Statistics:\n{json_stats}")
        with open(stats_output_file, "w") as f:
            f.write(json_stats)
            print(f"Statistics saved to {stats_output_file}")


if __name__ == "__main__":
    main()
