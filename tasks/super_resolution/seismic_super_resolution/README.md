# Seismic Super-Resolution Dataset (Regression)


## 1) Download Original Data


Download the files from Zenodo:

https://drive.google.com/drive/folders/1DuMdclOdeXDgGBOhsHSlEdTB_LvhIH-X?usp=sharing


Unzip th file file inside your `data/original/seismicSuperResolutionData` directory. The expected structure is as follows:

```text
data/original/seismicSuperResolutionData/
├── nx2
│   ├── 0000.dat
│   └── ... (more .dat files)
└── sx
    ├── 0000.dat
    └── ... (more .dat files)
```

## 2) Create Processed Dataset

Main script: `create_dataset.py`

```bash
python create_dataset.py \
    --data_dir ../../../data/seismicSuperResolutionData \
    --output_dir processed_data \
    --partition_method random \
    --percent_val 10 \
    --percent_test 20
```

Or run the convenience script:

```bash
bash create_partition_random.sh
```

What this script does:

- Loads the original .dat files from nx2 (low-res) and sx (high-res) directories.
- Reshapes the data into 2D seismic slices (128x128 for low-res, 256x256 for high-res).
- Partitions the data into train/val/test splits according to the specified method (e.g. random partitioning).
- Calculate some statistics about the splits (e.g. mean/std) and saves them in a JSON file.
- Save the processed seismic slices as .npy files in a structured directory format.

Output structure:

```text
processed_data/
├── partition_method_random.json
└── partition_method_random/
    ├── train/
    │   ├── data/
    │   └── label/
    ├── val/
    │   ├── data/
    │   └── label/
    └── test/
        ├── data/
        └── label/
```

Notes:

- The `data` folders contain seismic 2D slices as .npy files (low-res) while the `label` folders contain the corresponding high-res slices as .npy files, organized by sample name (e.g. `data/0000.npy` and `label/0000.npy`).

## 3) Plot Processed Samples

Plot script: `plot_dataset.py`

You can select exact files:

```bash
python plot_dataset.py \
    --processed_dir processed_data/partition_method_random \
    --split train \
    --filenames 0000 1000 0300 \
    --output_dir figures/selected_samples
```

Or plot first N files automatically:

```bash
python plot_dataset.py \
	--processed_dir processed_data/partition_method_random \
	--split train \
	--max_samples 10 \
	--output_dir figures/selected_samples
```

Convenience script:

```bash
bash plot_some_samples.sh
```

## Supported Partition Methods

The create_dataset.py script supports partitioning strategies through `--partition_method`. For this dataset, we currently support:

- `random`:create random train/val/test splits based on specified percentages (e.g. 70% train, 10% val, 20% test).
