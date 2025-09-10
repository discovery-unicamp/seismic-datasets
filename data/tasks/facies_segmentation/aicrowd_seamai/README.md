# AICrowd Seismic AI Dataset

This folder contains scripts to process SEAM-AI (from AI-Crowd) for seismic seismic facies segmentation tasks.

## Download Original Data

In order to process dataset you need to download the original SEAM-AI dataset (AI-CROWD version) from [this link](https://www.aicrowd.com/challenges/seismic-facies-identification-challenge). Only the training data is needed. Validation and test is not needed as they do not have labels.
Once you downloaded, you sould copy (or create a symbolic link) `data_train.npy` and `labels_train.npy` to `original_data` folder. 
The `original_data` folder should have the following structure:

```
original_data/
├── data_train.npy/
└── labels_train.npy
```

## Process Data

The data processing script is `process.py` as below:

```bash
python process.py \
    --data_dir original_data \
    --output_dir processed_data \
    --partition_method end \
    --val_ratio 0.1 \
    --test_ratio 0.1 \
    --seed 42
```

The script will:
- Read the original data from `original_data/data_train.npy` and `original_data/labels_train.npy`
- Calculate dataset statistics (mean, std, min, max) for the entire dataset and for each class
- Split the dataset into training, validation, and test sets (based on partitioning method - see below)
- Save the processed data and labels into `data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_end` folder (or other partitioning method folder - see below)

The data will be saved in the following structure:

```
processed_data/
├── partition_method_end_stats.json
└── partition_method_end/
    ├── train/
    │   ├── data/ 
    │   │   ├── il_000.npy
    │   │   └── ...
    │   └── label/
    │       ├── il_000.npy
    │       └── ...
    ├── val/
    │   ├── data/
    │   │   ├── il_000.npy
    │   │   └── ...
    │   └── label/
    │       ├── il_000.npy
    │       └── ...
    └── test/
        ├── data/
        │   ├── il_000.npy
        │   └── ...
        └── label/
            ├── il_000.npy
            └── ...
```

As data is a 3D volume, each sample is a 2D slice extracted along the inline direction. Each slice is saved as a separate `.npy` file, into the `data/` and `label/` folders respectively (for each split train/val/test). Same file name indicates that they are corresponding data and label. Labels are integer masks with the same shape as data.

> **Note**: No normalization is applied to the data. You can apply normalization during model training using the calculated statistics.

### Supported Partitioning Methods

The script supports the following partitioning strategies (passed via `--partition_method` argument):

1. **end**: Partitioning is done by taking the last `val_ratio` and `test_ratio` portions of the inline slices from the 3D volume. The script with default arguments is implemented in `create_partition_random.sh` file, where uses 10% of the last slices for validation, another 20% for testing, and the rest 80% for training. Thus, supose we have 100 inline slices, then slices 0-79 will be used for training, slices 80-89 for validation, and slices 90-99 for testing.

> **NOTE**: For each split a JSON file with dataset statistics (mean, std, min, max) will be saved with the name `partition_method_<method>_stats.json` (e.g. `partition_method_end_stats.json`).