# TGS Salt Segmentation Dataset

This folder contains scripts to process to process the TGS dataset for seismic salt segmentation tasks.

## Download Original Data

In order to process dataset you need to download the original TGS dataset from [this link](https://github.com/nmd2k/tgs-salt-identification). Only the training data is needed. Test data is not needed as they do not have labels. Once you downloaded, you sould copy (or create a symbolic link) `train_images` and `train_masks` folders into `original_data/tgs/` folder.
The `original_data` folder should have the following structure:

```
original_data/
└── tgs/
    ├── train_images/
    │   ├── 00a3af90ab.png
    │   └── ...
    └── train_masks/
        ├── 00a3af90ab.png
        └── ...

```

## Process Data

The data processing script is `process.py` as below:

```bash
python process.py \
    --data_dir original_data/tgs \
    --output_dir processed_data \
    --partition_method random \
    --val_ratio 0.1 \
    --test_ratio 0.1 \
    --seed 42
```

The script will:
- List all images/labels in `train_images/` and `train_masks/` folders, respectively
- Create train/val/test splits based on the specified partitioning method (see below for supported methods)
- Calculate statistics (mean, std, min, max) for each slice and accumulate them to calculate overall statistics for each split (train/val/test)
- Save the extracted slices into `data/` and `label/` folders respectively (for each split train/val/test)

The data will be saved in the following structure:

```
processed_data/
├── partition_method_predefined_stats.json
└── partition_method_predefined/
    ├── train/
    │   ├── data/ 
    │   │   ├── 00a3af90ab.npy
    │   │   └── ...
    │   └── label/
    │       ├── 00a3af90ab.npy
    │       └── ...
    ├── val/
    │   ├── data/
    │   │   ├── 0a18b314fc.npy
    │   │   └── ...
    │   └── label/
    │       ├── 0a18b314fc.npy
    │       └── ...
    └── test/
        ├── data/
        │   ├── 0a41de5e3b.npy
        │   └── ...
        └── label/
            ├── 0a41de5e3b.npy
            └── ...
```

Same file name indicates that they are corresponding data and label. Labels are integer masks with the same shape as data.

> **Note**: No normalization is applied to the data. You can apply normalization during model training using the calculated statistics.

### Supported Partitioning Methods

The script supports the following partitioning strategies (passed via `--partition_method` argument):

1. **random**: Randomly split the dataset into training, validation, and test sets, using default `train_test_split` function from sklearn. The script with default arguments is implemented in `create_partition_random.sh` file, where creates a `processed_data/partition_random` with 70% training, 10% validation, and 20% test data.

> **NOTE**: For each split a JSON file with dataset statistics (mean, std, min, max) will be saved with the name `partition_method_<method>_stats.json` (e.g. `partition_method_random_stats.json`).