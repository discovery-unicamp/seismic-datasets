# Seismic Reflection Dataset

This folder contains scripts to process the SFM Seismic Reflection Estimation dataset for seismic inversion tasks.
The

## Download Original Data

In order to process dataset you need to download the original SFM Reflection Estimation dataset from [this link](https://rec.ustc.edu.cn/share/ea08a900-e839-11ee-95d8-658d8d5cc990). Once you downloaded the `Inversion.zip`, should extract it and place the contents in the `original_data` folder.
The `original_data` folder should have the following structure:

```
original_data/
└── Inversion/
    ├── SEAMreflect/
    │   ├── 0.dat
    │   └── ...
    ├── SEAMseismic/
    │   ├── 0.dat
    │   └── ...
    ├── seismic/
    │   ├── 0.dat
    │   └── ...
    └── labels/
        ├── 0.dat
        └── ...

```

## Process Data

The data processing script is `process.py` as below:

```bash
python process.py \
    --root_dir original_data/Inversion \
    --partition_method random \
    --val_ratio 0.1 \
    --seed 42 \
    --figures_output_dir figures
```

The script will:
- Read training seismic data from `seismic/` and labels from `labels/` folders. Also read test seismic data from `SEAMseismic/` and labels from `SEAMreflect/` folders. Each file corresponds to a 2D image of size 224x224.
- Split train images into train and validation sets based on the specified validation ratio (`--val_ratio` argument)
- Calculate dataset statistics (mean, std, min, max) for each split (train/val/test)
- Save splits into `processed_data/partition_method_<method>/` folder, where `<method>` is the partitioning method used (e.g. `random`).
- Plot and save sample images from each split into `figures/` folder (specified by `--figures_output_dir` argument)

The data will be saved in the following structure:

```
processed_data/
├── partition_method_random_stats.json
└── partition_method_random/
    ├── train/
    │   ├── data/ 
    │   │   ├── 0000.npy
    │   │   └── ...
    │   └── label/
    │       ├── 0000.npy
    │       └── ...
    ├── val/
    │   ├── data/
    │   │   ├── 0000.npy
    │   │   └── ...
    │   └── label/
    │       ├── 0000.npy
    │       └── ...
    └── test/
        ├── data/
        │   ├── 0000.npy
        │   └── ...
        └── label/
            ├── 0000.npy
            └── ...
```

Same file name indicates that they are corresponding data and label. Labels are integer masks with the same shape as data.

> **Note**: No normalization is applied to the data. You can apply normalization during model training using the calculated statistics.

### Supported Partitioning Methods

The script supports the following partitioning strategies (passed via `--partition_method` argument):

1. **random**: The test set is predefined by authors, however the training set is randomly split the dataset into training and validation, using default `train_test_split` function from sklearn. The script with default arguments is implemented in `create_partition_random.sh` file, where creates a `processed_data/partition_random` with 90% training, 10% validation. The test set is the predefined test set from authors.

> **NOTE**: For each split a JSON file with dataset statistics (mean, std, min, max) will be saved with the name `partition_method_<method>_stats.json` (e.g. `partition_method_random_stats.json`).