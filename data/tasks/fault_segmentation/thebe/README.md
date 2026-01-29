# Thebe Fault Segmentation Dataset

This folder contains scripts to process to process the Thebe dataset for seismic fault segmentation tasks.

## Download Original Data

In order to process dataset you need to download the original Thebe dataset from [this link](https://www.sciencedirect.com/science/article/pii/S2352340921005035).
Once you downloaded, you sould copy (or create a symbolic link) `data_train.npy` and `labels_train.npy` to `original_data` folder. 
The `original_data` folder should have the following structure:

```
original_data/
└── Thebe_npz/
    ├── test
    │   ├── faulttest1.npz
    │   ├── ...
    │   ├── seistest1.npz
    │   └── ...
    ├── train
    │   ├── faulttrain1.npz
    │   ├── ...
    │   ├── seistrain1.npz
    │   └── ...
    └── val
        ├── faultval1.npz
        ├── faultval2.npz
        ├── seisval1.npz
        └── seisval2.npz

```

## Process Data

The data processing script is `process.py` as below:

```bash
python process.py \
    --data_dir original_data/Thebe_npz \
    --output_dir processed_data \
    --partition_method predefined
```

The script will:
- Read each volume from `original_data/Thebe_npz/` partitions (train/val/test)
- Extract 2D slices along the inline direction for each volume and generate patches of size 96x96 with stride 48.
- Calculate statistics (mean, std, min, max) for each slice and accumulate them to calculate overall statistics for each split (train/val/test)
- Save the extracted slices into `data/` and `label/` folders respectively (for each split train/val/test)

The data will be saved in the following structure:

```
processed_data/
├── partition_method_predefined_stats.json
└── partition_method_predefined/
    ├── train/
    │   ├── data/ 
    │   │   ├── 1_0000.npy
    │   │   └── ...
    │   └── label/
    │       ├── 1_0000.npy
    │       └── ...
    ├── val/
    │   ├── data/
    │   │   ├── 1_0000.npy
    │   │   └── ...
    │   └── label/
    │       ├── 1_0000.npy
    │       └── ...
    └── test/
        ├── data/
        │   ├── 1_0000.npy
        │   └── ...
        └── label/
            ├── 1_0000.npy
            └── ...
```

As data is a 3D volume, each sample is a 2D slice extracted along the inline direction. Each slice is saved as a separate `.npy` file, into the `data/` and `label/` folders respectively (for each split train/val/test). This is done to all the volumes in the current split.
Same file name indicates that they are corresponding data and label. Labels are integer masks with the same shape as data.

> **Note**: No normalization is applied to the data. You can apply normalization during model training using the calculated statistics.

### Supported Partitioning Methods

The script supports the following partitioning strategies (passed via `--partition_method` argument):

1. **predefined**: Use the predefined train/val/test splits provided in the original dataset. This only create a folder named `partition_method_predefined` in the output directory with 2D slices extracted from the original volumes in each split.

> **NOTE**: For each split a JSON file with dataset statistics (mean, std, min, max) will be saved with the name `partition_method_<method>_stats.json` (e.g. `partition_method_predefined_stats.json`).