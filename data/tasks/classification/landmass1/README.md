# Landmass 1 Dataset Processing

This folder contains scripts to process to process the Landmass 1 dataset for seismic structure classification tasks.

## Download Original Data

In order to process dataset you need to download the original landmass dataset from [this link](https://ieee-dataport.org/open-access/landmass).
Once you downloaded, you sould extract and copy (or create a symbolic link) the `LANDMASS/LANDMASS/LANDMASS1` folder to `original_data` folder. 
The `original_data` folder should have the following structure:

```
original_data/
└── LANDMASS1/
    ├── chaotic/
    │   ├── chaotic_0001.mat
    │   └── ...
    ├── fault/
    │   ├── fault_0001.mat
    │   └── ...
    ├── horizon/
    │   ├── horizon_0001.mat
    │   └── ...
    └── salt dome/
        ├── saltdome_0001.mat
        └── ...
```

## Process Data

The data processing script is `process.py` as below:

```bash
python process.py \
    --data_dir original_data/LANDMASS1 \
    --output_dir processed_data \
    --partition_method random \
    --val_ratio 0.7 \
    --test_ratio 0.1 \
    --seed 42
```

The script will:
- Read the original data from `original_data/LANDMASS1`
- Calculate dataset statistics (mean, std, min, max) for the entire dataset and for each class
- Split the dataset into training, validation, and test sets (based on partitioning method - see below)
- Save the processed data and labels into `data/tasks/classification/landmass1/partition_random` folder (or other partitioning method folder - see below)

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
    │       ├── 0000.txt
    │       └── ...
    ├── val/
    │   ├── data/
    │   │   ├── 0000.npy
    │   │   └── ...
    │   └── label/
    │       ├── 0000.txt
    │       └── ...
    └── test/
        ├── data/
        │   ├── 0000.npy
        │   └── ...
        └── label/
            ├── 0000.txt
            └── ...
```

For each sample, the data will be saved as a `.npy` file and the label will be saved as a `.txt` file. Same file name indicates that they are corresponding data and label into the `data/` and `label/` folders respectively (for each split train/val/test). 
Also, the dataset statistics will be saved in a `partition_random_stats.json` file (or other partitioning method stats file - see below).

> **Note**: No normalization is applied to the data. You can apply normalization during model training using the calculated statistics.

### Supported Partitioning Methods

The script supports the following partitioning strategies (passed via `--partition_method` argument):

1. **random**: Randomly split the dataset into training, validation, and test sets, using default `train_test_split` function from sklearn. The split is stratified based on class labels to ensure each set has a representative distribution of classes in each split. The script with default arguments is implemented in `create_partition_random.sh` file, where creates a `processed_data/partition_random` with 70% training, 10% validation, and 20% test data.

> **NOTE**: For each split a JSON file with dataset statistics (mean, std, min, max) will be saved with the name `partition_method_<method>_stats.json` (e.g. `partition_method_random_stats.json`).