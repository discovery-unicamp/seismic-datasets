# Seismic Attribute Calculation Dataset

This folder contains scripts to process Parihaka dataset for seismic attribute calculation tasks. 
We use three attributes: envelope, GLCM Dissimilarity, and GST-3D azimuth. The dataset is composed of seismic data and corresponding attribute labels.

## Download Original Data

In order to process dataset you can download the original data and the respective attributes from the following links: XXX. The data is already partitioned into training and test sets.

```
original_data/
└── Parihaka.n/S1/
    ├── attributes/
    │   ├── envelope/
    │   │   ├── train/
    │   │   │   ├── 0.0.0
    │   │   │   └── ...
    │   │   ├── val/
    │   │   │   ├── 0.0.0
    │   │   │   └── ...
    │   │   └── test/
    │   │       ├── 0.0.0
    │   │       └── ...
    │   ├── glcmdissimilarity/
    │   │   ├── train/
    │   │   │   ├── 0.0.0
    │   │   │   └── ...
    │   │   ├── val/
    │   │   │   ├── 0.0.0
    │   │   │   └── ...   
    │   │   └── test/
    │   │       ├── 0.0.0
    │   │       └── ...
    │   └── gst3D-azm/
    │       ├── train/
    │       │   ├── 0.0.0
    │       │   └── ...
    │       ├── val/
    │       │   ├── 0.0.0
    │       │   └── ...
    │       └── test/
    │           ├── 0.0.0
    │           └── ...
    └── data/
        ├── train/
        │   ├── 0.0.0
        │   └── ...
        ├── val/
        │   ├── 0.0.0
        │   └── ...
        └── test/
            ├── 0.0.0
            └── ...
```

## Process Data

The data processing script is `process.py` as below:

```bash
python process.py \
    --data_dir original_data/Parihaka.n/S1/data/ \
    --attributes_dir original_data/Parihaka.n/S1/attributes/ \
    --output_dir processed_data \
    --partition_method predefined
```

The script will:
- Read seismic data from `data/` folder and corresponding attribute labels from `attributes/` folder for each attribute. Each file corresponds to a 3D cube (in zarr format)
- Calculate dataset statistics (mean, std, min, max) for each split (train/val/test) and for each attribute
- Iterate over first dimension of the 3D cubes to extract 2D slices and save them as `.npy` files
- Save splits into `processed_data/partition_method_<method>/` folder, where `<method>` is the partitioning method used (e.g. `predefined`). The data will be saved in `data/` subfolder and each attribute labels will be saved in separate subfolders under `attributes/` folder.


The data will be saved in the following structure:

```
processed_data/
├── partition_method_predefined_envelope_stats.json
├── partition_method_predefined_glcm_dissimilarity_stats.json
├── partition_method_predefined_gst_3d_azimuth_stats.json
└── partition_method_predefined/
    ├── data/
    │   ├── train/ 
    │   │   ├── 0000.npy
    │   │   └── ...
    │   ├── val/ 
    │   │   ├── 0000.npy
    │   │   └── ...
    │   └── test/
    │       ├── 0000.npy
    │       └── ...
    └── attributes/
        ├── envelope/
        │   ├── train/
        │   │   ├── 0000.npy
        │   │   └── ...
        │   ├── val/
        │   │   ├── 0000.npy
        │   │   └── ...
        │   └── test/
        │       ├── 0000.npy
        │       └── ...
        ├── glcmdissimilarity/
        │   ├── train/
        │   │   ├── 0000.npy
        │   │   └── ...
        │   ├── val/
        │   │   ├── 0000.npy
        │   │   └── ...
        │   └── test/
        │       ├── 0000.npy
        │       └── ...
        └── gst3D-azm/
            ├── train/
            │   ├── 0000.npy
            │   └── ...
            ├── val/
            │   ├── 0000.npy
            │   └── ...
            └── test/
                ├── 0000.npy
                └── ...
```

Same file name indicates that they are corresponding data and label. Labels are integer masks with the same shape as data.

> **Note**: No normalization is applied to the data. You can apply normalization during model training using the calculated statistics.

### Supported Partitioning Methods

The script supports the following partitioning strategies (passed via `--partition_method` argument):

1. **predefined**: All data is already partitioned into train/val/test sets in the original data. The script will use these predefined splits.

> **NOTE**: For each split a JSON file with dataset statistics (mean, std, min, max) will be saved with the name `partition_method_<method>_stats.json` (e.g. `partition_method_random_stats.json`).