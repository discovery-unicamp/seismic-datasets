# Foundational Model Seismic Datasets

This repository contains a collection of scripts used to process and generate seismic data datasets, with the goal of training foundational models. Also, some example notebooks are provided to demonstrate how to train models using these datasets.

## Requirements
The repository contains a `requirements.txt` file listing the necessary Python packages for processing the data and training models. You may install them using pip:

```bash
pip install -r requirements.txt
```

or using conda:

```bash
conda create -f environment.yml
```

## Available Datasets and Tasks

Currently we have 4 seismic datasets:

- **LANDMASS1**:    F3 Netherlands patch dataset for seismic structure classification tasks (multi-class classification).
- **SEAM-AI**:      AICrowd SEAM-AI dataset for semantic segmentation tasks (multi-class segmentation).
- **Thebe**:        Thebe dataset for fault segmentation (binary segmentation).
- **TGS**:          TGS dataset for salt segmentation (binary segmentation).

### Repository Structure

```
seismic-datasets/
├── data/
│   └── tasks/
│       ├── classification/
│       │   └── landmass1/
│               ├── process.py
│               ├── README.md
│       │       ├── original_data/
│       │       │   └── LANDMASS1/
│       │       └── processed_data/
│       │           └── partition_method_random/
│       │               ├── test/
│       │               │   ├── data/
│       │               │   └── label/
│       │               ├── train/
│       │               │   ├── data/
│       │               │   └── label/
│       │               └── val/
│       │                   ├── data/
│       │                   └── label/
│       ├── facies_segmentation/
│       │   └── aicrowd_seamai/
│               ├── process.py
│               ├── README.md
│       │       ├── figures/
│       │       │   └── partition_method_end/
│       │       ├── original_data/
│       │       │   ├── data_train.npy
│       │       │   └── labels_train.npy
│       │       └── processed_data/
│       │           └── partition_method_end/
│       │               ├── test/
│       │               │   ├── data/
│       │               │   └── label/
│       │               ├── train/
│       │               │   ├── data/
│       │               │   └── label/
│       │               └── val/
│       │                   ├── data/
│       │                   └── label/
│       ├── fault_segmentation/
│       │   └── thebe/
│               ├── process.py
│               ├── README.md
│       │       ├── figures/
│       │       │   └── partition_method_predefined/
│       │       ├── original_data/
│       │       │   └── Thebe_npz/
│       │       ├── processed/
│       │       │   ├── test/
│       │       │   │   ├── data/
│       │       │   │   └── label/
│       │       │   ├── train/
│       │       │   │   ├── data/
│       │       │   │   └── label/
│       │       │   └── val/
│       │       │       ├── data/
│       │       │       └── label/
│       │       └── processed_data/
│       │           └── partition_method_predefined/
│       │               ├── test/
│       │               │   ├── data/
│       │               │   └── label/
│       │               ├── train/
│       │               │   ├── data/
│       │               │   └── label/
│       │               └── val/
│       │                   ├── data/
│       │                   └── label/
│       └── salt_body_segmentation/
│           └── tgs/
│               ├── process.py
│               ├── README.md
│               ├── original_data/
│               │   └── tgs/
│               └── processed_data/
│                   └── partition_method_random/
│                       ├── test/
│                       │   ├── data/
│                       │   └── label/
│                       ├── train/
│                       │   ├── data/
│                       │   └── label/
│                       └── val/
│                           ├── data/
│                           └── label/
└── notebooks/
    ├── train_classification_landmass.ipynb
    ├── train_facies_seamai.ipynb
    ├── train_fault_thebe.ipynb
    └── train_salt_tgs.ipynb
```


The `data/` directory contains the datasets organized by tasks and dataset names. Each dataset has its own `original_data/` folder containing the raw data files, and a `processed_data/` folder where the processed data is stored in a structured format suitable for training models. 
Inside each dataset folder, there is a `process.py` script that handles the data processing, and a `README.md` file with instructions on how to download and process the data. 

The `notebooks/` directory contains example Jupyter notebooks demonstrating how to load the processed datasets and train models for each task, using DeeplabV3 as reference architecture

### Conventions

- All datasets are organized under `data/tasks/<task_name>/<dataset_name>/`.
- Each dataset folder contains:
  - `process.py`: Script to process the raw data.
  - `README.md`: Instructions for downloading and processing the data.
  - `original_data/`: Folder to place the raw data files (initially empty, users need to download the data).
  - `processed_data/`: Folder where the processed data will be saved after running the processing script.
- The processed data is further organized by partitioning method (e.g., `partition_method_random/`, `partition_method_predefined/`, etc.), and within each partitioning method, data is split into `train/`, `val/`, and `test/` sets, each containing `data/` and `label/` subfolders.
- The samples are saved in `.npy` format for easy loading with NumPy.

## Contributing

### Adding New Datasets (or Tasks)

If you would like to contribute by adding a new seismic dataset, please follow the structure outlined above. Create a new folder under `data/tasks/` for your dataset, and include the necessary scripts and documentation. Use the existing datasets as a reference for organization and coding style.

Every dataset should include:
- A `process.py` script to handle data loading and processing.
- A `README.md` file with clear instructions on how to download the original data and run the processing script.
- An `original_data/` folder (initially empty) where users can place the raw data files.
- A `processed_data/` folder where the processed data will be saved.

> **NOTE**: `original_data/` and `processed_data/` folders are included in .gitignore to avoid committing large files to the repository. Users will need to download the original data and run the processing scripts locally.

### Adding New Partition Methods

Each dataset may have different ways to partition the data into training, validation, and test sets. Some of them are predefined by the dataset authors, while others can be created using random splits or spatial splits. Check the `README.md` file in each dataset folder for available partitioning methods.
If you want to add a new partitioning method, you can modify the `process.py` script in the respective dataset folder. Make sure to document the new method in the `README.md` file at ``Supported Partitioning Methods`` section. 

The new partitioning method should be passed as an argument to the `process.py` script (e.g., `--partition_method <method_name>`), and the processed data should be saved in a corresponding folder under `processed_data/` (e.g., `partition_method_<method_name>/`).


### Adding new Example Notebooks

If you would like to add a new example notebook demonstrating how to train a model using one of the datasets, please create a new Jupyter notebook in the `notebooks/` directory. Use the existing notebooks as a reference for structure and coding style. Try to keep the notebooks concise and focused on a specific task or model architecture and as similar as possible to the existing ones in order to maintain consistency. 

If possible:
- Try using same readers
- Try using same transforms (whenever possible)
- Try using the same Pytorch Lightning Trainer settings and metrics

>**NOTE**: The example notebooks are intended to be simple and easy to follow, showing that the datasets can be used to train models (as simple as it could be). They may not include advanced techniques or optimizations. Thus, use default settings for models, training, and evaluation as much as possible. Feel free to create more advanced notebooks in a separate repository if needed.