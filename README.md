# Foundational Model Seismic Datasets

This repository contains a collection of scripts used to process and generate seismic datasets for various tasks such as classification and segmentation, used for training and evaluating foundational models in geophysics. The datasets are organized in a structured format, making it easy to load, preprocess, and utilize them for training machine learning models.



## Repository Structure

```
seismic-datasets/
├── LICENSE
├── README.md
├── data
│   ├── original
│   │   ├── aicrowd_seamai
│   │   │   ├── data_train.npy
│   │   │   └── labels_train.npy
│   │   ├── tgs
│   │   │   └── train
│   │   └── thebe
│   │       ├── test
│   │       ├── train
│   │       └── val
│   └── processed
│       ├── facies
│       │   └── aicrowd_seamai
│       ├── faults
│       │   └── thebe
│       └── salt
│           └── tgs
├── requirements.txt
├── tasks
│   ├── facies
│   │   └── aicrowd_seamai
│   │       ├── README.md
│   │       ├── create_dataset.py
│   │       ├── create_partition_test_first.sh
│   │       ├── examples
│   │       ├── figures
│   │       ├── plot_dataset.py
│   │       └── plot_some_samples.sh
│   ├── faults
│   │   └── thebe
│   │       ├── README.md
│   │       ├── create_dataset.py
│   │       ├── create_partition_predefined.sh
│   │       ├── plot_dataset.py
│   │       ├── plot_some_samples.sh
│   │       └── processed_data
│   └── salt
│       └── tgs
│           ├── README.md
│           ├── create_dataset.py
│           ├── create_partition_random.sh
│           ├── examples
│           ├── figures
│           ├── plot_dataset.py
│           └── plot_some_samples.sh
└── utils
    ├── __init__.py
    └── data.py
```

- `data/original/`: This directory is intended to store the original raw data for each dataset. The original data is not included in this repository, but instructions for downloading and organizing it are provided in the `README.md` files within each dataset folder under `tasks/`.
- `tasks/`: This directory contains subdirectories for each task (e.g., `facies`, `faults`, and `salt`), and within each task, there are subdirectories for each dataset (e.g., `aicrowd_seamai`, `thebe`, and `tgs`). Each dataset folder contains scripts for processing the data, creating partitions, plotting samples, and example notebooks for training models.

### Conventions

- The samples are saved in `.npy` format for easy loading with NumPy.

Each dataset is organized under `tasks/<task_name>/<dataset_name>/`. The `data/tasks` directory contains subdirectories for each task (e.g., `facies`, `faults`, and `salt`). Each task directory contains subdirectories for each dataset related to that task (e.g., `aicrowd_seamai`, `thebe`, and `tgs`).
Inside each dataset directory, there are scripts and folders for processing the data, including:
- `README.md`: Instructions for downloading and processing the data.
- `create_dataset.py`: Script that processes raw data and generates the structured dataset.
- `create_partition_*.sh`: (optional) Shell scripts to create specific data partitions. This is usually a convenience script that calls `create_dataset.py` with appropriate arguments.
- `plot_dataset.py`: (optional) Script that plots selected processed samples from train/val/test splits.
- `plot_some_samples.sh`: (optional) Shell script to generate quick visual checks by calling `plot_dataset.py`.
- `figures/`: (optional) A folder containing visualizations related to the dataset partitioning or samples.

## Requirements

Please refer to the `README.md` file in each dataset folder for instructions on how to download the original data. The original data should be placed in the `data/original` at root level, following the structure specified in each dataset's `README.md` file.

The original data is not included in this repository, but is available in the following locations:

- Discovery cluster: `/home/shared/deeprock_datasets/`

Once you have the original data, you can run the processing scripts to generate the processed datasets. You can run the processing scripts on your local machine or on the Discovery cluster, using the provided Docker image for a consistent environment.

### Using VSCode Remote Containers

1. Clone this repository to your machine.
2. Open the repository folder in VSCode.
3. Edit `.devcontainer/devcontainer.json` in order to mount the folder where you have the original data (`mounts` key). For instance, the following line mounts the `deeprock_datasets` folder in the Discovery cluster to the container, allowing you to access the original data from within the container (at `data/`). Make sure to adjust the source path according to where you have the original data on your machine.

```json
"mounts": ["source=/home/shared/deeprock_datasets/,target=${containerWorkspaceFolder}/data/,type=bind,readonly"],
```

4. If you have the Remote - Containers extension installed, you should see a prompt to reopen the folder in a container. Click "Reopen in Container". This will build the Docker image defined in the `.devcontainer` folder and open a new VSCode window connected to the container.
5. In the terminal of the VSCode window connected to the container, you can navigate to the dataset folders and run the processing scripts as described in each dataset's `README.md` file. The processed data will be saved in the `processed_data/` folder within each dataset directory.
6. Examples for executing deep learning models are located under `examples/` folder inside each dataset directory, as notebooks. You can run these notebooks in the same container environment to train and evaluate models on the processed datasets.

>**NOTE**: The example notebooks are intended to be simple and easy to follow, showing that the datasets can be used to train models (as simple as it could be). They may not include advanced techniques or optimizations. Thus, use default settings for models, training, and evaluation as much as possible. Feel free to create more advanced notebooks in a separate repository if needed.

## Processing Steps

To process a dataset, follow these steps:
1. Navigate to the dataset directory. For example, for the TGS dataset:
   ```bash
   cd tasks/salt/tgs
   ```
2. Check `README.md` file for instructions of processing the data. This usually involves running the `create_dataset.py` script with appropriate arguments. For convenience, we also provide shell scripts that call `create_dataset.py` with the correct arguments for different partitioning methods. You can run the shell script directly to generate the processed data. For instance, for TGS dataset with random partitioning method:
   ```bash
   bash create_partition_random.sh
   ```
3. The processed data will be saved in the `processed_data/` folder within the dataset directory, organized by partitioning method (e.g., `partition_method_random/`) and by train/val/test splits.


## Tasks and Datasets

| Task | Dataset | Folder | Train Example | Sample Example |
|---|---|---|---|---|
| Facies Segmentation | AIcrowd SEAM-AI | `tasks/facies/aicrowd_seamai` | [train_deeplabv3.ipynb](tasks/facies/aicrowd_seamai/examples/train_deeplabv3.ipynb) | ![AIcrowd SEAM-AI sample](tasks/facies/aicrowd_seamai/figures/selected_samples/train_xl_000.png) |
| Fault Segmentation | Thebe | `tasks/faults/thebe` | [train_deeplabv3.ipynb](tasks/faults/thebe/examples/train_deeplabv3.ipynb) | ![Thebe sample](tasks/faults/thebe/figures/selected_samples/train_0001_0000_0624_0048.png) |
| Salt Segmentation | TGS | `tasks/salt/tgs` | [train_deeplabv3.ipynb](tasks/salt/tgs/examples/train_deeplabv3.ipynb) | ![TGS sample](tasks/salt/tgs/figures/selected_samples/train_019afb4b4e.png) |


### Facies Segmentation (Multi-class Segmentation)

This task focuses on multi-class semantic segmentation of seismic images, where each pixel is assigned a seismic facies label. Seismic facies segmentation requires modeling both fine-grained textural characteristics and large-scale stratigraphic context, as facies boundaries are often laterally continuous and extend over long spatial ranges within the seismic volume.

For this task, we use the AIcrowd SEAM-AI dataset [1], which comprises a three-dimensional seismic volume with corresponding facies annotations. Although the dataset provides one training volume and two test volumes, only the training volume contains labels and is therefore used in this work. To enable supervised learning and evaluation for downstream tasks, the labeled volume is deterministically partitioned along the crossline direction into three contiguous subsets, following the same partitioning strategy adopted by Tolstaya and Egorov [2].
The first block of crosslines (200 crosslines) is assigned to the test set, followed by a validation block of 51 crosslines, while the remaining crosslines are used for training.

Two-dimensional slices are extracted from the three-dimensional volume and stored as NumPy arrays. The training set includes both inline and crossline slices, whereas the validation and test sets contain only crossline slices in order to reduce spatial leakage between splits. No additional filtering, normalization, or data augmentation is applied during preprocessing.


### Fault Segmentation (Binary Segmentation)

This task addresses binary semantic segmentation of seismic data, with the objective of identifying fault structures within seismic images. Fault segmentation requires sensitivity to subtle reflector discontinuities and localized structural offsets, and is particularly challenging due to severe class imbalance and the often weak and discontinuous seismic signatures of faults.

For this task, we use the Thebe dataset [3], a publicly available benchmark specifically designed for seismic fault detection. The dataset consists of nine labeled seismic volumes for training, two for validation, and three for testing, following a predefined and fixed data split. Each volume is accompanied by a three-dimensional binary fault annotation.

We adopt a preprocessing pipeline similar to that of An et al. [4], in which the 3D seismic volumes are sliced along the first spatial direction to generate two-dimensional sections. From each section, patches of size $96 \times 96$ pixels are extracted using a stride of 48 pixels in both spatial dimensions. To mitigate class imbalance, we only keep patches containing at least 3% fault pixels, while patches dominated by background are discarded. 
No additional preprocessing is applied, and all extracted patches are stored as individual NumPy arrays within a standardized directory structure. 


### Salt Segmentation (Binary Segmentation)

This task consists of binary semantic segmentation of seismic images, where the objective is to assign each pixel to either a salt body or the surrounding sediment. It is a dense prediction problem that requires learning spatially coherent representations capable of capturing strong impedance contrasts, sharp boundaries, and complex salt geometries, which are known to distort seismic wave propagation.

The TGS Salt Identification Challenge dataset [5] is a widely used benchmark for salt body segmentation, originally released as part of a Kaggle competition. It consists of seismic images paired with binary masks that indicate the presence of salt bodies. The original dataset includes 4000 labeled training images and a separate set of unlabeled test images.

Since our benchmark focuses on supervised learning for downstream tasks, we utilize only the labeled portion of the dataset and construct our own training, validation, and test splits.
Specifically, the dataset comprises 4000 samples of size $101 \times 101$ pixels, which are randomly partitioned into training, validation, and test sets following an 70\%/10\%/20\% split, respectively. We adopted the random split since the dataset is not volumetric and does not contain spatially contiguous samples.
No additional preprocessing is performed, and both images and masks are stored in NumPy format for efficient data loading. 


## References

```
[1] AICrowd SEAM AI. Seismic facies identification challenge, 2020.
[2] Ekaterina Tolstaya and Anton Egorov. Deep learning for automated seismic facies classification. Interpretation,
10(2):SC31–SC40, 2022.
[3] Yu An, Jiulin Guo, Qing Ye, Conrad Childs, John Walsh, and Ruihai Dong. A gigabyte interpreted seismic dataset
for automatic fault recognition. Data in Brief, 37:107219, 2021.
[4] Yu An, Jiulin Guo, Qing Ye, Conrad Childs, John Walsh, and Ruihai Dong. Deep convolutional neural network
for automatic fault recognition from 3d seismic datasets. Computers & Geosciences, 153:104776, 2021.
[5] TGS. Tgs salt identification challenge, segment salt deposits beneath the earth’s surface, 2021
```