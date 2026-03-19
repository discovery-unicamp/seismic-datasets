# Foundational Model Seismic Datasets

This repository contains a collection of scripts used to process and generate seismic datasets for various tasks such as classification and segmentation, used for training and evaluating foundational models in geophysics. The datasets are organized in a structured format, making it easy to load, preprocess, and utilize them for training machine learning models.


## Table of Contents

- [Available Datasets and Tasks](#available-datasets-and-tasks)
   - [Repository Structure](#repository-structure)
   - [Conventions](#conventions)
- [Processing Datasets](#processing-datasets)
   - [Requirements](#requirements)
   - [Processing Steps](#processing-steps)
   - [Summary](#summary)
- [Processed Dataset Details and Usage](#processed-dataset-details-and-usage)
   - [LANDMASS1](#landmass1)
   - [AICrowd SEAM-AI](#aicrowd-seam-ai)
   - [Thebe](#thebe)
   - [TGS](#tgs)
   - [SEAM-AI for Regression](#seam-ai-for-regression)
- [Contributing](#contributing)

## Available Datasets and Tasks

Currently we have 7 different datasets for 5 different tasks:

- **LANDMASS1**:    F3 Netherlands patch dataset for seismic structure classification tasks (multi-class classification).
- **AICrowd SEAM-AI**:      AICrowd SEAM-AI dataset for semantic segmentation tasks (multi-class segmentation).
- **Thebe**:        Thebe dataset for fault segmentation (binary segmentation).
- **TGS**:          TGS dataset for salt segmentation (binary segmentation).
- **SEAM-AI for Regression**: SEAM-AI dataset with seismic attributes for regression tasks.


### Repository Structure

```
.
├── LICENSE
├── README.md
├── data
│   └── tasks
│       ├── classification
│       │   └── landmass1
│       │       ├── README.md
│       │       ├── create_partition_random.sh
│       │       ├── original_data
│       │       │   └── LANDMASS1/
│       │       ├── process.py
│       │       └── processed_data
│       │           ├── partition_method_random
│       │           │   ├── test
│       │           │   ├── train
│       │           │   └── val
│       │           └── partition_method_random_stats.json
│       ├── facies_segmentation
│       │   └── aicrowd_seamai
│       │       ├── README.md
│       │       ├── create_partition_end.sh
│       │       ├── figures
│       │       ├── original_data/
│       │       │   ├── data_train.npy
│       │       │   └── labels_train.npy
│       │       ├── create_dataset.py
│       │       ├── plot_dataset.py
│       │       └── processed_data
│       │           ├── partition_method_end
│       │           │   ├── test
│       │           │   ├── train
│       │           │   └── val
│       │           └── partition_method_end_stats.json
│       ├── fault_segmentation
│       │   └── thebe
│       │       ├── README.md
│       │       ├── create_partition_predefined.sh
│       │       ├── figures
│       │       ├── original_data
│       │       │   └── Thebe_npz/
│       │       ├── create_dataset.py
│       │       ├── plot_dataset.py
│       │       └── processed_data
│       │           └── partition_method_predefined
│       │               ├── partition_method_predefined_stats.json
│       │               ├── test
│       │               ├── train
│       │               └── val
│       ├── regression
│       │   └── parihaka_n_S1_attributes
│       │       ├── README.md
│       │       ├── create_partition_predefined.sh
│       │       ├── figures
│       │       ├── original_data
│       │       │   └── Parihaka_n_S1/
│       │       ├── process.py
│       │       └── processed_data
│       │           └── partition_method_predefined
│       │               ├── attributes
│       │               │   ├── envelope
│       │               │   │   ├── test
│       │               │   │   ├── train
│       │               │   │   └── val
│       │               │   ├── glcmdissimilarity
│       │               │   │   ├── test
│       │               │   │   ├── train
│       │               │   │   └── val
│       │               │   └── gst3D-azm
│       │               │       ├── test
│       │               │       ├── train
│       │               │       └── val
│       │               ├── data
│       │               │   ├── test
│       │               │   ├── train
│       │               │   └── val
│       │               ├── partition_method_predefined_envelope_stats.json
│       │               ├── partition_method_predefined_glcmdissimilarity_stats.json
│       │               └── partition_method_predefined_gst3D-azm_stats.json
│       └── salt_body_segmentation
│           └── tgs
│               ├── README.md
│               ├── create_partition_random.sh
│               ├── original_data
│               │   └── tgs/
│               ├── create_dataset.py
│               ├── plot_dataset.py
│               └── processed_data
│                   └── partition_method_random
│                       ├── partition_method_random_stats.json
│                       ├── test
│                       │   ├── data
│                       │   └── label
│                       ├── train
│                       │   ├── data
│                       │   └── label
│                       └── val
│                           ├── data
│                           └── label
├── environment.yml
└── notebooks

```

### Conventions

- The samples are saved in `.npy` format for easy loading with NumPy.

Each dataset is organized under `data/tasks/<task_name>/<dataset_name>/`. The `data/tasks` directory contains subdirectories for each task (e.g., `classification`, `facies_segmentation`, `fault_segmentation`, `regression`, `salt_body_segmentation`). Each task directory contains subdirectories for each dataset related to that task (e.g., `landmass1`, `aicrowd_seamai`, `thebe`, `parihaka_n_S1_attributes`, `tgs`).
Inside each dataset directory, there are scripts and folders for processing the data, including:
- `README.md`: Instructions for downloading and processing the data.
- `create_dataset.py`: Script that processes raw data and generates the structured dataset.
- `plot_dataset.py`: (optional) Script that plots selected processed samples from train/val/test splits.
- `original_data/`: A folder where users can place the raw data files (initially empty, users need to download the data, or link to the data source).
- `processed_data/`: A folder where the processed data will be saved after running the processing script. Usually organized by partitioning method (e.g., `partition_method_random/`, `partition_method_predefined/`, etc.), and within each partitioning method, data is split into `train/`, `val/`, and `test/` sets, each containing `data/` and `label/` subfolders. Data samples are usually saved in `.npy` format, one file per sample.
- `processed_data/*.json`: (optional) JSON files containing statistics about the processed data, such as the number of samples in each partition, min, max, mean, and standard deviation of the data values and labels.
- `create_partition_*.sh`: (optional) Shell scripts to create specific data partitions. This is usually a convenience script that calls `create_dataset.py` with appropriate arguments.
- `plot_some_samples.sh`: (optional) Shell script to generate quick visual checks by calling `plot_dataset.py`.
- `figures/`: (optional) A folder containing visualizations related to the dataset partitioning or samples.

## Processing Datasets

### Requirements
The repository contains a `requirements.txt` file listing the necessary Python packages for processing the data and training models. You may install them using pip:

```bash
pip install -r requirements.txt
```

or using conda:

```bash
conda create -f environment.yml
```

### Processing Steps

To process a dataset, follow these steps:
1. Navigate to the dataset directory. For example, for the LANDMASS1 dataset:
   ```bash
   cd data/tasks/classification/landmass1
   ```
2. Download the original data and place it in the `original_data/` folder as per the instructions in the `README.md` file.
3. Run the `create_dataset.py` script to generate the processed data. You can use the provided shell script for convenience:
   ```bash
   bash create_partition_random.sh
   ```


### Summary

### Dataset Summary

| Dataset    | Task           | Partition Method(s)           | Readme                                                                                          | Usage Example |
|------------|----------------|------------------------------|-------------------------------------------------------------------------------------------------|--------------|
| LANDMASS1  | Classification | Random                       | [data/tasks/classification/landmass1/README.md](data/tasks/classification/landmass1/README.md)  | See [Example Code](#landmass1) |
| SEAM-AI    | Segmentation   | [End](https://arxiv.org/html/2408.12396v1) | [data/tasks/facies_segmentation/aicrowd_seamai/README.md](data/tasks/facies_segmentation/aicrowd_seamai/README.md) | See [Example Code](#aicrowd-seam-ai) |
| Thebe      | Segmentation   | Predefined                   | [data/tasks/fault_segmentation/thebe/README.md](data/tasks/fault_segmentation/thebe/README.md)  | See [Example Code](#thebe) |
| Parihaka   | Regression     | Predefined                   | [data/tasks/regression/parihaka_n_S1_attributes/README.md](data/tasks/regression/parihaka_n_S1_attributes/README.md) | See [Example Code](#seam-ai-for-regression) |
| TGS        | Segmentation   | Random                       | [data/tasks/salt_body_segmentation/tgs/README.md](data/tasks/salt_body_segmentation/tgs/README.md) | See [Example Code](#tgs) |

For usage instructions and code examples, refer to the "Example Code" section under each dataset below.


## Processed Dataset Details and Usage

We provide a quick overview of each dataset and how to construct a torch dataset for each of them. We rely on `minerva` library to read the data. You may install it via pip:

```bash
pip install minerva-ml
```

Check the minerva documentation for more details [here](https://discovery-unicamp.github.io/Minerva/index.html).


### LANDMASS1

README FILE: [data/tasks/classification/landmass1/README.md](data/tasks/classification/landmass1/README.md)

LANDMASS1 is a seismic dataset derived from the F3 block in the Netherlands North Sea. It consists of images of seismic patches, each labeled with one of four classes representing different geological structures: "chaotic", "fault", "horizon", and "salt dome". The dataset is designed for multi-class classification tasks.


#### Partitioning Method: Random Split

Statistics file: [data/tasks/classification/landmass1/processed_data/partition_method_random_stats.json](data/tasks/classification/landmass1/processed_data/partition_method_random_stats.json)

Original LANDMASS1 dataset contains patches extracted from the F3 block. Each patch is a PNG image inside a class folder, with file name being a unique identifier, which we cannot known from where it was extracted. Thus, we perform a random split of the dataset into training, validation, and test sets. We use 70% of the data for training, 10% for validation, and 20% for testing, in a stratified manner to ensure that each class is proportionally represented in each set.


Below is an example of how to create a PyTorch dataset and a lightning Data Module using the processed LANDMASS1 data with the random partitioning method. We show how to create the training dataset. The validation and test datasets can be created in a similar manner by changing the paths accordingly.


##### Example Code

```python
from minerva.data.data_modules.base import MinervaDataModule
from minerva.data.datasets.supervised_dataset import SimpleDataset
from minerva.data.readers.numpy_reader import NumpyFolderReader
from minerva.data.readers.text_reader import TextReader
from minerva.transforms.transform import TransformPipeline, Unsqueeze, Repeat, CastTo


data_reader = NumpyFolderReader(
      path="data/tasks/classification/landmass1/processed_data/partition_method_random/train/data",
      sort_method=["text"],
)

data_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      Repeat(axis=0, n_repetitions=3),    # Repeat the single channel 3 times to create a 3-channel input
      CastTo(dtype="float32"),            # Convert to float32
])

label_reader = TextReader(
      path="data/tasks/classification/landmass1/processed_data/partition_method_random/train/label",
      sort_method=["text"],
)

label_transforms = TransformPipeline([
      CastTo(dtype="int64"),              # Convert to int64
])

train_dataset = SimpleDataset(
      readers=[data_reader, label_reader],
      transforms=[data_transforms, label_transforms],
)


print(dataset)


data_module = MinervaDataModule(
      train_dataset=train_dataset,
      val_dataset=None,   
      test_dataset=None,
      batch_size=4,
      num_workers=4,
      drop_last=True,
      name="landmass1_random_partitioned"
)

print(data_module)  # Check the data module details
```


Minerva also supports creating datasets using configuration files. Below is the equivalent configuration file for the above code.
We first create a YAML file, for instance `landmass1_random_config.yaml`, with the following content:


```yaml
class_path: minerva.data.data_modules.base.MinervaDataModule
init_args:
   #################################################################
   # METADATA
   #################################################################
   name: landmass1_random_partitioned
   batch_size: 4
   num_workers: 4
   drop_last: true

   ###############################################################
   # TRAIN DATASET
   ###############################################################
   train_dataset: 
   class_path: minerva.data.datasets.supervised_dataset.SimpleDataset
   init_args:
      readers:
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/classification/landmass1/processed_data/partition_method_random/train/data"
            sort_method: ["text"]
         - class_path: spfm_extra.data.text_reader.TextReader
         init_args:
            path: "data/tasks/classification/landmass1/processed_data/partition_method_random/train/label"
            sort_method: ["text"]
      transforms:
         # For READER #0
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: spfm_extra.transforms.normalization.InstanceNormalization
               init_args: {}
               - class_path: minerva.transforms.transform.Repeat
               init_args:
                  axis: 0
                  n_repetitions: 3
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "float32"
         # For READER #1
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "int64"
```

Then, you can create the dataset using Minerva's `instantiate_cls` method:

```python
from minerva.utils.instantiators import instantiate_cls
from minerva.data.data_modules.base import MinervaDataModule

config_path = "landmass1_random_config.yaml"
data_module = instantiate_cls(MinervaDataModule, config_path)
print(data_module)  # Check the data module details
```

### AICrowd SEAM-AI


README FILE: [data/tasks/facies_segmentation/aicrowd_seamai/README.md](data/tasks/facies_segmentation/aicrowd_seamai/README.md)

The AICrowd SEAM-AI dataset is a seismic facies segmentation dataset derived from the SEAM Phase 1 model. It consists of 3D seismic volumes along with corresponding facies labels, which classify different geological features within the seismic data. The dataset is designed for multi-class segmentation tasks, where each voxel in the seismic volume is assigned a facies label.

#### Partitioning Method: End Split

Statistics file: [data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_method_end_stats.json](data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_method_end_stats.json)


This partitioning is the same implemented by Guo *et al.* in their work [here](https://arxiv.org/html/2408.12396v1). The original data is a 3D volume of size (590x1006x782). We split the data along the inline direction (first dimension) into training, validation, and test sets. The first 225 even inlines (0, 2, 4, ..., 448) are used for training, the next 25 even inlines (450, 452, ..., 498) are used for validation, and the last 45 even inlines (500, 502, ..., 588) are used for testing. 

##### Example Slice

Below is an example slice of the training data and label at inline 112.

![Train Data and Label Slice 112](data/tasks/facies_segmentation/aicrowd_seamai/figures/partition_method_end/train_data_label_slice_112.png)


##### Example Code

Below is an example of how to create a PyTorch dataset using the processed AICrowd SEAM-AI data with the end partitioning method

```python
from minerva.data.data_modules.base import MinervaDataModule
from minerva.data.datasets.supervised_dataset import SimpleDataset
from minerva.data.readers.numpy_reader import NumpyFolderReader
from minerva.data.readers.text_reader import TextReader
from minerva.transforms.transform import TransformPipeline, Unsqueeze, Repeat, CastTo


data_reader = NumpyFolderReader(
      path="data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_method_end/train/data",
      sort_method=["text", "numeric"],
      delimiter="_",
      key_index=[0, 1],
)

data_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      Repeat(axis=0, n_repetitions=3),    # Repeat the single channel 3 times to create a 3-channel input
      CastTo(dtype="float32"),            # Convert to float32
])

label_reader = NumpyFolderReader(
      path="data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_method_end/train/label",
      sort_method=["text", "numeric"],
      delimiter="_",
      key_index=[0, 1],
)

label_transforms = TransformPipeline([
      CastTo(dtype="int64"),              # Convert to int64
])

train_dataset = SimpleDataset(
      readers=[data_reader, label_reader],
      transforms=[data_transforms, label_transforms],
)

print(dataset)

data_module = MinervaDataModule(
      train_dataset=train_dataset,
      val_dataset=None,   
      test_dataset=None,
      batch_size=4,
      num_workers=4,
      drop_last=True,
      name="aicrowd_seamai_end"
)
print(data_module)  # Check the data module details
```

Minerva also supports creating datasets using configuration files. Below is the equivalent configuration file for the above code. We first create a YAML file, for instance `aicrowd_seamai_end_config.yaml`, with the following content:

```yaml
class_path: minerva.data.data_modules.base.MinervaDataModule
init_args:
   #################################################################
   # METADATA
   #################################################################
   name: aicrowd_seamai_end
   batch_size: 4
   num_workers: 4
   drop_last: true

   ###############################################################
   # TRAIN DATASET
   ###############################################################
   train_dataset: 
   class_path: minerva.data.datasets.supervised_dataset.SimpleDataset
   init_args:
      readers:
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_method_end/train/data"
            sort_method: ["text", "numeric"]
            delimiter: "_"
            key_index: [0, 1]
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/facies_segmentation/aicrowd_seamai/processed_data/partition_method_end/train/label"
            sort_method: ["text", "numeric"]
            delimiter: "_"
            key_index: [0, 1]
```

Then, you can create the dataset using Minerva's `instantiate_cls` method:

```python
from minerva.utils.instantiators import instantiate_cls
from minerva.data.data_modules.base import MinervaDataModule

config_path = "aicrowd_seamai_end_config.yaml"
data_module = instantiate_cls(MinervaDataModule, config_path)
print(data_module)  # Check the data module details
```


### Thebe

README FILE: [data/tasks/fault_segmentation/thebe/README.md](data/tasks/fault_segmentation/thebe/README.md)

The Thebe dataset is a seismic fault segmentation dataset derived from the Thebe field in the North Sea. It consists of 3D seismic volumes along with corresponding fault labels, which indicate the presence of faults within the seismic data. The dataset is designed for binary segmentation tasks, where each voxel in the seismic volume is classified as either "fault" or "non-fault".

#### Partitioning Method: Predefined Split

Statistics file: [data/tasks/fault_segmentation/thebe/processed_data/partition_method_predefined/partition_method_predefined_stats.json](data/tasks/fault_segmentation/thebe/processed_data/partition_method_predefined/partition_method_predefined_stats.json)

The original Thebe is a collection of 3D seismic volumes, already split into training, validation, and test sets by the dataset authors. We maintain this predefined split for our processing. We process each volume individually, extracting 2D slices along the inline direction (first dimension) to create our dataset. Each slice is paired with its corresponding fault label slice.

##### Example Slice

Below is an example slice of the training data and label:

![Train Data and Label Slice 6 0000](data/tasks/fault_segmentation/thebe/figures/partition_method_predefined/train_data_label_slice_6_0000.png)


##### Example Code


Below is an example of how to create a PyTorch dataset using the processed Thebe data with the predefined partitioning method

```python
from minerva.data.data_modules.base import MinervaDataModule
from minerva.data.datasets.supervised_dataset import SimpleDataset
from minerva.data.readers.numpy_reader import NumpyFolderReader
from minerva.transforms.transform import TransformPipeline, Unsqueeze, Repeat, CastTo

data_reader = NumpyFolderReader(
      path="data/tasks/fault_segmentation/thebe/processed_data/partition_method_predefined/train/data",
      sort_method=["text"],
)

data_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      Repeat(axis=0, n_repetitions=3),    # Repeat the single channel 3 times to create a 3-channel input   
      CastTo(dtype="float32"),            # Convert to float32
])

label_reader = NumpyFolderReader(
      path="data/tasks/fault_segmentation/thebe/processed_data/partition_method_predefined/train/label",
      sort_method=["text"],
)

label_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      CastTo(dtype="int64"),              # Convert to int64
])

train_dataset = SimpleDataset(
      readers=[data_reader, label_reader],
      transforms=[data_transforms, label_transforms],
)

print(dataset)

data_module = MinervaDataModule(
      train_dataset=train_dataset,
      val_dataset=None,   
      test_dataset=None,
      batch_size=2,
      num_workers=4,
      drop_last=True,
      name="thebe_processed"
)
print(data_module)  # Check the data module details

```

Minerva also supports creating datasets using configuration files. Below is the equivalent configuration file for the above code. We first create a YAML file, for instance `thebe_predefined_config.yaml`, with the following content:

```yaml
class_path: minerva.data.data_modules.base.MinervaDataModule
init_args:
   #################################################################
   # METADATA
   #################################################################
   name: thebe_processed
   batch_size: 2
   num_workers: 4
   drop_last: true

   ###############################################################
   # TRAIN DATASET
   ###############################################################
   train_dataset: 
   class_path: minerva.data.datasets.supervised_dataset.SimpleDataset
   init_args:
      readers:
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/fault_segmentation/thebe/processed_data/partition_method_predefined/train/data"
            sort_method: ["text"]
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/fault_segmentation/thebe/processed_data/partition_method_predefined/train/label"
            sort_method: ["text"]
      transforms:
         # For READER #0
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: spfm_extra.transforms.normalization.InstanceNormalization
               init_args: {}
               - class_path: minerva.transforms.transform.Repeat
               init_args:
                  axis: 0
                  n_repetitions: 3
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "float32"
         # For READER #1
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "int64"
```

Then, you can create the dataset using Minerva's `instantiate_cls` method:

```python
from minerva.utils.instantiators import instantiate_cls
from minerva.data.data_modules.base import MinervaDataModule
config_path = "thebe_predefined_config.yaml"
data_module = instantiate_cls(MinervaDataModule, config_path)
print(data_module)  # Check the data module details
```

### TGS

README FILE: [data/tasks/salt_body_segmentation/tgs/README.md](data/tasks/salt_body_segmentation/tgs/README.md)

The TGS Salt Body Segmentation dataset is a seismic segmentation dataset derived from the TGS Salt Identification Challenge on Kaggle. It consists of 2D seismic images along with corresponding binary masks that indicate the presence of salt bodies within the seismic data. The dataset is designed for binary segmentation tasks, where each pixel in the seismic image is classified as either "salt" or "non-salt".

#### Partitioning Method: Random Split

Statistics file: [data/tasks/salt_body_segmentation/tgs/processed_data/partition_method_random_stats.json](data/tasks/salt_body_segmentation/tgs/processed_data/partition_method_random_stats.json)

Alghtough the original TGS dataset provides a training set and a test set, the test set does not have labels. Thus, we perform a random split of the training dataset into training, validation, and test sets. We use 70% of the data for training, 10% for validation, and 20% for testing.

##### Example Code

Below is an example of how to create a PyTorch dataset using the processed TGS data with the random partitioning method

```python
from minerva.data.data_modules.base import MinervaDataModule
from minerva.data.datasets.supervised_dataset import SimpleDataset
from minerva.data.readers.numpy_reader import NumpyFolderReader
from minerva.transforms.transform import TransformPipeline, Unsqueeze, Repeat, CastTo

data_reader = NumpyFolderReader(
      path="data/tasks/salt_body_segmentation/tgs/processed_data/partition_method_random/train/data",
      sort_method=["text"],
)

data_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      Repeat(axis=0, n_repetitions=3),    # Repeat the single channel 3 times to create a 3-channel input   
      CastTo(dtype="float32"),            # Convert to float32
])

label_reader = NumpyFolderReader(
      path="data/tasks/salt_body_segmentation/tgs/processed_data/partition_method_random/train/label",
      sort_method=["text"],
)

label_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      CastTo(dtype="int64"),              # Convert to int64
])

train_dataset = SimpleDataset(
      readers=[data_reader, label_reader],
      transforms=[data_transforms, label_transforms],
)

print(dataset)

data_module = MinervaDataModule(
      train_dataset=train_dataset,
      val_dataset=None,   
      test_dataset=None,
      batch_size=2,
      num_workers=4,
      drop_last=True,
      name="tgs_partition_random"
)
print(data_module)  # Check the data module details
```

Minerva also supports creating datasets using configuration files. Below is the equivalent configuration file for the above code. We first create a YAML file, for instance `tgs_random_config.yaml`, with the following content:


```yaml
class_path: minerva.data.data_modules.base.MinervaDataModule
init_args:
   #################################################################
   # METADATA
   #################################################################
   name: tgs_partition_random
   batch_size: 2
   num_workers: 4
   drop_last: true

   ###############################################################
   # TRAIN DATASET
   ###############################################################
   train_dataset: 
   class_path: minerva.data.datasets.supervised_dataset.SimpleDataset
   init_args:
      readers:
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/salt_body_segmentation/tgs/processed_data/partition_method_random/train/data"
            sort_method: ["text"]
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/salt_body_segmentation/tgs/processed_data/partition_method_random/train/label"
            sort_method: ["text"]
      transforms:
         # For READER #0
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: spfm_extra.transforms.normalization.InstanceNormalization
               init_args: {}
               - class_path: minerva.transforms.transform.Repeat
               init_args:
                  axis: 0
                  n_repetitions: 3
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "float32"
         # For READER #1
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "int64"
```

Then, you can create the dataset using Minerva's `instantiate_cls` method:

```python
from minerva.utils.instantiators import instantiate_cls
from minerva.data.data_modules.base import MinervaDataModule
config_path = "tgs_random_config.yaml"
data_module = instantiate_cls(MinervaDataModule, config_path)
print(data_module)  # Check the data module details
```

### SEAM-AI for Regression

README FILE: [data/tasks/regression/parihaka_n_S1_attributes/README.md](data/tasks/regression/parihaka_n_S1_attributes/README.md)


In this dataset, we provide seismic seam-ai data (from segy, not AICrowd) along with three different seismic attributes: envelope, glcmdissimilarity, and gst3D-azm. These attributes are commonly used in seismic interpretation and analysis and was calculated using [DASF](https://github.com/discovery-unicamp/dasf-core) framework. The dataset is designed for regression tasks, where the goal is to predict the attribute values from the seismic data.


#### Partitioning Method: Predefined Split

- Statistics file for envelope: [data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/partition_method_predefined_envelope_stats.json](data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/partition_method_predefined_envelope_stats.json)

- Statistics file for glcmdissimilarity: [data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/partition_method_predefined_glcmdissimilarity_stats.json](data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/partition_method_predefined_glcmdissimilarity_stats.json)

- Statistics file for gst3D-azm: [data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/partition_method_predefined_gst3D-azm_stats.json](data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/partition_method_predefined_gst3D-azm_stats.json)


The original Parihaka n_S1 dataset is a 3D seismic volume, already split into training, validation, and test sets by XXX. We maintain this predefined split for our processing. We process each volume individually, extracting 2D slices along the inline direction (first dimension) to create our dataset. Each slice is paired with its corresponding attribute label slice.


##### Example Slice

Below is an example slice of the training data and label for envelope attribute:

![Train Data and Label Slice 323](data/tasks/regression/parihaka_n_S1_attributes/figures/partition_method_predefined/envelope/train_data_label_slice_0323.png)


For glcmdissimilarity attribute:

![Train Data and Label Slice 323](data/tasks/regression/parihaka_n_S1_attributes/figures/partition_method_predefined/glcmdissimilarity/train_data_label_slice_0323.png)

For gst3D-azm attribute:

![Train Data and Label Slice 323](data/tasks/regression/parihaka_n_S1_attributes/figures/partition_method_predefined/gst3D-azm/train_data_label_slice_0323.png)

##### Example Code

Below is an example of how to create a PyTorch dataset using the processed Parihaka n_S1 data with the predefined partitioning method for envelope attribute. You can create similar datasets for the other attributes by changing the paths accordingly.

```python
from minerva.data.data_modules.base import MinervaDataModule
from minerva.data.datasets.supervised_dataset import SimpleDataset
from minerva.data.readers.numpy_reader import NumpyFolderReader
from minerva.transforms.transform import TransformPipeline, Unsqueeze, Repeat, CastTo

data_reader = NumpyFolderReader(
      path="data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/data/train",
      sort_method=["text"],
)

data_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      Repeat(axis=0, n_repetitions=3),    # Repeat the single channel 3 times to create a 3-channel input   
      CastTo(dtype="float32"),            # Convert to float32
])

label_reader = NumpyFolderReader(
      path="data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/attributes/envelope/train",
      sort_method=["text"],
)

label_transforms = TransformPipeline([
      Unsqueeze(axis=0),                  # Input is (H,W). This adds channel dimension: (1,H,W)
      CastTo(dtype="float32"),            # Convert to float32
])

train_dataset = SimpleDataset(
      readers=[data_reader, label_reader],
      transforms=[data_transforms, label_transforms],
)

print(dataset)

data_module = MinervaDataModule(
      train_dataset=train_dataset,
      val_dataset=None,   
      test_dataset=None,
      batch_size=2,
      num_workers=4,
      drop_last=True,
      name="parihaka_n_s1_envelope"
)
print(data_module)  # Check the data module details
```

Minerva also supports creating datasets using configuration files. Below is the equivalent configuration file for the above code. We first create a YAML file, for instance `parihaka_n_s1_envelope_predefined_config.yaml`, with the following content:

```yaml
class_path: minerva.data.data_modules.base.MinervaDataModule
init_args:
   #################################################################
   # METADATA
   #################################################################
   name: parihaka_n_s1_envelope
   batch_size: 2
   num_workers: 4
   drop_last: true

   ###############################################################
   # TRAIN DATASET
   ###############################################################
   train_dataset: 
   class_path: minerva.data.datasets.supervised_dataset.SimpleDataset
   init_args:
      readers:
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/data/train"
            sort_method: ["text"]
         - class_path: spfm_extra.data.numpy_reader.NumpyFolderReader
         init_args:
            path: "data/tasks/regression/parihaka_n_S1_attributes/processed_data/partition_method_predefined/attributes/envelope/train"
            sort_method: ["text"]
      transforms:
         # For READER #0
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: minerva.transforms.transform.Repeat
               init_args:
                  axis: 0
                  n_repetitions: 3
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "float32"
         # For READER #1
         - class_path: minerva.transforms.transform.TransformPipeline
         init_args:
            transforms:
               - class_path: minerva.transforms.transform.Unsqueeze
               init_args:
                  axis: 0
               - class_path: minerva.transforms.transform.CastTo
               init_args:
                  dtype: "float32"
```

And then, you can create the dataset using Minerva's `instantiate_cls` method:

```python
from minerva.utils.instantiators import instantiate_cls
from minerva.data.data_modules.base import MinervaDataModule
config_path = "parihaka_n_s1_envelope_predefined_config.yaml"
data_module = instantiate_cls(MinervaDataModule, config_path)
print(data_module)  # Check the data module details
```

## Contributing

### Adding New Datasets (or Tasks)

If you would like to contribute by adding a new seismic dataset, please follow the structure outlined above. Create a new folder under `data/tasks/` for your dataset, and include the necessary scripts and documentation. Use the existing datasets as a reference for organization and coding style.

Every dataset should include:
- A `create_dataset.py` script to handle data loading and processing.
- A `plot_dataset.py` script (or equivalent plotting helper) to visualize selected processed samples.
- A `README.md` file with clear instructions on how to download the original data and run the processing script.
- An `original_data/` folder (initially empty) where users can place the raw data files.
- A `processed_data/` folder where the processed data will be saved.

> **NOTE**: `original_data/` and `processed_data/` folders are included in .gitignore to avoid committing large files to the repository. Users will need to download the original data and run the processing scripts locally.

### Adding New Partition Methods

Each dataset may have different ways to partition the data into training, validation, and test sets. Some of them are predefined by the dataset authors, while others can be created using random splits or spatial splits. Check the `README.md` file in each dataset folder for available partitioning methods.
If you want to add a new partitioning method, you can modify the `create_dataset.py` script (or legacy `process.py` where still used) in the respective dataset folder. Make sure to document the new method in the `README.md` file at ``Supported Partitioning Methods`` section. 

The new partitioning method should be passed as an argument to the dataset creation script (e.g., `--partition_method <method_name>`), and the processed data should be saved in a corresponding folder under `processed_data/` (e.g., `partition_method_<method_name>/`).


### Adding new Example Notebooks

If you would like to add a new example notebook demonstrating how to train a model using one of the datasets, please create a new Jupyter notebook in the `notebooks/` directory. Use the existing notebooks as a reference for structure and coding style. Try to keep the notebooks concise and focused on a specific task or model architecture and as similar as possible to the existing ones in order to maintain consistency. 

If possible:
- Try using same readers
- Try using same transforms (whenever possible)
- Try using the same Pytorch Lightning Trainer settings and metrics

>**NOTE**: The example notebooks are intended to be simple and easy to follow, showing that the datasets can be used to train models (as simple as it could be). They may not include advanced techniques or optimizations. Thus, use default settings for models, training, and evaluation as much as possible. Feel free to create more advanced notebooks in a separate repository if needed.