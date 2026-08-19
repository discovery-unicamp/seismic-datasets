Quickstart Guide
================

This guide walks through evaluating your first backbone on the DeepRock benchmark in under 5 minutes.

Step 1: Dataset Directory Layout
--------------------------------

Ensure your datasets directory is structured according to the processed DeepRock convention:

.. code-block:: text

   /path/to/deeprock_datasets/
   └── processed/
       ├── channel_identification/
       │   └── cigChannel/
       │       └── partition_method_random/
       │           ├── train/
       │           ├── val/
       │           └── test/
       ├── facies/
       │   └── aicrowd_seamai/
       │       └── partition_method_test_first/
       ├── faults/
       │   └── thebe/
       │       └── partition_method_predefined/
       ├── salt/
       │   └── tgs/
       │       └── partition_method_random/
       ├── seismic_attribute_calculation/
       │   └── F3/
       │       └── partition_method_test_predefined_val_last/
       └── super_resolution/
           └── seismic_super_resolution/
               └── partition_method_random/

Step 2: Choose a Task and Backbone
----------------------------------

DeepRock supports 8 distinct task configurations:

.. list-table::
   :widths: 35 25 40
   :header-rows: 1

   * - Task Key
     - Type
     - Description
   * - ``"salt:tgs"``
     - Binary
     - TGS Salt dome boundary segmentation
   * - ``"faults:thebe"``
     - Binary
     - Fault detection on Thebe panels (BSDS metrics)
   * - ``"facies:aicrowd_seamai"``
     - Multi-class
     - 6-class seismic facies segmentation
   * - ``"binary_channel_identification:cigChannel"``
     - Binary
     - Binary seismic channel identification
   * - ``"channel_identification:cigChannel"``
     - Multi-class
     - Multi-class seismic channel identification
   * - ``"seismic_attribute_computation:F3:envelope"``
     - Regression
     - Instantaneous envelope attribute computation
   * - ``"seismic_attribute_computation:F3:semblance"``
     - Regression
     - Semblance attribute computation
   * - ``"super_resolution:seismic_super_resolution"``
     - Regression
     - 2x seismic super-resolution enhancement

Step 3: Run the Benchmark
-------------------------

Here is a minimal script evaluating a ResNet-based backbone on the TGS Salt dataset:

.. code-block:: python

   import torch
   from pathlib import Path
   from deeprock import benchmark
   from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone

   # 1. Define paths
   data_dir = Path("/path/to/deeprock_datasets")
   logs_dir = Path("./benchmark_output")

   # 2. Instantiate backbone
   backbone = DeepLabV3Backbone(pretrained=False)

   # 3. Call benchmark
   benchmark(
       backbone=backbone,
       task="salt:tgs",
       data_dir=data_dir,
       logs_dir=logs_dir,
       prediction_head="aspp",        # Options: "linear", "mlp", "aspp", "pup"
       epochs=15,
       learning_rate=1e-4,
       optimizer=torch.optim.Adam,
       freeze_backbone=False,         # False = fine-tune, True = linear probe
       norm="znorm",                  # Per-sample instance z-score normalization
       channels=3,                    # Model input channels
       accelerator="gpu",
       devices=1,
       stages="train+evaluate",
   )

Step 4: Inspecting Outputs & Checkpoints
----------------------------------------

During and after execution, DeepRock organizes experiment logs in:

.. code-block:: text

   benchmark_output/
   └── salt/
       └── tgs/
           └── 0/                           # Execution ID
               ├── checkpoints/
               │   ├── best-val-epoch=12-step=1560-val_loss=0.2314.ckpt
               │   ├── best-train-epoch=14-step=1820-train_loss=0.1982.ckpt
               │   └── last.ckpt
               ├── 0/
               │   └── train/
               │       └── metrics.csv      # Step and epoch level training metrics
               ├── evaluate/
               │   ├── best_val/
               │   │   ├── metrics.csv      # Best-val test set evaluation
               │   │   └── th_search.json   # Decision threshold search curves
               │   └── last/
               │       └── metrics.csv
               ├── TRAIN_DONE               # Completion marker
               └── EVALUATE_DONE            # Completion marker
