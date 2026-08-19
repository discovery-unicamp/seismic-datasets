Tutorial: Evaluating Custom Backbones
=====================================

This tutorial guides you through benchmarking custom neural network architectures, novel foundation models, or non-standard feature extractors.

1. Defining a Custom Backbone
-----------------------------

A custom backbone can be any :class:`torch.nn.Module`.

.. code-block:: python

   import torch
   import torch.nn as nn

   class MyCustomSeismicBackbone(nn.Module):
       """Custom multi-scale seismic feature extractor."""
       def __init__(self, in_channels=1, base_dim=64):
           super().__init__()
           self.stage1 = nn.Sequential(
               nn.Conv2d(in_channels, base_dim, kernel_size=7, stride=2, padding=3),
               nn.BatchNorm2d(base_dim),
               nn.GELU(),
           )
           self.stage2 = nn.Sequential(
               nn.Conv2d(base_dim, base_dim * 2, kernel_size=3, stride=2, padding=1),
               nn.BatchNorm2d(base_dim * 2),
               nn.GELU(),
           )
           self.stage3 = nn.Sequential(
               nn.Conv2d(base_dim * 2, base_dim * 4, kernel_size=3, stride=2, padding=1),
               nn.BatchNorm2d(base_dim * 4),
               nn.GELU(),
           )

       def forward(self, x):
           x1 = self.stage1(x) # [B, 64, H/2, W/2]
           x2 = self.stage2(x1) # [B, 128, H/4, W/4]
           x3 = self.stage3(x2) # [B, 256, H/8, W/8]
           return x3

2. Validating Compatibility with ``dry_run=True``
-------------------------------------------------

Before launching large-scale training jobs, use ``dry_run=True``. This runs meta-tensor shape checks through PyTorch's ``meta`` device, verifying that feature dimensions match the prediction head in milliseconds without allocating GPU memory or loading dataset files:

.. code-block:: python

   from deeprock import benchmark

   backbone = MyCustomSeismicBackbone(in_channels=1, base_dim=64)

   # Dry run validation
   benchmark(
       backbone=backbone,
       task="salt:tgs",
       data_dir="/datasets/deeprock_datasets",
       logs_dir="./dry_run_test",
       prediction_head="aspp",
       channels=1,
       dry_run=True, # Validates instantiation & shapes, exits immediately
   )
   print("Dry run succeeded! Model and prediction head are fully compatible.")

3. Full Evaluation Script
-------------------------

Once verified, execute full training and evaluation:

.. code-block:: python

   import torch
   from pathlib import Path
   from deeprock import benchmark

   backbone = MyCustomSeismicBackbone(in_channels=1, base_dim=64)

   benchmark(
       backbone=backbone,
       task="salt:tgs",
       data_dir=Path("/datasets/deeprock_datasets"),
       logs_dir=Path("./experiments/custom_backbone"),
       prediction_head="aspp",
       epochs=25,
       learning_rate=3e-4,
       optimizer=torch.optim.AdamW,
       channels=1,
       norm="znorm",
       accelerator="gpu",
       devices=1,
       stages="train+evaluate",
       progress_bar_refresh_rate=20,
   )
