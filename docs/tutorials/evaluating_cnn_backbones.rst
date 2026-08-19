Tutorial: Evaluating CNN Backbones
==================================

In this tutorial, we demonstrate how to benchmark Convolutional Neural Network (CNN) feature extractors (such as ResNet, ConvNeXt, and DeepLabV3) on DeepRock tasks.

Overview
--------

CNN backbones typically accept 2D/3D tensors and output multi-channel spatial feature maps :math:`[B, C_{\text{embed}}, H_p, W_p]`. Because their output is already 4D, **no adapter is needed** (``backbone_adapter=None``).

Step-by-Step Walkthrough
------------------------

1. Choosing or Creating the CNN Backbone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can evaluate any PyTorch CNN backbone. Ensure that any classification head (e.g. final linear layer) is removed or replaced with :class:`torch.nn.Identity`:

.. code-block:: python

   import torch
   import torch.nn as nn
   from torchvision.models import resnet50, ResNet50_Weights

   # Load ResNet-50 backbone
   weights = ResNet50_Weights.DEFAULT
   resnet = resnet50(weights=weights)

   # Strip average pooling and FC classification head
   backbone = nn.Sequential(*list(resnet.children())[:-2])
   # Output shape for [B, 3, 224, 224] is [B, 2048, 7, 7]

2. Input Channels & Normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Channels**: Pre-trained computer vision models usually expect 3-channel RGB images. Set ``channels=3`` in :func:`~deeprock.benchmark` to automatically repeat single-channel seismic amplitudes across 3 channels. If evaluating a native single-channel seismic CNN, set ``channels=1``.
* **Normalization**: Seismic amplitude distributions vary across surveys. Use ``norm="znorm"`` for instance-level zero-mean unit-variance scaling.

3. Running the Benchmark Script
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Here is the complete script evaluating ResNet-50 on the TGS Salt segmentation task:

.. code-block:: python

   import torch
   import torch.nn as nn
   from pathlib import Path
   from torchvision.models import resnet50, ResNet50_Weights
   from deeprock import benchmark

   def main():
       # 1. Prepare backbone
       weights = ResNet50_Weights.DEFAULT
       resnet = resnet50(weights=weights)
       backbone = nn.Sequential(*list(resnet.children())[:-2])

       # 2. Configure dataset paths
       data_dir = Path("/home/shared/deeprock_datasets")
       logs_dir = Path("./benchmark_experiments/resnet50")

       # 3. Execute benchmark
       benchmark(
           backbone=backbone,
           task="salt:tgs",
           data_dir=data_dir,
           logs_dir=logs_dir,
           prediction_head="aspp",        # ASPP aggregates multi-scale contextual features
           backbone_adapter=None,         # No adapter needed for standard 4D CNNs
           epochs=20,
           learning_rate=1e-4,
           optimizer=torch.optim.AdamW,
           freeze_backbone=False,         # Full fine-tuning
           norm="znorm",
           channels=3,
           accelerator="gpu",
           devices=1,
           execution_id=0,
           stages="train+evaluate",
       )

   if __name__ == "__main__":
       main()

4. Comparing Linear Probing vs. Fine-Tuning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To benchmark the raw quality of pre-trained weights without altering them:

.. code-block:: python

   # Linear probe (backbone frozen)
   benchmark(
       backbone=backbone,
       task="salt:tgs",
       data_dir=data_dir,
       logs_dir=logs_dir / "linear_probe",
       prediction_head="linear",
       freeze_backbone=True,
       learning_rate=1e-3, # Faster learning rate for linear head
       epochs=15,
       ...
   )

   # Full fine-tuning with differential learning rates
   benchmark(
       backbone=backbone,
       task="salt:tgs",
       data_dir=data_dir,
       logs_dir=logs_dir / "fine_tune",
       prediction_head="aspp",
       freeze_backbone=False,
       learning_rate=(1e-5, 1e-3), # (backbone_lr, head_lr)
       epochs=20,
       ...
   )
