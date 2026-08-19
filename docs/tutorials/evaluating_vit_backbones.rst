Tutorial: Evaluating Vision Transformer (ViT) Backbones
=======================================================

Vision Transformers (ViTs) and Masked Autoencoder Seismic Foundation Models (SFMs) process seismic data as patch token sequences. This tutorial demonstrates how to benchmark ViT backbones using DeepRock's adapter system.

Overview
--------

ViT models output 1D sequence tokens :math:`[B, N, D]`. DeepRock uses :func:`~deeprock.adapters.vit.vit_adapter` to extract patch representations and reshape them into 4D spatial feature maps :math:`[B, D, H_p, W_p]`.

Key ViT Configuration Parameters:
* ``model_resolution``: Set to the backbone's patch size (e.g., ``14`` for ViT-B/14, ``16`` for ViT-B/16). Inputs are automatically padded to multiples of this size.
* ``backbone_adapter``: Pass :func:`~deeprock.adapters.vit.vit_adapter`.
* ``prediction_head``: ``"pup"`` (Progressive Upsampling) or ``"aspp"`` work exceptionally well with ViT features.

Complete Example: DINOv2 / ViT-B Backbone
-----------------------------------------

.. code-block:: python

   import torch
   from pathlib import Path
   from deeprock import benchmark
   from deeprock.adapters.vit import vit_adapter

   def main():
       # 1. Load pre-trained ViT model (e.g., DINOv2 from torch.hub)
       vit_backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
       # Set patch_size attribute if not already present
       vit_backbone.patch_size = 14

       data_dir = Path("/home/shared/deeprock_datasets")
       logs_dir = Path("./benchmark_experiments/dinov2_vits14")

       # 2. Benchmark on 6-class Facies Classification (SEAM AI)
       benchmark(
           backbone=vit_backbone,
           task="facies:aicrowd_seamai",
           data_dir=data_dir,
           logs_dir=logs_dir,
           prediction_head="pup",         # SETR-PUP progressive upsampler
           backbone_adapter=vit_adapter,  # Maps ViT tokens to 4D spatial maps
           model_resolution=14,           # Patch size = 14
           channels=3,
           norm="znorm",
           epochs=25,
           learning_rate=(1e-5, 1e-3),    # Low lr for backbone, high lr for PUP head
           freeze_backbone=False,
           accelerator="gpu",
           devices=1,
           execution_id=0,
           stages="train+evaluate",
       )

   if __name__ == "__main__":
       main()

Evaluating Seismic Foundation Models (SFMs)
-------------------------------------------

For domain-specific pre-trained Seismic Foundation Models (e.g., models trained on self-supervised seismic reconstruction):

.. code-block:: python

   from minerva.models.ssl.dinov2 import DinoV2
   from deeprock import benchmark
   from deeprock.adapters.vit import vit_adapter

   # Instantiate SFM backbone from checkpoint
   sfm_model = DinoV2.load_from_checkpoint("/checkpoints/sfm_pretrain.ckpt")
   sfm_backbone = sfm_model.model
   sfm_backbone.patch_size = 16

   # Benchmark across seismic fault detection
   benchmark(
       backbone=sfm_backbone,
       task="faults:thebe",
       data_dir="/datasets/deeprock_datasets",
       logs_dir="./benchmark_experiments/sfm_faults",
       prediction_head="aspp",
       backbone_adapter=vit_adapter,
       model_resolution=16,
       channels=1,                     # Native single-channel seismic foundation model
       norm="znorm",
       epochs=20,
       learning_rate=1e-4,
       accelerator="gpu",
       devices=1,
   )
