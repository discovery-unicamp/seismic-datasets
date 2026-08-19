===================================
DeepRock Benchmark Documentation
===================================

**DeepRock** is a comprehensive, standardized benchmarking framework for evaluating representation quality, transferability, and task performance of deep learning backbones and Seismic Foundation Models (SFMs) across geophysical downstream applications.

The entire benchmarking workflow is unified behind a single entrypoint: :func:`deeprock.benchmark`.

.. image:: https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white
   :alt: PyTorch
.. image:: https://img.shields.io/badge/Lightning-792EE5?logo=lightning&logoColor=white
   :alt: PyTorch Lightning
.. image:: https://img.shields.io/badge/Domain-Geophysics%20%26%20Seismology-007ACC
   :alt: Domain

----

Key Features
------------

* **Single Unified Entrypoint**: Simple programmatic call via :func:`deeprock.benchmark` or CLI execution via ``python -m deeprock.cli``.
* **Standardized Backbone-Adapter-Head Paradigm**: Evaluate any PyTorch neural network (:class:`torch.nn.Module`) whether CNN, Vision Transformer (ViT), or Foundation Model using linear probing or full fine-tuning.
* **Diverse Geophysical Tasks**:
  
  * **Channel Identification** (CIG Channel - Binary & Multi-class Segmentation)
  * **Facies Classification** (AI Crowd SEAM AI - 6-Class Structural Segmentation)
  * **Fault Detection** (Thebe - Binary Segmentation with BSDS Edge Boundary Benchmark)
  * **Salt Dome Delineation** (TGS Salt - Binary Segmentation with 10-Threshold TGS-IoU)
  * **Seismic Attribute Computation** (F3 Envelope & Semblance - Regression)
  * **Seismic Super-Resolution** (2x Resolution Enhancement - MS-SSIM + L1 Loss)

* **Plug-and-Play Prediction Heads**: Pre-integrated heads including :class:`~deeprock.prediction_heads.linear.LinearSegmentationHead`, :class:`~deeprock.prediction_heads.mlp.MLPSegmentationHead`, :class:`~deeprock.prediction_heads.aspp.DeepLabV3ASPP`, and :class:`~deeprock.prediction_heads.setr_pup.SETR_PUP`.
* **Rigorous Evaluation Protocols**: Validation decision-threshold sweeps for binary tasks, Berkeley Segmentation Dataset (BSDS) ODS/OIS/AP metrics for fault boundaries, and multi-scale SSIM / PSNR metrics for regression.
* **Data-Efficiency Subsets**: Few-shot evaluation via :class:`~deeprock.datamodules.subsets.RandomSubset`, :class:`~deeprock.datamodules.subsets.BinaryTreeSubset`, and :class:`~deeprock.datamodules.subsets.FirstNSubset`.

Quick Example
-------------

.. code-block:: python

   import torch
   from deeprock import benchmark
   from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone

   # 1. Instantiate your backbone feature extractor
   backbone = DeepLabV3Backbone(pretrained=False)

   # 2. Run the standardized benchmark on a chosen task
   benchmark(
       backbone=backbone,
       task="salt:tgs",
       data_dir="/datasets/deeprock_datasets",
       logs_dir="./benchmark_logs",
       prediction_head="aspp",
       epochs=20,
       learning_rate=1e-4,
       channels=3,
       norm="znorm",
       accelerator="gpu",
       devices=1,
       stages="train+evaluate",
   )

Documentation Outline
---------------------

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Core Concepts

   concepts/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials & Examples

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
