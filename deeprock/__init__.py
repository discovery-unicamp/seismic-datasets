"""DeepRock Benchmark Library.

DeepRock is a benchmarking framework designed for evaluating foundation models
and deep learning neural network backbones across standardized seismic interpretation
and geophysical downstream tasks.

The library's primary entrypoint is the :func:`~deeprock.benchmark` function, which
coordinates dataset loading, backbone adaptation, prediction head initialization,
model training with PyTorch Lightning, validation threshold tuning, and multi-metric
evaluation.

Quick Example
-------------
>>> import torch
>>> from deeprock import benchmark
>>> from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone
>>>
>>> backbone = DeepLabV3Backbone(pretrained=False)
>>> benchmark(
...     backbone=backbone,
...     task="salt:tgs",
...     data_dir="/path/to/deeprock_datasets",
...     logs_dir="./benchmark_logs",
...     prediction_head="aspp",
...     epochs=10,
...     learning_rate=1e-4,
...     channels=3,
...     norm="znorm",
...     accelerator="gpu",
...     devices=1,
... )
"""

from deeprock.main import benchmark

__all__ = ["benchmark"]
