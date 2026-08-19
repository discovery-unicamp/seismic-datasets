Subset Sampling & Few-Shot Evaluation
=======================================

DeepRock allows evaluating backbones under constrained data regimes (few-shot learning and data efficiency curves) using deterministic and stochastic subset samplers.

Supported Subset Samplers
-------------------------

.. list-table::
   :widths: 25 35 40
   :header-rows: 1

   * - Sampler
     - Class
     - Selection Strategy
   * - ``"random"``
     - :class:`~deeprock.datamodules.subsets.RandomSubset`
     - Uniform random sampling without replacement (supports seed)
   * - ``"binary_tree"``
     - :class:`~deeprock.datamodules.subsets.BinaryTreeSubset`
     - Recursive binary tree index traversal (evenly spaced across seismic survey)
   * - ``"first_n"``
     - :class:`~deeprock.datamodules.subsets.FirstNSubset`
     - First :math:`N` contiguous slices or panels

Why Use Binary Tree Sampling?
-----------------------------

In 3D seismic survey datasets (such as F3 or SEAM AI), consecutive slices exhibit high spatial correlation. Selecting consecutive slices (first :math:`N`) results in redundant training data from a single survey corner.

:class:`~deeprock.datamodules.subsets.BinaryTreeSubset` recursively selects midpoints of intervals, ensuring that a subset of size :math:`N` is maximally dispersed across the entire survey volume regardless of :math:`N`.

Usage in Benchmark
------------------

To evaluate a backbone with only 50 training samples:

.. code-block:: python

   from deeprock import benchmark

   benchmark(
       backbone=my_backbone,
       task="salt:tgs",
       data_dir=data_dir,
       logs_dir=logs_dir,
       subset_type="binary_tree",
       subset_size=50,
       drop_last_train=False, # Keep full batch even if small
       epochs=30,
       ...
   )
