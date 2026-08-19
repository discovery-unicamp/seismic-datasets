Data Modules & Subsets
======================

Data Modules & Datasets
-----------------------

.. autoclass:: deeprock.datamodules.base.DeepRockDataModule
   :members:
   :show-inheritance:

.. autoclass:: deeprock.datamodules.base.DeepRockDataset
   :members:
   :show-inheritance:

.. autofunction:: deeprock.datamodules.base.collate_fn

Subset Samplers
---------------

.. autoclass:: deeprock.datamodules.subsets.RandomSubset
   :members:
   :show-inheritance:

.. autoclass:: deeprock.datamodules.subsets.BinaryTreeSubset
   :members:
   :show-inheritance:

.. autoclass:: deeprock.datamodules.subsets.FirstNSubset
   :members:
   :show-inheritance:

.. autoclass:: deeprock.datamodules.subsets.StratifiedSubset
   :members:
   :show-inheritance:

.. autofunction:: deeprock.datamodules.subsets.build_indices
