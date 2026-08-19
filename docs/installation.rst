Installation
============

This section describes how to install and set up the DeepRock benchmark library and its dependencies.

Prerequisites
-------------

* Python 3.10, 3.11, or 3.12
* PyTorch >= 2.0 with CUDA support (for GPU acceleration)
* PyTorch Lightning >= 2.0
* Minerva ML toolkit (``minerva-ml``)

Environment Setup with Conda
----------------------------

We recommend using a dedicated conda environment:

.. code-block:: bash

   # Create and activate environment
   conda create -n deeprock python=3.12 -y
   conda activate deeprock

   # Install PyTorch (adjust CUDA version to your system)
   conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y

   # Install core dependencies
   pip install lightning torchmetrics torchvision jsonargparse pandas numpy scipy matplotlib

   # Install repository requirements
   pip install -r requirements.txt

Installing DeepRock
-------------------

To install the DeepRock library in editable mode within your active environment:

.. code-block:: bash

   cd /path/to/seismic-datasets
   pip install -e .

Alternatively, ensure that the repository root is included in your ``PYTHONPATH``:

.. code-block:: bash

   export PYTHONPATH="/path/to/seismic-datasets:$PYTHONPATH"

Apptainer / Singularity Container Execution
-------------------------------------------

For HPC and high-performance cluster environments, DeepRock can be executed using Apptainer / Singularity container images:

.. code-block:: bash

   apptainer exec --nv \
     -B /home/shared/deeprock_datasets/ \
     --env PYTHONPATH=$(pwd) \
     /home/shared/singularity/amd64/deeprock/slim/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif \
     python -u test_deeprock.py

Verifying Installation
----------------------

Verify your installation by running a quick Python check:

.. code-block:: python

   import deeprock
   from deeprock import benchmark

   print("DeepRock benchmark ready!")
