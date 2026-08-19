Tutorial: Command-Line Interface (CLI) Usage
==============================================

DeepRock includes a CLI powered by `jsonargparse <https://jsonargparse.readthedocs.io/>`_, allowing you to run benchmarks from the terminal or dispatch runs with YAML configuration files.

Basic CLI Invocation
--------------------

You can run benchmarks using ``python -m deeprock.cli``:

.. code-block:: bash

   python -m deeprock.cli \
     --backbone "class_path: minerva.models.nets.image.deeplabv3.DeepLabV3Backbone" \
     --task "salt:tgs" \
     --data_dir "/datasets/deeprock_datasets" \
     --logs_dir "./cli_benchmark_logs" \
     --prediction_head "aspp" \
     --epochs 15 \
     --learning_rate 1e-4 \
     --norm "znorm" \
     --accelerator "gpu" \
     --devices 1

Using YAML Configuration Files
------------------------------

To manage complex benchmark experiments reproducibly, define your arguments in a YAML file:

.. code-block:: yaml

   # config_facies_vit.yaml
   backbone:
     class_path: minerva.models.ssl.dinov2.DinoV2
     init_args:
       arch: "vit_small"
       patch_size: 14

   task: "facies:aicrowd_seamai"
   data_dir: "/datasets/deeprock_datasets"
   logs_dir: "./cli_benchmark_logs"
   prediction_head: "pup"
   backbone_adapter: "deeprock.adapters.vit.vit_adapter"
   model_resolution: 14
   epochs: 25
   learning_rate: [1e-5, 1e-3]
   norm: "znorm"
   channels: 3
   accelerator: "gpu"
   devices: 1
   stages: "train+evaluate"

Run the experiment via:

.. code-block:: bash

   python -m deeprock.cli --config config_facies_vit.yaml

Viewing CLI Help & Options
--------------------------

To inspect all available CLI arguments and defaults:

.. code-block:: bash

   python -m deeprock.cli --help
