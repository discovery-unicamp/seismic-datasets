Tutorial: Multi-Task Benchmarking Suite
========================================

To rigorously benchmark a foundation model across the entire geophysical domain, DeepRock can be looped across all 8 tasks automatically.

Automated Multi-Task Benchmark Script
-------------------------------------

The following script iterates over all registered tasks, handles completion skipping via ``skip_completed=True``, and logs results into structured directories:

.. code-block:: python

   import torch
   from pathlib import Path
   import pandas as pd
   from deeprock import benchmark
   from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone

   # All available DeepRock benchmark tasks
   TASKS = [
       "salt:tgs",
       "faults:thebe",
       "facies:aicrowd_seamai",
       "binary_channel_identification:cigChannel",
       "channel_identification:cigChannel",
       "seismic_attribute_computation:F3:envelope",
       "seismic_attribute_computation:F3:semblance",
       "super_resolution:seismic_super_resolution",
   ]

   def run_benchmark_suite(
       backbone_builder,
       model_name: str,
       data_dir: Path,
       output_dir: Path,
       num_epochs: int = 20,
       devices: int = 1,
   ):
       output_dir = output_dir / model_name
       output_dir.mkdir(parents=True, exist_ok=True)

       print(f"=== Starting Multi-Task Benchmark Suite for {model_name} ===")

       for task in TASKS:
           print(f"\n---> Running Task: {task}")
           backbone = backbone_builder()

           try:
               benchmark(
                   backbone=backbone,
                   task=task,
                   data_dir=data_dir,
                   logs_dir=output_dir,
                   prediction_head="aspp",
                   epochs=num_epochs,
                   learning_rate=1e-4,
                   channels=3,
                   norm="znorm",
                   accelerator="gpu",
                   devices=devices,
                   skip_completed=True, # Resume safely if interrupted
                   stages="train+evaluate",
               )
               print(f"Task {task} finished successfully!")
           except Exception as e:
               print(f"Error executing task {task}: {e}")

   if __name__ == "__main__":
       data_dir = Path("/home/shared/deeprock_datasets")
       output_dir = Path("./benchmark_suite_results")

       # Example backbone builder
       def build_backbone():
           return DeepLabV3Backbone(pretrained=False)

       run_benchmark_suite(
           backbone_builder=build_backbone,
           model_name="deeplabv3_baseline",
           data_dir=data_dir,
           output_dir=output_dir,
           num_epochs=15,
       )

Collecting & Aggregating Benchmark Results
------------------------------------------

Once all tasks complete, you can aggregate the evaluation metrics into a single summary table:

.. code-block:: python

   import os
   from pathlib import Path
   import pandas as pd

   def aggregate_results(logs_dir: Path):
       records = []
       for metrics_file in logs_dir.glob("**/evaluate/best_val/metrics.csv"):
           task_path = metrics_file.relative_to(logs_dir).parts
           task_name = f"{task_path[0]}:{task_path[1]}"
           
           df = pd.read_csv(metrics_file)
           last_row = df.iloc[-1].to_dict()
           last_row["task"] = task_name
           records.append(last_row)

       summary_df = pd.DataFrame(records)
       summary_df.to_csv(logs_dir / "benchmark_summary.csv", index=False)
       print(summary_df)
       return summary_df
