from deeprock.main import benchmark
from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone
from pathlib import Path
import torch

def main():
    backbone = DeepLabV3Backbone(pretrained=False)
    task = "faults:thebe"
    data_dir = "/home/otavio.napoli/projects/seismic-datasets/data/"
    logs_dir = "/home/otavio.napoli/projects/seismic-datasets/deeprock-logs/logs/deeplab_aspp_pretrain_fullft"
    benchmark(
        backbone=backbone,
        task=task,
        data_dir=Path(data_dir),
        logs_dir=Path(logs_dir),
        prediction_head="aspp",
        backbone_adapter=None,
        epochs=1,
        learning_rate=1e-4,
        optimizer=torch.optim.Adam,
        model_resolution=16,
        channels=3,
        accelerator="gpu",
        freeze_backbone=True,
        norm="znorm",
        devices=1,
        progress_bar_refresh_rate=50,
        stages="evaluate"
    )
    

if __name__ == "__main__":
    main()