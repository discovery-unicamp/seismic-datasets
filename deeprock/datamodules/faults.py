from minerva.transforms.transform import CastTo, TransformPipeline

import torch

from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.metrics import compute_binary_segmentation_metrics
from deeprock.utils.data import NumpyPatchReader


class FaultsDataModule(DeepRockDataModule):
    AVAILABLE_DATASETS = {
        "thebe": {
            "partition": "partition_method_predefined",
            "readers": {
                "train": ((NumpyPatchReader, dict()), (NumpyPatchReader, dict())),
                "test": ((NumpyPatchReader, dict()), (NumpyPatchReader, dict())),
                "val": ((NumpyPatchReader, dict()), (NumpyPatchReader, dict())),
            },
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([CastTo("int64")]),
            "out_channels": 1,
        }
    }
    norm_label = False
    task = "faults"
    task_type = "segmentation"

    def get_dataset(self, stage):
        if stage != "test":
            self.patch_size = None
        else:
            self.patch_size = (96, 96)
        return super().get_dataset(stage)

    
    @classmethod
    def metrics(cls):
        return compute_binary_segmentation_metrics
    
    @classmethod
    def loss(cls):
        return BCEWithLogitsLossUnsqueezedTarget()
    

class BCEWithLogitsLossUnsqueezedTarget(torch.nn.Module):
    """
    BCEWithLogitsLoss with unsqueezed targets (Wrapper class).  
    This is needed because the model outputs a tensor of shape (B, 1, H, W) for binary segmentation,
    but the labels are of shape (B, H, W).
    Thus, we need to unsqueeze the targets to match the shape of the inputs before computing the loss.
    """
    def __init__(self):
        super().__init__()
        self.loss_fn = torch.nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        # Unsqueeze targets to add a channel dimension
        targets = targets.unsqueeze(1).float()  # Shape: (B, 1, H, W)
        return self.loss_fn(inputs, targets)
