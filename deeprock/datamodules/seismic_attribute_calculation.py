from pathlib import Path
from typing import Literal, Optional, Tuple

import torch
from minerva.transforms.transform import CastTo, TransformPipeline


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.metrics import compute_binary_segmentation_metrics
from deeprock.utils.data import NumpyFolderReader


class MSEWithSqueeze(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = torch.nn.MSELoss()

    def forward(self, input, target):
        # Squeeze the channel dimension if it exists
        if input.dim() == 4 and input.size(1) == 1:
            input = input.squeeze(1)
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)
        return self.mse(input, target)


class SeismicAttributeDataModule(DeepRockDataModule):
    AVAILABLE_DATASETS = {
        "F3": {
            "partition": "partition_method_test_predefined_val_last",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([CastTo("float32")]),
            "out_channels": 1,
        }
    }
    norm_label = False
    task = "seismic_attribute_calculation"
    task_type = "regression"

    def __init__(
        self,
        root_dir: Path,
        dataset: str,
        attribute: str,
        patch_size: Optional[Tuple[int, int]] = None,
        model_resolution: Optional[int] = None,
        norm: Optional[Literal["znorm", "clipnorm"]] = None,
        channels: Optional[int] = 3,
        partition: Optional[str] = None,
        batch_size: int = 8,
        seed: int = 42,
    ):
        super().__init__(
            root_dir,
            dataset,
            patch_size,
            model_resolution,
            norm,
            channels,
            partition,
            batch_size,
            seed,
        )
        self.attribute = attribute

    @property
    def label_relpath(self) -> Path:
        return Path("attributes") / self.attribute

    @classmethod
    def metrics(cls):
        return compute_binary_segmentation_metrics
