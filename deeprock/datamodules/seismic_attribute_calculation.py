from pathlib import Path
from typing import Literal, Optional, Tuple

import torch
from minerva.transforms.transform import CastTo, TransformPipeline


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader


class SeismicAttributeDataModule(DeepRockDataModule):
    task = "seismic_attribute_calculation"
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
