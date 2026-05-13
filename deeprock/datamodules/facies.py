import numpy as np
import torch
from minerva.transforms.transform import CastTo, TransformPipeline
from torchmetrics import JaccardIndex, F1Score

from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader


class FaciesDataModule(DeepRockDataModule):
    AVAILABLE_DATASETS = {
        "aicrowd_seamai": {
            "partition": "partition_method_test_first",
            "readers": {
                "train": (
                    (
                        NumpyFolderReader,
                        dict(
                            sort_method=["text", "numeric"],
                            delimiter="_",
                            key_index=[0, 1],
                        ),
                    ),
                    (
                        NumpyFolderReader,
                        dict(
                            sort_method=["text", "numeric"],
                            delimiter="_",
                            key_index=[0, 1],
                        ),
                    ),
                ),
                "test": (
                    (
                        NumpyFolderReader,
                        dict(
                            sort_method=["text", "numeric"],
                            delimiter="_",
                            key_index=[0, 1],
                        ),
                    ),
                    (
                        NumpyFolderReader,
                        dict(
                            sort_method=["text", "numeric"],
                            delimiter="_",
                            key_index=[0, 1],
                        ),
                    ),
                ),
                "val": (
                    (
                        NumpyFolderReader,
                        dict(
                            sort_method=["text", "numeric"],
                            delimiter="_",
                            key_index=[0, 1],
                        ),
                    ),
                    (
                        NumpyFolderReader,
                        dict(
                            sort_method=["text", "numeric"],
                            delimiter="_",
                            key_index=[0, 1],
                        ),
                    ),
                ),
            },
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([CastTo("int64")]),
            "target_size": (1006, 590),
            "out_channels": 6,
        }
    }
    norm_label = False
    task = "facies"
    task_type = "segmentation"

    @property
    def loss(self):
        return torch.nn.CrossEntropyLoss(ignore_index=-1)

    @property
    def metrics(self):
        mious = {
            f"miou-{average}": JaccardIndex(
                num_classes=self.AVAILABLE_DATASETS[self.dataset]["out_channels"],
                task="multiclass",
                average=average,
                ignore_index=-1,
            )
            for average in ["macro", "micro", "weighted"]
        }

        f1_scores = {
            f"f1-{average}": F1Score(
                num_classes=self.AVAILABLE_DATASETS[self.dataset]["out_channels"],
                task="multiclass",
                average=average,
                ignore_index=-1,
            )
            for average in ["macro", "micro", "weighted"]
        }
        return {**mious, **f1_scores}
