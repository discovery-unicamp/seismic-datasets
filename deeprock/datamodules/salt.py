import numpy as np
from minerva.transforms.transform import CastTo, TransformPipeline


from deeprock.datamodules.base import DeepRockDataModule, DeepRockDataset
from deeprock.utils.metrics import compute_binary_segmentation_metrics
from deeprock.utils.data import NumpyFolderReader
from deeprock.utils.loss import BCEDiceLoss


def to_binary_mask(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.float32)


class SaltDataModule(DeepRockDataModule):
    AVAILABLE_DATASETS = {
        "tgs": {
            "partition": "partition_method_random",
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
            "label_transforms": TransformPipeline([to_binary_mask, CastTo("int64")]),
            "out_channels": 1,
        }
    }
    norm_label = False
    task = "salt"
    task_type = "segmentation"

    @classmethod
    def metrics(cls):
        return compute_binary_segmentation_metrics

    @classmethod
    def loss(cls):
        return (
            BCEDiceLoss(
                bce_weight=0.5,
                dice_weight=0.5,
                pos_weight=None,  # optionally set this if positives are rare
            ),
        )
