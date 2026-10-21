from pathlib import Path
from minerva.transforms.transform import CastTo, TransformPipeline

from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader, NumpySlidingWindowReader3D


class FaciesDataModule(DeepRockDataModule):
    task = "facies"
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

class FaciesDataModule3D(DeepRockDataModule):
    task = "facies"
    AVAILABLE_DATASETS = {
        "aicrowd_seamai_3D": {
            "use_original": [
                Path("aicrowd_seamai/data_train.npy"),
                Path("aicrowd_seamai/labels_train.npy"),
            ],
            "partition": "partition_method_test_first",
            "readers": {
                "train": (
                    (
                        NumpySlidingWindowReader3D,
                        dict(
                            window_size=(128, 128, 128),
                            stride=(64, 64, 64),
                            valid_region=[((0, 251, 0), (1006, 782, 590))],
                            mask_outbound_region=False,
                            storage_format="ZXY",
                            final_format="YXZ",
                        ),
                    ),
                    (
                        NumpySlidingWindowReader3D,
                        dict(
                            window_size=(128, 128, 128),
                            stride=(64, 64, 64),
                            valid_region=[((0, 251, 0), (1006, 782, 590))],
                            mask_outbound_region=True,
                            mask_value=-1,
                            storage_format="ZXY",
                            final_format="YXZ",
                        ),
                    ),
                ),
                "test": (
                    (
                        NumpySlidingWindowReader3D,
                        dict(
                            window_size=(128, 128, 128),
                            stride=(64, 64, 64),
                            valid_region=[((0, 0, 0), (1006, 200, 590))],
                            mask_outbound_region=False,
                            storage_format="ZXY",
                            final_format="YXZ",
                        ),
                    ),
                    (
                        NumpySlidingWindowReader3D,
                        dict(
                            window_size=(128, 128, 128),
                            stride=(64, 64, 64),
                            valid_region=[((0, 0, 0), (1006, 200, 590))],
                            mask_outbound_region=True,
                            mask_value=-1,
                            storage_format="ZXY",
                            final_format="YXZ",
                        ),
                    ),
                ),
                "val": (
                    (
                        NumpySlidingWindowReader3D,
                        dict(
                            window_size=(128, 128, 128),
                            stride=(64, 64, 64),
                            valid_region=[((0, 200, 0), (1006, 251, 590))],
                            mask_outbound_region=False,
                            storage_format="ZXY",
                            final_format="YXZ",
                        ),
                    ),
                    (
                        NumpySlidingWindowReader3D,
                        dict(
                            window_size=(128, 128, 128),
                            stride=(64, 64, 64),
                            valid_region=[((0, 200, 0), (1006, 251, 590))],
                            mask_outbound_region=True,
                            mask_value=-1,
                            storage_format="ZXY",
                            final_format="YXZ",
                        ),
                    ),
                ),
            },
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([CastTo("int64")]),
            "out_channels": 6,
            "is_3D": True,
        }
    }
