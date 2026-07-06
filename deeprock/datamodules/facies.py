from minerva.transforms.transform import CastTo, TransformPipeline

from deeprock.datamodules.base import DeepRockDataModule, DeepRockDataset
from deeprock.utils.data import NumpyFolderReader, ZarrReader


from typing import Literal



class FaciesDataModule2(DeepRockDataModule):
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


    def get_dataset(self, stage: Literal["train", "test", "val"]) -> DeepRockDataset:
        dataset_config = self.AVAILABLE_DATASETS[self.dataset]
        partition = (
            self.partition
            if self.partition is not None
            else dataset_config["partition"]
        )
        readers = [
            ZarrReader(
                f"/tatu/unicamp_spfm/joao.serodio/datasets/seamai+semb+entropy_{stage}.zarr"
            ),
            dataset_config["readers"][stage][1][0](
                self.root_dir
                / "processed"
                / self.task
                / self.dataset
                / partition
                / stage
                / self.label_relpath,
                **dataset_config["readers"][stage][1][1],
            ),
        ]
        return DeepRockDataset(
            stage=stage,
            crop_size=self.crop_size,
            model_resolution=self.model_resolution,
            target_size=dataset_config.get("target_size"),
            user_transforms=self.user_transforms,
            norm=self.norm,
            domain_norm=self.domain_norm,
            channels=self.channels,
            seed=self.seed,
            readers=readers,
            data_transforms=dataset_config["data_transforms"],
            label_transforms=dataset_config["label_transforms"],
            task_type=self.task_type,
        )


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