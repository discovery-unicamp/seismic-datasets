from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.facies import FaciesDataModule, FaciesDataModule3D


class FaciesTask(SegmentationTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(FaciesDataModule, **datamodule_kwargs)


class FaciesTask3D(SegmentationTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(FaciesDataModule3D, **datamodule_kwargs)
