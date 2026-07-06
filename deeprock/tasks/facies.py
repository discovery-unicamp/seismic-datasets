from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.facies import FaciesDataModule, FaciesDataModule2


class FaciesTask(SegmentationTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(FaciesDataModule, **datamodule_kwargs)

class FaciesTask2(SegmentationTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(FaciesDataModule2, **datamodule_kwargs)
