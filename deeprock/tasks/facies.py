from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.facies import FaciesDataModule


class FaciesTask(SegmentationTask):
    task = "facies_segmentation"

    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = FaciesDataModule
