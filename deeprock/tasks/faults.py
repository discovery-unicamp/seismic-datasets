from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.faults import FaultsDataModule


class FaultsTask(SegmentationTask):
    task = "faults_segmentation"

    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = FaultsDataModule
