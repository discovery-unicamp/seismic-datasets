from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.faults import FaultsDataModule


class FaultsTask(SegmentationTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(FaultsDataModule, **datamodule_kwargs)
