from deeprock.tasks.base import BinaryTask
from deeprock.datamodules.salt import SaltDataModule


class SaltTask(BinaryTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(SaltDataModule, **datamodule_kwargs)
        self.default_metrics = "tgs-iou"
