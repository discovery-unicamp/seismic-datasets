from deeprock.tasks.base import BinaryTask
from deeprock.datamodules.salt import SaltDataModule


class SaltTask(BinaryTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = SaltDataModule
