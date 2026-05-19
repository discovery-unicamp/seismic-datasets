from deeprock.tasks.base import RegressionTask
from deeprock.datamodules.super_resolution import SuperResolutionDataModule
from deeprock import loss


class SuperResolutionTask(RegressionTask):
    task = "super_resolution"

    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = SuperResolutionDataModule

    @property
    def loss(self):
        return loss.SRCombinedLoss()
