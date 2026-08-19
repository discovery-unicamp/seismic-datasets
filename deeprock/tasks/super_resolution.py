"""Seismic super-resolution tasks."""

from deeprock.tasks.base import RegressionTask
from deeprock.datamodules.super_resolution import SuperResolutionDataModule
from deeprock import loss


class SuperResolutionTask(RegressionTask):
    """2x seismic super-resolution task using combined L1 + MS-SSIM loss."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(SuperResolutionDataModule, **datamodule_kwargs)

    @property
    def loss(self):
        return loss.SRCombinedLoss()
