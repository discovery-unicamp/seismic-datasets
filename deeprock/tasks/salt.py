"""Seismic salt body segmentation tasks."""

from deeprock.tasks.base import BinaryTask
from deeprock.datamodules.salt import SaltDataModule


class SaltTask(BinaryTask):
    """Binary salt dome segmentation on TGS Salt dataset evaluated across IoU thresholds."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(SaltDataModule, **datamodule_kwargs)