"""Seismic fault detection tasks."""

from deeprock.tasks.base import BinaryTask
from deeprock.datamodules.faults import FaultsDataModule


class FaultsTask(BinaryTask):
    """Binary seismic fault detection on Thebe dataset evaluated with BSDS metrics."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(FaultsDataModule, **datamodule_kwargs)
