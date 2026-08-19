"""Seismic attribute computation tasks."""

from deeprock.tasks.base import RegressionTask
from deeprock.datamodules.seismic_attribute_calculation import (
    SeismicAttributeDataModule,
)


class SeismicAttributeTask(RegressionTask):
    """Seismic attribute computation task (e.g., envelope, semblance) on F3 dataset."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(SeismicAttributeDataModule, **datamodule_kwargs)
