from deeprock.tasks.base import RegressionTask
from deeprock.datamodules.seismic_attribute_calculation import (
    SeismicAttributeDataModule,
)


class SeismicAttributeTask(RegressionTask):
    task = "seismic_attribute_computation"

    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = SeismicAttributeDataModule
