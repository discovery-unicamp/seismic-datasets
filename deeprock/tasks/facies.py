"""Seismic facies segmentation tasks."""

from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.facies import FaciesDataModule


class FaciesTask(SegmentationTask):
    """6-class seismic facies segmentation on AI Crowd SEAM AI dataset."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(FaciesDataModule, **datamodule_kwargs)
