"""Seismic channel identification tasks."""

from deeprock.tasks.base import SegmentationTask, BinaryTask
from deeprock.datamodules.channel_identification import (
    BinaryChannelIdentificationDataModule,
    ChannelIdentificationDataModule,
)


class BinaryChannelIdentificationTask(BinaryTask):
    """Binary seismic channel identification on CIG Channel dataset."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(BinaryChannelIdentificationDataModule, **datamodule_kwargs)


class ChannelIdentificationTask(SegmentationTask):
    """Multi-class seismic channel identification on CIG Channel dataset."""

    def __init__(self, **datamodule_kwargs):
        super().__init__(ChannelIdentificationDataModule, **datamodule_kwargs)
