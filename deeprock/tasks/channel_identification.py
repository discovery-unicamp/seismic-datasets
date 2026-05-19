from deeprock.tasks.base import SegmentationTask, BinaryTask
from deeprock.datamodules.channel_identification import (
    BinaryChannelIdentificationDataModule,
    ChannelIdentificationDataModule,
)


class BinaryChannelIdentificationTask(BinaryTask):
    task = "binary_channel_identification"

    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = BinaryChannelIdentificationDataModule


class ChannelIdentificationTask(SegmentationTask):
    task = "channel_identification"

    def __init__(self, **datamodule_kwargs):
        super().__init__(**datamodule_kwargs)
        self.datamodule_cls = ChannelIdentificationDataModule
