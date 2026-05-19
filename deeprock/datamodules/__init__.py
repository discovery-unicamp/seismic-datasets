from deeprock.datamodules.base import DeepRockDataModule, DeepRockTask
from deeprock.datamodules.channel_identification import ChannelIdentificationDataModule
from deeprock.datamodules.facies import FaciesDataModule
from deeprock.datamodules.faults import FaultsDataModule
from deeprock.datamodules.salt import SaltDataModule
from deeprock.datamodules.seismic_attribute_calculation import (
    SeismicAttributeDataModule,
)
from deeprock.datamodules.super_resolution import SuperResolutionDataModule

__all__ = [
    "DeepRockTask",
    "DeepRockDataModule",
    "ChannelIdentificationDataModule",
    "FaciesDataModule",
    "FaultsDataModule",
    "SaltDataModule",
    "SeismicAttributeDataModule",
    "SuperResolutionDataModule",
]
