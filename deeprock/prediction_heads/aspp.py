"""DeepLabV3 ASPP (Atrous Spatial Pyramid Pooling) prediction head."""

from typing import Optional, Tuple
import torch
from torch import Tensor, nn
from torchvision.models.segmentation.deeplabv3 import ASPP


class DeepLabV3ASPP(nn.Sequential):
    """DeepLabV3 Atrous Spatial Pyramid Pooling (ASPP) prediction head.

    Captures multi-scale contextual features using parallel dilated convolutions
    with varied atrous rates, followed by projection, BatchNorm, ReLU, and bilinear
    interpolation to target output dimensions.

    Parameters
    ----------
    embed_dim : int
        Input channel / feature dimension from backbone.
    out_channels : int
        Number of output target channels / classes.
    output_shape : Tuple[int, int], optional
        Explicit target output shape ``(H_out, W_out)``.
    model_resolution : Tuple[int, int], optional
        Kept for signature compatibility across prediction heads.
    atrous_rates : Tuple[int, int, int], default=(12, 24, 36)
        Dilation rates for parallel atrous convolution branches.
    interpolate_mode : str, optional, default="bilinear"
        Interpolation mode for upsampling (e.g., ``"bilinear"``, ``"nearest"``).
        If ``None``, returns raw ASPP output without upsampling.
    """

    def __init__(
        self,
        embed_dim: int,
        out_channels: int,
        output_shape: Optional[Tuple[int, int]] = None,
        model_resolution: Optional[Tuple[int, int]] = None,
        atrous_rates: Tuple[int, int, int] = (12, 24, 36),
        interpolate_mode: Optional[str] = "bilinear",
    ):
        self.embed_dim = embed_dim
        self.out_channels = out_channels
        self.output_shape = output_shape
        self.model_resolution = model_resolution
        self.atrous_rates = atrous_rates
        self.interpolate_mode = interpolate_mode
        super().__init__(
            ASPP(embed_dim, atrous_rates),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, out_channels, kernel_size=1),
        )

    def forward(self, x: Tensor, dims: Tuple[int, ...]) -> Tensor:
        """Forward pass through ASPP module and upsampler.

        Parameters
        ----------
        x : Tensor
            Backbone feature maps with shape ``(B, embed_dim, H_p, W_p)``.
        dims : Tuple[int, ...]
            Input image dimensions used to infer ``(H, W)`` when ``output_shape`` is None.

        Returns
        -------
        Tensor
            Output predictions with shape ``(B, out_channels, H, W)``.
        """
        x = super().forward(x)

        if self.interpolate_mode is None:
            return x

        H, W = dims[-2:] if self.output_shape is None else self.output_shape

        return nn.functional.interpolate(
            x, size=(H, W), mode=self.interpolate_mode, align_corners=False
        )
