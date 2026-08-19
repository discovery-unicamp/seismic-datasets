"""Linear projection segmentation and regression head for DeepRock backbones."""

from typing import Optional, Tuple
import torch
from torch import nn


class LinearSegmentationHead(nn.Module):
    """Linear 1x1 convolution prediction head.

    Projects input feature maps from embedding dimension to target output channels,
    upsampling back to original image dimensions either via bilinear interpolation
    or sub-pixel reshaping (pixel shuffle).

    Parameters
    ----------
    embed_dim : int
        Input channel / embedding dimension from backbone.
    out_channels : int
        Number of output target channels / classes.
    output_shape : Tuple[int, int], optional
        Explicit target output shape ``(H_out, W_out)``. If ``None``, uses the input
        batch spatial dimensions.
    model_resolution : int, optional
        Patch resolution / stride. When provided and ``enforce_interpolation`` is False,
        uses sub-pixel convolution upsampling. If ``None``, uses bilinear interpolation.
    """

    def __init__(
        self,
        embed_dim: int,
        out_channels: int,
        output_shape: Optional[Tuple[int, int]] = None,
        model_resolution: Optional[int] = None,
    ):
        super().__init__()
        self.model_resolution = model_resolution
        self.out_channels = out_channels
        self.output_shape = output_shape
        self.embed_dim = embed_dim

        res_factor = 1 if model_resolution is None else model_resolution
        self.linear_head = nn.Conv2d(
            embed_dim, out_channels * res_factor * res_factor, kernel_size=1
        )

    def forward(self, x: torch.Tensor, dims: Tuple[int, ...]) -> torch.Tensor:
        """Forward pass through linear head.

        Parameters
        ----------
        x : torch.Tensor
            Backbone feature maps with shape ``(B, embed_dim, H_p, W_p)``.
        dims : Tuple[int, ...]
            Input image dimensions used to deduce target ``(H, W)`` if ``output_shape`` is None.

        Returns
        -------
        torch.Tensor
            Output predictions with shape ``(B, out_channels, H, W)``.
        """
        # [B, N, H_p, W_p]
        x = self.linear_head(x)
        H, W = dims[-2:] if self.output_shape is None else self.output_shape

        if self.model_resolution is None:
            # [B, C, H_p, W_p]
            x = nn.functional.interpolate(
                x, size=(H, W), mode="bilinear", align_corners=False
            )
            # [B, C, H, W]
        else:
            # [B, C*pH*pW, H_p, W_p]
            B, _, Hp, Wp = x.shape
            x = x.view(
                B,
                self.out_channels,
                self.model_resolution,
                self.model_resolution,
                Hp,
                Wp,
            )
            # [B, C, pH, pW, H_p, W_p]
            x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
            # [B, C, H_p, pH, W_p, pW]
            x = x.view(
                B,
                self.out_channels,
                Hp * self.model_resolution,
                Wp * self.model_resolution,
            )
            # [B, C, H_out, W_out]
        return x
