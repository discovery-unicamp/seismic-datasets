"""SETR Progressive UPsampling (PUP) prediction head."""

from typing import Optional, Tuple
import torch
from torch import nn


class SETR_PUP(nn.Module):
    """SETR Progressive UPsampling (PUP) prediction head.

    Gradually restores full spatial resolution through 4 successive convolutional
    blocks and 2x bilinear upsampling steps, mimicking the SETR-PUP architecture
    designed for Transformer-based dense prediction.

    Parameters
    ----------
    embed_dim : int
        Input channel / embedding dimension from backbone.
    out_channels : int
        Number of output target channels / classes.
    output_shape : Tuple[int, int], optional
        Explicit target output shape ``(H_out, W_out)``.
    model_resolution : int, optional
        Kept for signature compatibility across prediction heads.
    """

    def __init__(
        self,
        embed_dim: int,
        out_channels: int,
        output_shape: Optional[Tuple[int, int]] = None,
        model_resolution: Optional[int] = None,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.out_channels = out_channels
        self.output_shape = output_shape
        self.model_resolution = model_resolution

        hidden_dim = embed_dim // 4

        self.block1 = self.conv_block(embed_dim, hidden_dim)
        self.up1 = nn.Upsample(mode="bilinear", align_corners=False)

        self.block2 = self.conv_block(hidden_dim, hidden_dim)
        self.up2 = nn.Upsample(mode="bilinear", align_corners=False)

        self.block3 = self.conv_block(hidden_dim, hidden_dim)
        self.up3 = nn.Upsample(mode="bilinear", align_corners=False)

        self.block4 = self.conv_block(hidden_dim, hidden_dim)
        self.up4 = nn.Upsample(mode="bilinear", align_corners=False)

        self.classifier = nn.Conv2d(
            hidden_dim,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x: torch.Tensor, dims: Tuple[int, ...]) -> torch.Tensor:
        """Forward pass through progressive upsampling blocks.

        Parameters
        ----------
        x : torch.Tensor
            Backbone feature maps with shape ``(B, embed_dim, H_p, W_p)``.
        dims : Tuple[int, ...]
            Input image dimensions.

        Returns
        -------
        torch.Tensor
            Output predictions with shape ``(B, out_channels, H, W)``.
        """
        if self.output_shape is None:
            H, W = dims[-2:]
        else:
            H, W = self.output_shape

        # Progressive output resolutions
        self.up1.size = (H // 8, W // 8)
        self.up2.size = (H // 4, W // 4)
        self.up3.size = (H // 2, W // 2)
        self.up4.size = (H, W)

        x = self.block1(x)
        x = self.up1(x)

        x = self.block2(x)
        x = self.up2(x)

        x = self.block3(x)
        x = self.up3(x)

        x = self.block4(x)
        x = self.up4(x)

        x = self.classifier(x)
        return x

    @staticmethod
    def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        """Create a 2-layer Conv-BN-ReLU residual block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )