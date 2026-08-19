"""Multi-Layer Perceptron (MLP) prediction head for DeepRock backbones."""

from typing import Optional, Tuple
import torch
from torch import nn
from torchvision.ops import MLP


class MLPSegmentationHead(nn.Module):
    """Multi-Layer Perceptron segmentation and regression head.

    Applies a 2-layer MLP with LayerNorm and GELU activations across spatial feature tokens,
    followed by spatial upsampling (bilinear interpolation or sub-pixel convolution).

    Parameters
    ----------
    embed_dim : int
        Input channel / embedding dimension from backbone.
    out_channels : int
        Number of output target channels / classes.
    hidden_dim : int, optional
        Hidden dimension of the MLP. If ``None``, defaults to ``embed_dim``.
    output_shape : Tuple[int, int], optional
        Explicit target output shape ``(H_out, W_out)``.
    model_resolution : int, optional
        Patch resolution / stride. When provided and ``enforce_interpolation`` is False,
        uses sub-pixel convolution upsampling.
    dropout : float, default=0.0
        Dropout probability within MLP layers.
    """

    def __init__(
        self,
        embed_dim: int,
        out_channels: int,
        hidden_dim: Optional[int] = None,
        output_shape: Optional[Tuple[int, int]] = None,
        model_resolution: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.model_resolution = model_resolution
        self.out_channels = out_channels
        self.output_shape = output_shape
        self.embed_dim = embed_dim

        hidden_dim = hidden_dim or embed_dim
        res_factor = 1 if model_resolution is None else model_resolution

        out_dim = out_channels * res_factor * res_factor

        self.mlp_head = MLP(
            in_channels=embed_dim,
            hidden_channels=[hidden_dim, out_dim],
            norm_layer=nn.LayerNorm,
            activation_layer=nn.GELU,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, dims: Tuple[int, ...]) -> torch.Tensor:
        """Forward pass through MLP head.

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
        # [B, C, H_p, W_p] -> [B, H_p, W_p, C]
        x = x.permute(0, 2, 3, 1)

        # [B, H_p, W_p, C] -> [B, H_p, W_p, C_out]
        x = self.mlp_head(x)

        # [B, H_p, W_p, C_out] -> [B, C_out, H_p, W_p]
        x = x.permute(0, 3, 1, 2)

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
