"""Vision Transformer (ViT) backbone adapters for DeepRock benchmark tasks."""

from typing import Literal
import torch


def vit_adapter(
    backbone: torch.nn.Module,
    input_data: torch.Tensor,
    task_type: Literal["classification", "regression", "binary", "multiclass", "segmentation"],
) -> torch.Tensor:
    """Adapt Vision Transformer representations into spatial 2D feature maps.

    Extracts features from ViT backbones (e.g. DINOv2, SFM, or standard ViTs with
    a ``forward_features`` method) and reshapes patch tokens into 4D spatial tensors
    ``[B, embed_dim, H_patches, W_patches]`` suitable for segmentation and regression
    prediction heads.

    Parameters
    ----------
    backbone : torch.nn.Module
        Vision Transformer backbone implementing ``forward_features(input_data)``
        and exposing a ``patch_size`` attribute.
    input_data : torch.Tensor
        Input batch of images with shape ``(B, C, H, W)``.
    task_type : str
        Type of downstream task. For ``"classification"``, returns the normalized CLS
        token ``[B, embed_dim]``. For dense spatial tasks (``"regression"``, ``"binary"``,
        ``"multiclass"``, ``"segmentation"``), extracts patch tokens and reshapes them
        to ``[B, embed_dim, H_p, W_p]``.

    Returns
    -------
    torch.Tensor
        Spatial feature map tensor of shape ``(B, embed_dim, H // patch_size, W // patch_size)``
        for dense spatial tasks, or ``(B, embed_dim)`` for classification.

    Examples
    --------
    >>> import torch
    >>> from deeprock.adapters.vit import vit_adapter
    >>> # Usage with benchmark:
    >>> # benchmark(backbone=vit_model, task="salt:tgs", backbone_adapter=vit_adapter, ...)
    """
    x = backbone.forward_features(input_data)
    if task_type == "classification":
        x = x["x_norm_clstoken"]
    else:  # regression and segmentation use patch tokens and not CLS tokens
        x = x["x_norm_patchtokens"]  # B, H_patches*W_patches, N
        H, W = input_data.shape[-2:]
        H_patches, W_patches = (
            H // backbone.patch_size,
            W // backbone.patch_size,
        )
        x = torch.transpose(x, -2, -1)  # B, N, H_patches*W_patches
        x = x.view(
            *x.shape[:-1], H_patches, W_patches
        ).contiguous()  # B, N, H_patches, W_patches
    return x
