from typing import Optional

import torch
from torch import nn


def squeeze_channel_if_needed(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3:
        x = x.unsqueeze(1)
    elif x.dim() == 4 and x.size(1) != 1:
        raise ValueError(
            f"Expected a single channel tensor, got shape {tuple(x.shape)}"
        )
    return x


def normalize_pair_per_sample(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    return_params: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    pred = squeeze_channel_if_needed(pred)
    target = squeeze_channel_if_needed(target)

    reduce_dims = (1, 2, 3)
    pair_max = torch.maximum(
        pred.amax(dim=reduce_dims, keepdim=True),
        target.amax(dim=reduce_dims, keepdim=True),
    )
    pair_min = torch.minimum(
        pred.amin(dim=reduce_dims, keepdim=True),
        target.amin(dim=reduce_dims, keepdim=True),
    )
    denom = torch.clamp(pair_max - pair_min, min=eps)

    pred_norm = (pred - pair_min) / denom
    target_norm = (target - pair_min) / denom

    if return_params:
        return pred_norm, target_norm, pair_min, pair_max
    return pred_norm, target_norm


def create_gaussian_window(
    window_size: int, channel: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size // 2)
    g = torch.exp(-(coords**2) / (2 * (1.5**2)))
    g = g / g.sum()
    window_2d = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()


def ssim_score(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    data_range: float = 1.0,
    eps: float = 1e-8,
    size_average: bool = True,
    full: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    x = squeeze_channel_if_needed(x)
    y = squeeze_channel_if_needed(y)

    _, channel, h, w = x.shape
    real_window_size = min(window_size, h, w)
    window = create_gaussian_window(real_window_size, channel, x.device, x.dtype)

    mu_x = torch.functional.conv2d(x, window, padding=0, groups=channel)
    mu_y = torch.functional.conv2d(y, window, padding=0, groups=channel)

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x2 = torch.functional.conv2d(x * x, window, padding=0, groups=channel) - mu_x2
    sigma_y2 = torch.functional.conv2d(y * y, window, padding=0, groups=channel) - mu_y2
    sigma_xy = torch.functional.conv2d(x * y, window, padding=0, groups=channel) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    cs = (2 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2 + eps)
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + eps
    )

    if size_average:
        ssim_val = ssim_map.mean()
        cs_val = cs.mean()
    else:
        ssim_val = ssim_map.mean(dim=(1, 2, 3))
        cs_val = cs.mean(dim=(1, 2, 3))

    if full:
        return ssim_val, cs_val
    return ssim_val


def msssim_score(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    data_range: float = 1.0,
    size_average: bool = True,
    normalize: bool = True,
) -> torch.Tensor:
    x = squeeze_channel_if_needed(x)
    y = squeeze_channel_if_needed(y)

    weights = torch.tensor(
        [0.0448, 0.2856, 0.3001, 0.2363, 0.1333], device=x.device, dtype=x.dtype
    )
    mssim_vals = []
    mcs_vals = []

    for _ in range(len(weights)):
        sim, cs = ssim_score(
            x,
            y,
            window_size=window_size,
            data_range=data_range,
            size_average=size_average,
            full=True,
        )
        mssim_vals.append(sim)
        mcs_vals.append(cs)

        x = torch.functional.avg_pool2d(x, kernel_size=2, stride=2)
        y = torch.functional.avg_pool2d(y, kernel_size=2, stride=2)

    mssim_vals = torch.stack(mssim_vals)
    mcs_vals = torch.stack(mcs_vals)

    if normalize:
        mssim_vals = (mssim_vals + 1) / 2
        mcs_vals = (mcs_vals + 1) / 2

    output = torch.prod(
        (mcs_vals[:-1] ** weights[:-1]) * (mssim_vals[-1] ** weights[-1])
    )
    return output


class SRCombinedLoss(torch.nn.Module):
    def __init__(self, msssim_weight: float = 0.6):
        super().__init__()
        self.msssim_weight = msssim_weight
        self.l1_weight = 1.0 - msssim_weight
        self.l1 = torch.nn.L1Loss()

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_norm, target_norm = normalize_pair_per_sample(input, target)
        l1_term = self.l1(pred_norm, target_norm)
        msssim_term = 1.0 - msssim_score(pred_norm, target_norm, data_range=1.0)
        return self.l1_weight * l1_term + self.msssim_weight * msssim_term


class CrossEntropy(nn.CrossEntropyLoss):
    def __init__(self):
        super().__init__(ignore_index=-1)


class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation using logits.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits:  (B, 1, H, W)
        targets: (B, H, W) or (B, 1, H, W)
        """
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        targets = targets.float()

        probs = torch.sigmoid(logits)

        probs = probs.reshape(probs.shape[0], -1)
        targets = targets.reshape(targets.shape[0], -1)

        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """
    BCEWithLogits + Dice loss for binary segmentation.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: Optional[torch.Tensor] = None,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        targets = targets.float()

        loss_bce = self.bce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return self.bce_weight * loss_bce + self.dice_weight * loss_dice


class MSEWithSqueeze(nn.Module):
    """MSE loss that squeezes singleton channel dimensions when present.

    Notes
    -----
    This keeps regression targets compatible when batches come as
    ``(B, 1, H, W)`` while labels may be ``(B, H, W)``.
    """

    def __init__(self) -> None:
        """Create loss module."""

        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute MSE after optional squeeze.

        Parameters
        ----------
        input : torch.Tensor
                Model predictions.
        target : torch.Tensor
                Ground-truth tensor.

        Returns
        -------
        torch.Tensor
                Scalar MSE loss.
        """

        if input.ndim == 4 and input.shape[1] == 1:
            input = input.squeeze(1)
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        return self.mse(input, target)
