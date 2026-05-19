import torch
from torch import nn


class MeanSquaredError(nn.CrossEntropyLoss):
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
