import matplotlib.pyplot as plt
import torch
import torchmetrics
import torch

from typing import Tuple, Dict
import torch
import matplotlib.pyplot as plt


@torch.no_grad()
def collect_logits_and_targets(
    model, dataloader, device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collect logits and targets from a dataloader.
    Returns:
        logits:  (N, H, W)
        targets: (N, H, W)
    """
    model.eval()
    all_logits = []
    all_targets = []

    for batch in dataloader:
        x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        # If the model returns (B,1,H,W), squeeze channel
        if logits.ndim == 4 and logits.shape[1] == 1:
            logits = logits.squeeze(1)

        all_logits.append(logits.detach().cpu())
        all_targets.append(y.detach().cpu())

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)

    return logits, targets


@torch.no_grad()
def search_best_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
    thresholds: torch.Tensor | None = None,
    metric_name: str = "dice",
) -> Tuple[float, Dict[float, float]]:
    """
    Search best threshold on validation set.

    logits:   (N, H, W)
    targets:  (N, H, W), binary
    """
    if thresholds is None:
        thresholds = torch.linspace(0.05, 0.95, 19) # 0.05 to 0.95 with step of 0.05

    probs = torch.sigmoid(logits)
    targets = targets.int()

    scores = {}

    for thr in thresholds:
        preds = (probs >= thr).int()

        if metric_name.lower() == "dice":
            metric = torchmetrics.classification.BinaryF1Score()
        elif metric_name.lower() in ["iou", "jaccard"]:
            metric = torchmetrics.classification.BinaryJaccardIndex()
        else:
            raise ValueError(f"Unsupported metric_name={metric_name}")

        score = metric(preds.reshape(-1), targets.reshape(-1)).item()
        scores[float(thr)] = score

    best_thr = max(scores, key=scores.get)
    return best_thr, scores


@torch.no_grad()
def compute_binary_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
) -> Dict[str, float]:
    """
    logits:  (N, H, W)
    targets: (N, H, W)
    """
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).int()
    targets = targets.int()

    # Flatten all pixels
    probs_f = probs.reshape(-1)
    preds_f = preds.reshape(-1)
    targets_f = targets.reshape(-1)

    metrics = {
        "pixel_accuracy": torchmetrics.classification.BinaryAccuracy()(
            preds_f, targets_f
        ).item(),
        "precision": torchmetrics.classification.BinaryPrecision()(
            preds_f, targets_f
        ).item(),
        "recall": torchmetrics.classification.BinaryRecall()(preds_f, targets_f).item(),
        "specificity": torchmetrics.classification.BinarySpecificity()(
            preds_f, targets_f
        ).item(),
        "dice_f1": torchmetrics.classification.BinaryF1Score()(
            preds_f, targets_f
        ).item(),
        "iou_jaccard": torchmetrics.classification.BinaryJaccardIndex()(
            preds_f, targets_f
        ).item(),
        "mcc": torchmetrics.classification.BinaryMatthewsCorrCoef()(
            preds_f, targets_f
        ).item(),
        "auprc": torchmetrics.classification.BinaryAveragePrecision()(
            probs_f, targets_f
        ).item(),
    }

    metrics["balanced_accuracy"] = 0.5 * (metrics["recall"] + metrics["specificity"])
    return metrics


def plot_threshold_search(
    scores: Dict[float, float],
    metric_name: str = "Dice",
    show: bool = True,
):
    thresholds = list(scores.keys())
    values = list(scores.values())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, values, marker="o")
    ax.set_xlabel("Threshold")
    ax.set_ylabel(metric_name)
    ax.set_title(f"Validation Threshold Search ({metric_name})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()
        return None
    return fig


@torch.no_grad()
def plot_auprc_curve(logits: torch.Tensor, targets: torch.Tensor, show: bool = True):
    probs = torch.sigmoid(logits).reshape(-1)
    targets = targets.int().reshape(-1)

    pr_curve = torchmetrics.classification.BinaryPrecisionRecallCurve()
    precision, recall, thresholds = pr_curve(probs, targets)

    ap_metric = torchmetrics.classification.BinaryAveragePrecision()
    auprc = ap_metric(probs, targets).item()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recall.cpu().numpy(), precision.cpu().numpy(), label=f"AUPRC = {auprc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()
        return None
    return fig
