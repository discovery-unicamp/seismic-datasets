import matplotlib.pyplot as plt
import torch
import torchmetrics
import torch

from typing import Optional, Tuple, Dict
import torch
import matplotlib.pyplot as plt
import tqdm


import lightning as L
import types
import types


class WithTargets:
    """
    Decorator-like utility that modifies a LightningModule instance in-place
    to return both predictions and targets during `predict_step`.

    This implementation preserves the original model instance (no
    re-instantiation), including all weights, initialization arguments, and
    custom attributes.

    Parameters
    ----------
    return_dict : bool, optional (default=True)
        If True, returns a dictionary with keys {"logits", "y"}.
        If False, returns a tuple (logits, y).

    Notes
    -----
    - The original `predict_step` method (if present) is preserved and called.
    - If no `predict_step` exists, the model's forward pass (`self(x)`) is used.
    - The modification is applied at the instance level (monkey patching).
    - This is generally safe for `predict_step`, but may not be reliable for
        all Lightning hooks in distributed or compiled settings.

    Examples
    --------
    >>> model = MyLightningModel(...)
    >>> model = WithTargets(return_dict=True)(model)
    >>> trainer.predict(model)
    """

    def __init__(
        self,
        return_dict: bool = True,
        return_y: bool = True,
        output_device: Optional[str] = None,
    ):
        self.return_dict = return_dict
        self.return_y = return_y
        self.output_device = output_device

    def __call__(self, model):
        """
        Apply the modification to a LightningModule instance.

        Parameters
        ----------
        model : lightning.LightningModule
            The model instance to modify.

        Returns
        -------
        lightning.LightningModule
            The same instance with a modified `predict_step`.
        """

        # ---------------------------------------------------------------------
        # Avoid double patching (idempotency)
        # ---------------------------------------------------------------------
        if hasattr(model, "_with_targets_patched"):
            return model

        # ---------------------------------------------------------------------
        # Save original predict_step (if it exists)
        # ---------------------------------------------------------------------
        original_predict_step = getattr(model, "predict_step", None)

        def predict_step(self, batch, batch_idx, dataloader_idx=0):
            """
            Wrapped predict_step that returns both predictions and targets.

            Parameters
            ----------
            batch : tuple
                Expected format: (x, y)
            batch_idx : int
                Index of the batch
            dataloader_idx : int, optional
                Index of the dataloader (default=0)

            Returns
            -------
            dict or tuple
                {"logits": logits, "y": y} if return_dict=True,
                otherwise (logits, y)
            """

            # Unpack batch
            x, y = batch

            # -------------------------------------------------------------
            # Compute predictions using original behavior if available
            # -------------------------------------------------------------
            if original_predict_step is not None:
                try:
                    logits = original_predict_step(batch, batch_idx, dataloader_idx)
                except Exception:
                    # Fallback to forward pass if original method fails
                    logits = self(x)
            else:
                # No original predict_step → use forward
                logits = self(x)

            if self._with_targets_output_device is not None:
                logits = logits.to(self._with_targets_output_device)
                y = y.to(self._with_targets_output_device)

            # -------------------------------------------------------------
            # Format output
            # -------------------------------------------------------------
            if self._with_targets_return_dict:
                if self._return_y:
                    return {"logits": logits, "y": y}
                else:
                    return {"logits": logits}
            else:
                if self._return_y:
                    return logits, y
                else:
                    return logits

        # ---------------------------------------------------------------------
        # Store configuration on the instance
        # ---------------------------------------------------------------------
        model._with_targets_return_dict = self.return_dict
        model._return_y = self.return_y
        model._with_targets_output_device = self.output_device

        # Mark as patched (prevents double wrapping)
        model._with_targets_patched = True

        # Keep reference to original method (useful for debugging or rollback)
        model._original_predict_step = original_predict_step

        # ---------------------------------------------------------------------
        # Bind new method to the instance
        # ---------------------------------------------------------------------
        model.predict_step = types.MethodType(predict_step, model)

        return model


def stack_preallocated(preds, key, dim=0):
    # Get shapes
    sizes = [p[key].shape[dim] for p in preds]
    total = sum(sizes)

    example = preds[0][key]
    out_shape = list(example.shape)
    out_shape[dim] = total

    # Allocate once
    result = torch.empty(out_shape, dtype=example.dtype, device=example.device)

    # Fill
    offset = 0
    for p in preds:
        tensor = p[key]
        length = tensor.shape[dim]

        result[offset : offset + length] = tensor
        offset += length

    return result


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

    for batch in tqdm.tqdm(
        dataloader,
        desc="Collecting logits and targets",
        unit="batch",
        total=int(len(dataloader)),
    ):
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
    apply_sigmoid: bool = True,
) -> Tuple[float, Dict[float, float]]:
    """
    Search best threshold on validation set.

    logits:   (N, H, W)
    targets:  (N, H, W), binary
    """
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits.squeeze(1)
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    if thresholds is None:
        thresholds = torch.linspace(0.05, 0.95, 19)  # 0.05 to 0.95 with step of 0.05

    if apply_sigmoid:
        probs = torch.sigmoid(logits)
    targets = targets.int()

    scores = {}

    for thr in tqdm.tqdm(
        thresholds, desc="Searching thresholds", unit="threshold", total=len(thresholds)
    ):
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
def compute_binary_ods_ois_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    apply_sigmoid: bool = True,
    n_thresholds: int = 100,
    device: Optional[str] = None,
    chunk_size: int = 64,
) -> Dict[str, float]:
    """Compute binary ODS/OIS from a threshold sweep over masks.

    This is not BSDS boundary matching. ODS is the best dataset-level F1/Dice
    over thresholds; OIS is the average best F1/Dice per sample.
    """
    if n_thresholds <= 0:
        raise ValueError("n_thresholds must be greater than 0")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits.squeeze(1)
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            "logits and targets must have the same number of samples "
            f"({logits.shape[0]} != {targets.shape[0]})"
        )

    metric_device = torch.device(device) if device is not None else logits.device
    probs = (torch.sigmoid(logits) if apply_sigmoid else logits).clamp(0.0, 1.0)
    targets = targets > 0.5
    global_tp = torch.zeros((n_thresholds,), device=metric_device, dtype=torch.float64)
    global_fp = torch.zeros((n_thresholds,), device=metric_device, dtype=torch.float64)
    global_fn = torch.zeros((n_thresholds,), device=metric_device, dtype=torch.float64)
    ois_sum = torch.zeros((), device=metric_device, dtype=torch.float64)
    ois_n = 0
    eps = 1e-6

    for start in range(0, probs.shape[0], chunk_size):
        stop = min(start + chunk_size, probs.shape[0])
        chunk_probs = probs[start:stop].reshape(stop - start, -1)
        chunk_targets = targets[start:stop].reshape(stop - start, -1)
        chunk_probs = chunk_probs.to(metric_device, dtype=torch.float32)
        chunk_targets = chunk_targets.to(metric_device)

        bin_idx = torch.clamp(
            (chunk_probs * float(n_thresholds)).to(dtype=torch.long),
            min=0,
            max=n_thresholds - 1,
        )
        pos_weights = chunk_targets.to(dtype=torch.float64)
        neg_weights = (~chunk_targets).to(dtype=torch.float64)
        pos_hist = torch.zeros(
            (stop - start, n_thresholds), device=metric_device, dtype=torch.float64
        )
        neg_hist = torch.zeros_like(pos_hist)
        pos_hist.scatter_add_(dim=1, index=bin_idx, src=pos_weights)
        neg_hist.scatter_add_(dim=1, index=bin_idx, src=neg_weights)

        total_pos = pos_hist.sum(dim=1, keepdim=True)
        total_neg = neg_hist.sum(dim=1, keepdim=True)
        cum_pos_le = torch.cumsum(pos_hist, dim=1)
        cum_neg_le = torch.cumsum(neg_hist, dim=1)
        tp = total_pos - cum_pos_le
        fp = total_neg - cum_neg_le
        fn = cum_pos_le

        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        f1 = torch.where(total_pos > 0.0, f1, torch.zeros_like(f1))

        ois_sum += f1.max(dim=1).values.sum()
        ois_n += stop - start
        global_tp += tp.sum(dim=0)
        global_fp += fp.sum(dim=0)
        global_fn += fn.sum(dim=0)

    if ois_n == 0:
        return {"ods": 0.0, "ois": 0.0, "ods_threshold": 0.0}

    ods_f1 = (2.0 * global_tp) / (2.0 * global_tp + global_fp + global_fn + eps)
    ods, ods_idx = torch.max(ods_f1, dim=0)
    ods_threshold = (ods_idx.to(torch.float64) + 1.0) / float(n_thresholds)
    ois = ois_sum / float(ois_n)

    return {
        "ods": float(ods.item()),
        "ois": float(ois.item()),
        "ods_threshold": float(ods_threshold.item()),
    }


@torch.no_grad()
def compute_binary_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
    device: Optional[str] = None,
    apply_sigmoid: bool = True,
    auprc_thresholds: Optional[int] = 100,
) -> Dict[str, float]:
    """
    logits:  (N, H, W)
    targets: (N, H, W)
    """
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits.squeeze(1)
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    device = torch.device(device) if device is not None else logits.device
    if apply_sigmoid:
        probs = torch.sigmoid(logits)
    else:
        probs = logits
    preds = (probs >= threshold).long()
    targets = targets.long()

    preds = preds.to(device)
    targets = targets.to(device)
    probs = probs.to(device)

    metric_fns = {
        "pixel_accuracy": torchmetrics.classification.BinaryAccuracy().to(device),
        "precision": torchmetrics.classification.BinaryPrecision().to(device),
        "recall": torchmetrics.classification.BinaryRecall().to(device),
        "specificity": torchmetrics.classification.BinarySpecificity().to(device),
        "dice_f1": torchmetrics.classification.BinaryF1Score().to(device),
        "iou_jaccard": torchmetrics.classification.BinaryJaccardIndex().to(device),
        "mcc": torchmetrics.classification.BinaryMatthewsCorrCoef().to(device),
        # Use a binned approximation to keep memory bounded on large volumes.
        "auprc": torchmetrics.classification.BinaryAveragePrecision(
            thresholds=auprc_thresholds
        ).to(device),
    }

    metrics = {}
    for metric_name, metric_fn in metric_fns.items():
        print(f"Computing {metric_name}...")
        if metric_name == "auprc":
            metrics[metric_name] = metric_fn(probs, targets).item()
        else:
            metrics[metric_name] = metric_fn(preds, targets).item()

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
