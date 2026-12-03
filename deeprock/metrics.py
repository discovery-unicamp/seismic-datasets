import torch
import torch.nn.functional as F
from torchmetrics import Metric


class BinaryTGSMeanIoU(Metric):
    """
    TGS Salt-like metric: mean precision over IoU thresholds.

    1. Binarize predictions using pred_threshold.
    2. Compute per-sample IoU.
    3. For each IoU threshold, check if IoU > threshold.
    4. Average over thresholds and samples.

    Supports ignore_index in target.
    """

    higher_is_better = True
    full_state_update = False

    def __init__(
        self,
        pred_threshold: float = 0.5,
        iou_thresholds=None,
        ignore_index: int | None = None,
        eps: float = 1e-7,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.pred_threshold = pred_threshold
        self.ignore_index = ignore_index
        self.eps = eps

        if iou_thresholds is None:
            iou_thresholds = torch.arange(0.50, 1.00, 0.05)
        elif isinstance(iou_thresholds, (float, int)):
            iou_thresholds = torch.tensor([float(iou_thresholds)])
        else:
            iou_thresholds = torch.tensor(iou_thresholds, dtype=torch.float32)

        self.register_buffer("iou_thresholds", iou_thresholds)

        self.add_state("score_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """
        preds:
            Shape (N, H, W) or (N, 1, H, W).
            Can be probabilities in [0, 1], logits, or binary masks.

        target:
            Shape (N, H, W) or (N, 1, H, W).
            Binary labels: 0/1, with optional ignore_index.
        """
        if preds.shape != target.shape:
            raise ValueError(
                f"preds and target must have the same shape, "
                f"got preds={preds.shape}, target={target.shape}"
            )

        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
            target = target.unsqueeze(1)

        if preds.ndim != 4:
            raise ValueError(
                "Expected preds and target with shape (N, H, W) or (N, 1, H, W)"
            )

        n = preds.shape[0]

        # If logits are passed, convert to probabilities.
        if preds.dtype.is_floating_point:
            if preds.min() < 0 or preds.max() > 1:
                preds = preds.sigmoid()

        pred_bin = preds >= self.pred_threshold

        pred_flat = pred_bin.reshape(n, -1)
        target_flat = target.reshape(n, -1)

        if self.ignore_index is not None:
            valid = target_flat != self.ignore_index
        else:
            valid = torch.ones_like(target_flat, dtype=torch.bool)

        target_bin = target_flat == 1

        valid_pixels = valid.sum(dim=1)

        intersection = (pred_flat & target_bin & valid).sum(dim=1).float()
        union = ((pred_flat | target_bin) & valid).sum(dim=1).float()

        # TGS convention:
        # if prediction and target are both empty, IoU = 1.
        iou = torch.where(
            union > 0,
            intersection / (union + self.eps),
            torch.ones_like(union),
        )

        # Ignore samples with no valid pixels.
        valid_samples = valid_pixels > 0
        if valid_samples.sum() == 0:
            return

        iou = iou[valid_samples]

        thresholds = self.iou_thresholds.to(iou.device)

        correct = iou[:, None] > thresholds[None, :]
        sample_scores = correct.float().mean(dim=1)

        self.score_sum += sample_scores.sum()
        self.n_samples += valid_samples.sum()

    def compute(self) -> torch.Tensor:
        return self.score_sum / self.n_samples.clamp_min(1)


class BinaryODS(Metric):
    higher_is_better = True
    full_state_update = False

    def __init__(
        self,
        thresholds=None,
        ignore_index: int | None = None,
        eps: float = 1e-7,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if thresholds is None:
            thresholds = torch.linspace(0.01, 0.99, 99)
        elif isinstance(thresholds, (float, int)):
            thresholds = torch.tensor([float(thresholds)])
        else:
            thresholds = torch.tensor(thresholds, dtype=torch.float32)

        self.register_buffer("thresholds", thresholds)
        self.ignore_index = ignore_index
        self.eps = eps

        n_t = len(thresholds)
        self.add_state("tp", default=torch.zeros(n_t), dist_reduce_fx="sum")
        self.add_state("fp", default=torch.zeros(n_t), dist_reduce_fx="sum")
        self.add_state("fn", default=torch.zeros(n_t), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        if preds.shape != target.shape:
            raise ValueError(
                f"preds and target must have same shape: {preds.shape} vs {target.shape}"
            )

        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
            target = target.unsqueeze(1)

        if preds.ndim != 4:
            raise ValueError("Expected shape (N,H,W) or (N,1,H,W)")

        if preds.dtype.is_floating_point and (preds.min() < 0 or preds.max() > 1):
            preds = preds.sigmoid()

        preds = preds.reshape(-1)
        target = target.reshape(-1)

        if self.ignore_index is not None:
            valid = target != self.ignore_index
            preds = preds[valid]
            target = target[valid]

        target_bin = target == 1
        thresholds = self.thresholds.to(preds.device)

        pred_bin = preds[:, None] >= thresholds[None, :]

        self.tp += (pred_bin & target_bin[:, None]).sum(dim=0).float()
        self.fp += (pred_bin & ~target_bin[:, None]).sum(dim=0).float()
        self.fn += (~pred_bin & target_bin[:, None]).sum(dim=0).float()

    def compute(self) -> torch.Tensor:
        precision = self.tp / (self.tp + self.fp + self.eps)
        recall = self.tp / (self.tp + self.fn + self.eps)
        f1 = 2 * precision * recall / (precision + recall + self.eps)
        return f1.max()


class BinaryOIS(Metric):
    higher_is_better = True
    full_state_update = False

    def __init__(
        self,
        thresholds=None,
        ignore_index: int | None = None,
        eps: float = 1e-7,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if thresholds is None:
            thresholds = torch.linspace(0.01, 0.99, 99)
        elif isinstance(thresholds, (float, int)):
            thresholds = torch.tensor([float(thresholds)])
        else:
            thresholds = torch.tensor(thresholds, dtype=torch.float32)

        self.register_buffer("thresholds", thresholds)
        self.ignore_index = ignore_index
        self.eps = eps

        self.add_state("score_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        if preds.shape != target.shape:
            raise ValueError(
                f"preds and target must have same shape: {preds.shape} vs {target.shape}"
            )

        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
            target = target.unsqueeze(1)

        if preds.ndim != 4:
            raise ValueError("Expected shape (N,H,W) or (N,1,H,W)")

        if preds.dtype.is_floating_point and (preds.min() < 0 or preds.max() > 1):
            preds = preds.sigmoid()

        n = preds.shape[0]
        preds = preds.reshape(n, -1)
        target = target.reshape(n, -1)

        if self.ignore_index is not None:
            valid = target != self.ignore_index
        else:
            valid = torch.ones_like(target, dtype=torch.bool)

        target_bin = target == 1
        valid_samples = valid.sum(dim=1) > 0

        if valid_samples.sum() == 0:
            return

        preds = preds[valid_samples]
        target_bin = target_bin[valid_samples]
        valid = valid[valid_samples]

        thresholds = self.thresholds.to(preds.device)

        pred_bin = preds[:, :, None] >= thresholds[None, None, :]

        tp = (pred_bin & target_bin[:, :, None] & valid[:, :, None]).sum(dim=1).float()
        fp = (pred_bin & ~target_bin[:, :, None] & valid[:, :, None]).sum(dim=1).float()
        fn = (~pred_bin & target_bin[:, :, None] & valid[:, :, None]).sum(dim=1).float()

        precision = tp / (tp + fp + self.eps)
        recall = tp / (tp + fn + self.eps)
        f1 = 2 * precision * recall / (precision + recall + self.eps)

        best_f1_per_sample = f1.max(dim=1).values

        self.score_sum += best_f1_per_sample.sum()
        self.n_samples += best_f1_per_sample.numel()

    def compute(self) -> torch.Tensor:
        return self.score_sum / self.n_samples.clamp_min(1)


class MulticlassBoundaryIoU(Metric):
    """
    Multiclass Boundary IoU for 2D images or 3D volumes.

    1. Convert predictions to class labels.
    2. Find voxels within boundary_width of a class boundary.
    3. Compute intersection and union for each class boundary band.
    4. Return the macro average of per-class Boundary IoU.

    Set num_classes=6 and boundary_width=2 to match the SEAM-AI v5
    volumetric Boundary IoU configuration.
    """

    higher_is_better = True
    full_state_update = False

    def __init__(
        self,
        num_classes: int = 6,
        boundary_width: int = 2,
        pred_threshold: float = 0.5,
        ignore_index: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if boundary_width < 1:
            raise ValueError("boundary_width must be >= 1")

        self.num_classes = num_classes
        self.boundary_width = boundary_width
        self.pred_threshold = pred_threshold
        self.ignore_index = ignore_index

        self.add_state(
            "intersection",
            default=torch.zeros(num_classes, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "union",
            default=torch.zeros(num_classes, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def _normalize_labels(self, tensor: torch.Tensor, name: str) -> torch.Tensor:
        """Return class labels with shape (N, spatial...)."""
        if tensor.ndim in (4, 5) and tensor.shape[1] == 1:
            tensor = tensor.squeeze(1)

        if tensor.ndim not in (3, 4):
            raise ValueError(
                f"Expected {name} with shape (N,H,W), (N,1,H,W), "
                f"(N,D,H,W), or (N,1,D,H,W); got {tuple(tensor.shape)}"
            )
        return tensor

    def _to_labels(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Convert class scores, binary scores, or class labels to hard labels."""
        if preds.ndim == target.ndim + 1:
            if preds.shape[1] == self.num_classes:
                return preds.argmax(dim=1)
            if preds.shape[1] == 1 and tuple(preds.shape[2:]) == tuple(target.shape[1:]):
                scores = preds[:, 0]
                if self.num_classes == 2:
                    if scores.dtype.is_floating_point and (scores.min() < 0 or scores.max() > 1):
                        scores = scores.sigmoid()
                    return (scores >= self.pred_threshold).long()
                return scores.long()
            raise ValueError(
                f"Expected {self.num_classes} prediction channels, got {preds.shape[1]}"
            )

        preds = self._normalize_labels(preds, "preds")
        if preds.shape != target.shape:
            raise ValueError(
                f"preds and target must have the same shape, "
                f"got preds={tuple(preds.shape)}, target={tuple(target.shape)}"
            )

        if self.num_classes == 2 and preds.dtype.is_floating_point:
            if preds.min() < 0 or preds.max() > 1:
                preds = preds.sigmoid()
            return (preds >= self.pred_threshold).long()
        return preds.long()

    def _boundary_map(self, labels: torch.Tensor) -> torch.Tensor:
        """Return the multiclass boundary map using a 2D/3D local footprint."""
        spatial_dims = labels.ndim - 1
        width = self.boundary_width
        kernel_size = 2 * width + 1
        padding = [width, width] * spatial_dims
        padded = F.pad(labels.unsqueeze(1).float(), padding, mode="constant", value=-1)

        if spatial_dims == 2:
            local_max = F.max_pool2d(padded, kernel_size=kernel_size, stride=1)
            local_min = -F.max_pool2d(-padded, kernel_size=kernel_size, stride=1)
        else:
            local_max = F.max_pool3d(padded, kernel_size=kernel_size, stride=1)
            local_min = -F.max_pool3d(-padded, kernel_size=kernel_size, stride=1)

        return (local_min != local_max)[:, 0]

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """
        preds:
            Shape (N,H,W), (N,C,H,W), (N,D,H,W), or (N,C,D,H,W).
            Can be class labels, binary scores, or per-class logits/scores.

        target:
            Shape (N,H,W), (N,1,H,W), (N,D,H,W), or (N,1,D,H,W).
            Integer class labels in [0, num_classes), with optional ignore_index.
        """
        target = self._normalize_labels(target, "target")
        preds = self._to_labels(preds, target)

        if preds.shape != target.shape:
            raise ValueError(
                f"preds and target must have the same shape, "
                f"got preds={tuple(preds.shape)}, target={tuple(target.shape)}"
            )
        if torch.any((target < 0) | (target >= self.num_classes)):
            invalid = (target < 0) | (target >= self.num_classes)
            if self.ignore_index is None or torch.any(target[invalid] != self.ignore_index):
                raise ValueError(f"target labels must be in [0, {self.num_classes})")
        if torch.any((preds < 0) | (preds >= self.num_classes)):
            raise ValueError(f"prediction labels must be in [0, {self.num_classes})")

        if self.ignore_index is not None:
            valid = target != self.ignore_index
        else:
            valid = torch.ones_like(target, dtype=torch.bool)

        target_boundary = self._boundary_map(target)
        prediction_boundary = self._boundary_map(preds)

        intersections = []
        unions = []
        for class_id in range(self.num_classes):
            target_band = (target == class_id) & target_boundary & valid
            prediction_band = (preds == class_id) & prediction_boundary & valid
            intersections.append((target_band & prediction_band).sum())
            unions.append((target_band | prediction_band).sum())

        self.intersection += torch.stack(intersections).to(self.intersection.device)
        self.union += torch.stack(unions).to(self.union.device)

    def compute(self) -> torch.Tensor:
        if torch.any(self.union == 0):
            raise ValueError("Boundary IoU is undefined for a class with an empty boundary union")
        per_class_iou = self.intersection.double() / self.union.double()
        return per_class_iou.mean()
