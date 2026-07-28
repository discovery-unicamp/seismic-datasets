from typing import Any, Dict, Optional, Union, Callable, Tuple, Literal

import lightning as L

import torch
from torchmetrics import Metric, MeanMetric
from minerva.models.loaders import LoadableModule

from minerva.models.nets import SimpleSupervisedModel


class DeepRockModel(L.LightningModule):

    def __init__(
        self,
        backbone: torch.nn.Module,
        prediction_head: torch.nn.Module,
        loss_fn: torch.nn.Module,
        task_type: Literal["binary", "regression", "segmentation"],
        adapter: Optional[
            Callable[[torch.nn.Module, torch.Tensor, str], torch.Tensor]
        ] = None,
        learning_rate: Tuple[float, float] = (1e-3, 1e-3),
        train_metrics: Optional[Dict[str, Metric]] = None,
        val_metrics: Optional[Dict[str, Metric]] = None,
        test_metrics: Optional[Dict[str, Metric]] = None,
        optimizer: type = torch.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lr_scheduler: Optional[type] = None,
        lr_scheduler_kwargs: Optional[Dict[str, Any]] = None,
        use_bsds_inference: bool = True,
    ):
        """
        Initializes the supervised model with training components and configs.

        Parameters
        ----------
        backbone : torch.nn.Module
            The backbone (feature extractor) model.
        prediction_head : torch.nn.Module
            The fully connected head. Use nn.Identity() if not required.
        loss_fn : torch.nn.Module
            Loss function to optimize during training.
        adapter : Callable, optional
            Function to transform backbone outputs before feeding into `fc`.
        learning_rate : float, default=1e-3
            Learning rate used for optimization.
        flatten : bool, default=True
            If True, flattens backbone outputs before `fc`.
        train_metrics : dict, optional
            TorchMetrics dictionary for training evaluation.
        val_metrics : dict, optional
            TorchMetrics dictionary for validation evaluation.
        test_metrics : dict, optional
            TorchMetrics dictionary for test evaluation.
        freeze_backbone : bool, default=False
            If True, backbone parameters are frozen during training.
        optimizer: type
            Optimizer class to be instantiated. By default, it is set to
            `torch.optim.Adam`. Should be a subclass of
            `torch.optim.Optimizer` (e.g., `torch.optim.SGD`).
        optimizer_kwargs : dict, optional
            Additional kwargs passed to the optimizer constructor.
        lr_scheduler : type, optional
            Learning rate scheduler class to be instantiated. By default, it is
            set to None, which means no scheduler will be used. Should be a
            subclass of `torch.optim.lr_scheduler.LRScheduler` (e.g.,
            `torch.optim.lr_scheduler.StepLR`).
        lr_scheduler_kwargs : dict, optional
            Additional kwargs passed to the scheduler constructor.
        """

        super().__init__()
        self.backbone = backbone
        self.prediction_head = prediction_head
        self.loss_fn = loss_fn
        self.adapter = adapter
        self.learning_rate = learning_rate
        self.task_type = task_type
        self.metrics = {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        }
        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs or {}
        self.running_train_loss = MeanMetric()
        self.use_bsds_inference = use_bsds_inference

        self._set_trainable_params()

    def _set_trainable_params(self):
        """Freeze the parameters of the backbone model if `freeze_backbone` is
        set to True."""
        if hasattr(self.backbone, "parameters"):
            for param in self.backbone.parameters():
                param.requires_grad = self.learning_rate[0] != 0

        if hasattr(self.prediction_head, "parameters"):
            for param in self.prediction_head.parameters():
                param.requires_grad = self.learning_rate[1] != 0

    def _loss_func(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Calculate the loss between the output and the input data.

        Parameters
        ----------
        y_hat : torch.Tensor
            The output data from the forward pass.
        y : torch.Tensor
            The input data/label.

        Returns
        -------
        torch.Tensor
            The loss value.
        """
        loss = self.loss_fn(y_hat, y)
        return loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass with the input data on the backbone model.

        Parameters
        ----------
        x : torch.Tensor
            The input data.

        Returns
        -------
        torch.Tensor
            The output data from the forward pass.
        """
        dims = x.shape[-2:]  # H, W
        x = (
            self.backbone(x)
            if self.adapter is None
            else self.adapter(self.backbone, x, self.task_type)
        )
        x = self.prediction_head(x, dims)
        return x

    def _compute_metrics(
        self, y_hat: torch.Tensor, y: torch.Tensor, step_name: str
    ) -> Dict[str, torch.Tensor]:
        """Calculate the metrics for the given step.

        Parameters
        ----------
        y_hat : torch.Tensor
            The output data from the forward pass.
        y : torch.Tensor
            The input data/label.
        step_name : str
            Name of the step. It will be used to get the metrics from the
            `self.metrics` attribute.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary with the metrics values.
        """
        if self.metrics[step_name] is None:
            return {}

        return {
            f"{step_name}_{metric_name}": metric.to(self.device)(y_hat, y)
            for metric_name, metric in self.metrics[step_name].items()
        }

    def _epoch_metrics(self, step_name: str) -> Dict[str, torch.Tensor]:
        """Calculate the metrics for the epoch and resets metrics.

        Parameters
        ----------
        step_name : str
            Name of the step. It will be used to get the metrics from the
            `self.metrics` attribute.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary with the metrics values.
        """
        if self.metrics.get(step_name) is None:
            return {}

        epoch_metrics = {
            f"epoch_{step_name}_{metric_name}": metric.compute()
            for metric_name, metric in self.metrics[step_name].items()
        }

        for metric in self.metrics[step_name].values():
            metric.reset()

        if step_name == "test":
            for metric_name, metric_value in epoch_metrics.items():
                self.log(
                    metric_name,
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    logger=True,
                )

    def _remove_padding(
        self, data: torch.Tensor, pad: Tuple[Tuple[int, int], Tuple[int, int]]
    ) -> torch.Tensor:
        sl = [slice(None)] * data.ndim
        for i, p in enumerate(pad):
            sl[i - 2] = slice(p[0], p[1])
        return data[tuple(sl)]

    def _activation_function(self, data: torch.Tensor):
        if self.task_type == "binary":
            return torch.sigmoid(data)
        elif self.task_type == "multiclass":
            return torch.softmax(data, dim=1)
        return data

    def _single_step(
        self, batch: torch.Tensor, batch_idx: int, step_name: str
    ) -> torch.Tensor:
        """Perform a single train/validation/test step. It consists in making a
        forward pass with the input data on the backbone model, computing the
        loss between the output and the input data, and logging the loss.

        Parameters
        ----------
        batch : torch.Tensor
            The input data. It must be a 2-element tuple of tensors, where the
            first tensor is the input data and the second tensor is the mask.
        batch_idx : int
            The index of the batch.
        step_name : str
            The name of the step. It will be used to log the loss. The possible
            values are: "train", "val" and "test". The loss will be logged as
            "{step_name}_loss".

        Returns
        -------
        torch.Tensor
            A tensor with the loss value.
        """
        x, y, metadata = batch
        if x.ndim == 5:  # patch inference
            x = x.squeeze(0)
        y_hat = self.forward(x)

        if "points" in metadata:  # Patch Inference
            y_hat = (
                self._remove_padding(y_hat, metadata["pad"][0])
                if "pad" in metadata
                else y_hat
            )
            y = (
                self._remove_padding(y, metadata["pad_label"][0])
                if "pad_label" in metadata
                else y
            )
            y_hat_full = torch.zeros(
                y_hat.shape[1], *y.shape[-2:], dtype=y_hat.dtype, device=y_hat.device
            )
            weights = torch.zeros_like(y_hat_full)
            if not self.use_bsds_inference:
                y_hat = self._activation_function(y_hat)
            for points, part in zip(metadata["points"][0], y_hat):
                sl = tuple([slice(p, p + s) for p, s in zip([0, *points], part.shape)])
                y_hat_full[sl] += part
                weights[sl] += 1

            y_hat = y_hat_full / weights
            y_hat = (
                y_hat.unsqueeze(0) if y_hat.ndim == 3 else y_hat
            )  # unsqueeze batch_dim


        if self.task_type in ["regression", "binary"]:  # check if it is needed
            y = y.unsqueeze(1) if y.ndim == 3 else y
        if step_name == "test" and self.use_bsds_inference:
            # Here y and y_hat are complete panels (not patches), with shape B x C x H x W
            # upper and lower bounds are the crop indices for the H dimension
            # y_hat = y_hat[:, :, 800:1300, :]
            #y = y[:, :, 800:1300, :]

            y_hat, y, metrics = bsds_inference(y_hat, y, scale_factor=1.0, upper_bound=0, lower_bound=1680)
            print(f"****After BSDS inference: y_hat shape: {y_hat.shape}, y shape: {y.shape}")
            for metric_name, metric_value in metrics.items():
                self.log(
                    metric_name,
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    logger=True,
                    sync_dist=True,  # Add sync_dist parameter and set always true
                    batch_size=len(y),
                )

        loss = self._loss_func(y_hat, y)

        self.log(
            f"{step_name}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,  # Add sync_dist parameter and set always true
            batch_size=len(y),
        )

        if step_name == "train":
            self.running_train_loss(loss)

        metrics = self._compute_metrics(y_hat, y, step_name)
        for metric_name, metric_value in metrics.items():
            self.log(
                metric_name,
                metric_value,
                on_step=step_name == "test",
                on_epoch=step_name != "test",
                prog_bar=False,
                logger=True,
                sync_dist=True,  # Add sync_dist parameter and set always true
                batch_size=len(y),
            )

        return loss

    def training_step(self, batch: torch.Tensor, batch_idx: int):
        return self._single_step(batch, batch_idx, step_name="train")

    def validation_step(self, batch: torch.Tensor, batch_idx: int):
        return self._single_step(batch, batch_idx, step_name="val")

    def test_step(self, batch: torch.Tensor, batch_idx: int):
        return self._single_step(batch, batch_idx, step_name="test")

    def on_train_epoch_end(self):
        self._epoch_metrics("train")
        self.running_train_loss.reset()

    def on_validation_epoch_end(self):
        self._epoch_metrics("val")
        current_avg_loss = self.running_train_loss.compute()
        self.log("train_loss", current_avg_loss)

    def on_test_epoch_end(self):
        self._epoch_metrics("test")

    def configure_optimizers(self):
        self._set_trainable_params()

        param_groups = [
            {"params": self.backbone.parameters(), "lr": self.learning_rate[0]},
            {"params": self.prediction_head.parameters(), "lr": self.learning_rate[1]},
        ]

        optimizer = self.optimizer(param_groups, **self.optimizer_kwargs)
        if self.lr_scheduler is None:
            return optimizer

        scheduler = self.lr_scheduler(optimizer, **self.lr_scheduler_kwargs)

        return [optimizer], [scheduler]

def bsds_inference(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    upper_bound: int = 800,
    lower_bound: int = 1300,
    scale_factor: float = 3.0,
    original_panel_shape: Tuple[int, int] = (1680, 3312),
    n_thresholds: int = 99,
    max_dist: float = 0.0075,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    import torch.nn.functional as F

    try:
        from torchmetrics.functional import auc as tm_auc
    except Exception:
        tm_auc = None

    if y_hat.ndim == 3:
        y_hat = y_hat.unsqueeze(1)
    if y.ndim == 3:
        y = y.unsqueeze(1)

    y_hat = torch.sigmoid(y_hat.float()).clamp(0.0, 1.0)
    y = y.float()

    def center_crop_to_shape(t: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        target_h, target_w = shape
        h, w = t.shape[-2:]

        if (h, w) == (target_h, target_w):
            return t

        if h < target_h or w < target_w:
            raise ValueError(
                f"Cannot crop tensor with shape {(h, w)} to larger shape {(target_h, target_w)}."
            )

        top = (h - target_h) // 2
        left = (w - target_w) // 2
        return t[..., top : top + target_h, left : left + target_w]

    # BSDS preprocessing
    y_hat = center_crop_to_shape(y_hat, original_panel_shape)
    y = center_crop_to_shape(y, original_panel_shape)

    y_hat = y_hat[..., upper_bound:lower_bound, :]
    y = y[..., upper_bound:lower_bound, :]

    if scale_factor != 1.0:
        out_h = max(1, int(y_hat.shape[-2] / scale_factor))
        out_w = max(1, int(y_hat.shape[-1] / scale_factor))

        y_hat = F.interpolate(
            y_hat,
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )

        y = F.interpolate(
            y,
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )

    y = (y > 0.5).bool()

    # Boundary matching tolerance, following BSDS-style relative max_dist
    h, w = y.shape[-2:]
    max_dist_px = max(1, int(round(max_dist * float((h**2 + w**2) ** 0.5))))
    kernel_size = 2 * max_dist_px + 1

    def dilate(mask: torch.Tensor) -> torch.Tensor:
        return (
            F.max_pool2d(
                mask.float(),
                kernel_size=kernel_size,
                stride=1,
                padding=max_dist_px,
            )
            > 0
        )

    thresholds = torch.linspace(
        1.0 / float(n_thresholds + 1),
        float(n_thresholds) / float(n_thresholds + 1),
        int(n_thresholds),
        device=y_hat.device,
    )

    precision_values = []
    recall_values = []
    f1_values = []

    eps = torch.tensor(1e-8, device=y_hat.device)

    gt = y
    gt_dilated = dilate(gt)

    for threshold in thresholds:
        pred = y_hat >= threshold
        pred_dilated = dilate(pred)

        # Approximate BSDS boundary matching:
        # prediction is correct if it falls close to GT
        matched_pred = pred & gt_dilated

        # GT is recovered if some prediction falls close to it
        matched_gt = gt & pred_dilated

        tp_precision = matched_pred.sum().float()
        pred_count = pred.sum().float()

        tp_recall = matched_gt.sum().float()
        gt_count = gt.sum().float()

        precision = tp_precision / (pred_count + eps)
        recall = tp_recall / (gt_count + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    precision_curve = torch.stack(precision_values)
    recall_curve = torch.stack(recall_values)
    f1_curve = torch.stack(f1_values)

    ods_idx = torch.argmax(f1_curve)

    # ODS: best threshold over the whole evaluated map/batch
    ods = f1_curve[ods_idx]
    ods_threshold = thresholds[ods_idx]
    precision_at_ods = precision_curve[ods_idx]
    recall_at_ods = recall_curve[ods_idx]

    # OIS: per-image best threshold, then average
    per_image_f1 = []

    for b in range(y_hat.shape[0]):
        image_f1 = []

        gt_b = gt[b : b + 1]
        gt_b_dilated = dilate(gt_b)

        for threshold in thresholds:
            pred_b = y_hat[b : b + 1] >= threshold
            pred_b_dilated = dilate(pred_b)

            matched_pred_b = pred_b & gt_b_dilated
            matched_gt_b = gt_b & pred_b_dilated

            p = matched_pred_b.sum().float() / (pred_b.sum().float() + eps)
            r = matched_gt_b.sum().float() / (gt_b.sum().float() + eps)
            f = 2.0 * p * r / (p + r + eps)

            image_f1.append(f)

        per_image_f1.append(torch.stack(image_f1).max())

    ois = torch.stack(per_image_f1).mean()

    # AUPRC from the boundary-matched precision-recall curve
    recall_sorted, order = torch.sort(recall_curve)
    precision_sorted = precision_curve[order]

    if tm_auc is not None:
        auprc = tm_auc(recall_sorted, precision_sorted)
    else:
        auprc = torch.trapezoid(precision_sorted, recall_sorted)

    metrics = {
        "bsds_ods": ods,
        "bsds_ois": ois,
        "bsds_odi": ois,  # alias, in case you meant ODI instead of OIS
        "bsds_auprc": auprc,
        "bsds_threshold_ods": ods_threshold,
        "bsds_precision_at_ods": precision_at_ods,
        "bsds_recall_at_ods": recall_at_ods,
    }

    return y_hat.float(), y.long(), metrics