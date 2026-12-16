"""Task builders and metric definitions for DeepRock seismic benchmarks.

Available tasks:
    - ``facies:aicrowd_seamai``                      (multiclass | CrossEntropy | miou-macro)
    - ``binary_channel_identification:cigChannel``   (binary     | BCEDiceLoss  | iou_jaccard)
    - ``salt:tgs``                                   (binary     | BCEDiceLoss  | tgs-iou)
    - ``faults:thebe``                               (binary     | BCEDiceLoss  | auprc)
    - ``seismic_attribute_computation:F3:envelope``  (regression | MSEWithSqueeze | psnr)
    - ``seismic_attribute_computation:F3:semblance`` (regression | MSEWithSqueeze | psnr)
"""

from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import yaml
from torch import nn
from torchmetrics import (
    F1Score,
    JaccardIndex,
    MeanAbsoluteError,
    MeanSquaredError,
    Metric,
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryJaccardIndex,
    BinaryMatthewsCorrCoef,
    BinaryPrecision,
    BinaryRecall,
    BinarySpecificity,
)

import deeprock.datamodules as dm
from deeprock.loss import BCEDiceLoss, CrossEntropy, MSEWithSqueeze
from deeprock.metrics import BinaryODS, BinaryOIS, BinaryTGSMeanIoU

PathLike = Union[str, Path]
TaskReturn = Tuple[dm.DeepRockDataModule, Metric, nn.Module]


# =============================================================================
# Possible Metrics by Task Type
# =============================================================================

def get_binary_metrics(threshold: float = 0.5) -> Dict[str, Metric]:
    """Return all supported metrics for binary segmentation tasks."""
    kwargs = {"threshold": threshold, "ignore_index": -1}
    return {
        "pixel_accuracy": BinaryAccuracy(**kwargs),
        "precision": BinaryPrecision(**kwargs),
        "recall": BinaryRecall(**kwargs),
        "specificity": BinarySpecificity(**kwargs),
        "dice_f1": BinaryF1Score(**kwargs),
        "iou_jaccard": BinaryJaccardIndex(**kwargs),
        "mcc": BinaryMatthewsCorrCoef(**kwargs),
        "auprc": BinaryAveragePrecision(thresholds=100, ignore_index=-1),
        "tgs-iou": BinaryTGSMeanIoU(pred_threshold=threshold, ignore_index=-1),
        "ods": BinaryODS(ignore_index=-1),
        "ois": BinaryOIS(ignore_index=-1),
    }


def get_multiclass_metrics(num_classes: int) -> Dict[str, Metric]:
    """Return all supported metrics for multiclass segmentation tasks."""
    averages: Tuple[Literal["macro", "micro", "weighted"], ...] = (
        "macro",
        "micro",
        "weighted",
    )
    mious = {
        f"miou-{average}": JaccardIndex(
            num_classes=num_classes,
            task="multiclass",
            average=average,
            ignore_index=-1,
        )
        for average in averages
    }
    f1_scores = {
        f"f1-{average}": F1Score(
            num_classes=num_classes,
            task="multiclass",
            average=average,
            ignore_index=-1,
        )
        for average in averages
    }
    return {**mious, **f1_scores}


def get_regression_metrics() -> Dict[str, Metric]:
    """Return all supported metrics for regression tasks."""
    return {
        "mse": MeanSquaredError(),
        "mae": MeanAbsoluteError(),
        "psnr": PeakSignalNoiseRatio(),
        "ssim": StructuralSimilarityIndexMeasure(),
    }


# =============================================================================
# Task Builders (datamodule, default_metric, loss)
# =============================================================================
def facies_task(
    root_dir: PathLike,
    norm: Optional[Literal["znorm"]] = "znorm",
    batch_size: int = 8,
    eval_batch_size: int = 1,
    seed: int = 42,
    **datamodule_kwargs: Any,
) -> TaskReturn:
    """Build datamodule, default metric (mIoU-macro), and loss for Facies (AIcrowd SEAM-AI)."""
    datamodule = dm.FaciesDataModule(
        root_dir=root_dir,
        dataset="aicrowd_seamai",
        norm=norm,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        seed=seed,
        task_type="multiclass",
        **datamodule_kwargs,
    )
    metric = JaccardIndex(
        num_classes=datamodule.out_channels,
        task="multiclass",
        average="macro",
        ignore_index=-1,
    )
    loss = CrossEntropy()
    return datamodule, metric, loss


def binary_channel_identification_task(
    root_dir: PathLike,
    norm: Optional[Literal["znorm"]] = "znorm",
    batch_size: int = 128,
    eval_batch_size: int = 256,
    threshold: float = 0.5,
    seed: int = 42,
    **datamodule_kwargs: Any,
) -> TaskReturn:
    """Build datamodule, default metric (IoU/Jaccard), and loss for Binary Channel Identification (cigChannel)."""
    datamodule = dm.BinaryChannelIdentificationDataModule(
        root_dir=root_dir,
        dataset="cigChannel",
        norm=norm,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        seed=seed,
        task_type="binary",
        **datamodule_kwargs,
    )
    metric = BinaryJaccardIndex(threshold=threshold, ignore_index=-1)
    loss = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=None)
    return datamodule, metric, loss


def salt_task(
    root_dir: PathLike,
    norm: Optional[Literal["znorm"]] = "znorm",
    batch_size: int = 8,
    eval_batch_size: int = 1,
    threshold: float = 0.5,
    seed: int = 42,
    **datamodule_kwargs: Any,
) -> TaskReturn:
    """Build datamodule, default metric (TGS mIoU), and loss for Salt Segmentation (TGS)."""
    datamodule = dm.SaltDataModule(
        root_dir=root_dir,
        dataset="tgs",
        norm=norm,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        seed=seed,
        task_type="binary",
        **datamodule_kwargs,
    )
    metric = BinaryTGSMeanIoU(pred_threshold=threshold, ignore_index=-1)
    loss = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=None)
    return datamodule, metric, loss


def faults_task(
    root_dir: PathLike,
    norm: Optional[Literal["znorm"]] = "znorm",
    batch_size: int = 1024,
    eval_batch_size: int = 1,
    seed: int = 42,
    **datamodule_kwargs: Any,
) -> TaskReturn:
    """Build datamodule, default metric (AUPRC), and loss for Fault Segmentation (Thebe)."""
    datamodule = dm.FaultsDataModule(
        root_dir=root_dir,
        dataset="thebe",
        norm=norm,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        seed=seed,
        task_type="binary",
        **datamodule_kwargs,
    )
    metric = BinaryAveragePrecision(thresholds=100, ignore_index=-1)
    loss = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=None)
    return datamodule, metric, loss


def seismic_attribute_task(
    root_dir: PathLike,
    attribute: Literal["envelope", "semblance"] = "envelope",
    norm: Optional[Literal["znorm"]] = "znorm",
    batch_size: int = 8,
    eval_batch_size: int = 1,
    seed: int = 42,
    **datamodule_kwargs: Any,
) -> TaskReturn:
    """Build datamodule, default metric (PSNR), and loss for Seismic Attribute Calculation (F3)."""
    datamodule = dm.SeismicAttributeDataModule(
        root_dir=root_dir,
        dataset="F3",
        attribute=attribute,
        norm=norm,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        seed=seed,
        task_type="regression",
        **datamodule_kwargs,
    )
    metric = PeakSignalNoiseRatio()
    loss = MSEWithSqueeze()
    return datamodule, metric, loss


# =============================================================================
# Task Registry
# =============================================================================

TASKS: Dict[str, Tuple[Callable[..., TaskReturn], Dict[str, Any]]] = {
    "binary_channel_identification:cigChannel": (
        binary_channel_identification_task,
        {"batch_size": 128, "eval_batch_size": 256},
    ),
    "facies:aicrowd_seamai": (
        facies_task,
        {},
    ),
    "faults:thebe": (
        faults_task,
        {"batch_size": 1024},
    ),
    "salt:tgs": (
        salt_task,
        {},
    ),
    "seismic_attribute_computation:F3:envelope": (
        seismic_attribute_task,
        {"attribute": "envelope"},
    ),
    "seismic_attribute_computation:F3:semblance": (
        seismic_attribute_task,
        {"attribute": "semblance"},
    ),
}


def build_task(task: str, root_dir: PathLike, **kwargs: Any) -> TaskReturn:
    """Instantiate ``(datamodule, metric, loss)`` from a canonical task name."""
    if task not in TASKS:
        available = ", ".join(TASKS)
        raise ValueError(f"Invalid task '{task}'. Available tasks: {available}")
    task_fn, default_kwargs = TASKS[task]
    merged_kwargs = {**default_kwargs, **kwargs}
    return task_fn(root_dir=root_dir, **merged_kwargs)


# =============================================================================
# Few-Shot DataModule Instantiator
# =============================================================================

FEWSHOT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "fewshot.yaml"


def load_fewshot_config(
    config_path: PathLike = FEWSHOT_CONFIG_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Load the few-shot configuration YAML and index entries by canonical dataset name.

    Supports either a top-level list of dataset entries or a top-level mapping whose
    value contains that list (e.g. ``datasets: [...]``).
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Few-shot config file not found at '{path}'. "
            "Place the YAML file next to deeprock/main.py or pass config_path explicitly."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if isinstance(raw, dict):
        list_values = [v for v in raw.values() if isinstance(v, list)]
        if len(list_values) == 1:
            entries = list_values[0]
        elif "datasets" in raw and isinstance(raw["datasets"], list):
            entries = raw["datasets"]
        else:
            raise ValueError(
                f"Expected a list of dataset entries in '{path}', got keys: {list(raw.keys())}"
            )
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(f"Unsupported YAML structure in '{path}'.")

    config: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        dataset_name = entry["dataset"]
        data_sizes = {
            size_entry["name"]: {
                "num_samples": int(size_entry["num_samples"]),
                "total_batches": int(size_entry["total_batches"]),
            }
            for size_entry in entry.get("data_sizes", [])
        }
        config[dataset_name] = {
            "train_samples": int(entry["train_samples"]),
            "batch_size": int(entry["batch_size"]),
            "data_sizes": data_sizes,
        }
    return config


def fewshot_task(
    task: str,
    root_dir: PathLike,
    data_size: str,
    subset_type: Literal["random", "binary_tree", "first_n"] = "random",
    subset_kwargs: Optional[Dict[str, Any]] = None,
    drop_last_train: Optional[bool] = None,
    seed: int = 42,
    config_path: PathLike = FEWSHOT_CONFIG_PATH,
    **kwargs: Any,
) -> TaskReturn:
    """Instantiate ``(datamodule, metric, loss)`` configured from the few-shot YAML file.

    Parameters
    ----------
    task : str
        Canonical task name (see ``TASKS``), e.g. ``"binary_channel_identification:cigChannel"``.
    root_dir : PathLike
        Root data directory containing ``processed/``.
    data_size : str
        Name of a ``data_sizes`` entry in the few-shot YAML (e.g. ``"samples=2"``,
        ``"samples=10"``, ``"perc=1"``, ``"perc=5"``, ``"perc=10"``, ``"perc=50"``,
        ``"perc=100"``).
    subset_type : {"random", "binary_tree", "first_n"}, default="random"
        Subset sampling strategy applied to the training split.
    subset_kwargs : dict, optional
        Extra keyword arguments forwarded to the subset sampler. For ``"random"``,
        ``seed`` defaults to ``seed`` if not explicitly provided.
    drop_last_train : bool, optional
        Whether to drop the last incomplete training batch. Defaults to ``False`` when
        ``num_samples < batch_size`` (ensuring at least 1 batch) and ``True`` otherwise.
    seed : int, default=42
        Random seed forwarded to the DataModule (and to ``RandomSubset`` when
        ``subset_type="random"``).
    config_path : PathLike, default=Path(__file__).parent / "fewshot.yaml"
        Path to the few-shot YAML configuration file.
    **kwargs : Any
        Additional keyword arguments forwarded to ``build_task`` (e.g. ``norm``,
        ``batch_size``, ``eval_batch_size``, ``crop_size``, ``model_resolution``).

    Returns
    -------
    TaskReturn
        Tuple of ``(datamodule, metric, loss)`` with ``datamodule`` ready for ``setup()``.
    """
    fewshot_cfg = load_fewshot_config(config_path)
    if task not in fewshot_cfg:
        available = ", ".join(fewshot_cfg)
        raise ValueError(
            f"Task '{task}' not found in '{config_path}'. Available tasks: {available}"
        )

    task_cfg = fewshot_cfg[task]
    data_sizes = task_cfg["data_sizes"]
    if data_size not in data_sizes:
        available_sizes = ", ".join(data_sizes)
        raise ValueError(
            f"Invalid data_size '{data_size}' for task '{task}'. "
            f"Available data_sizes: {available_sizes}"
        )

    size_cfg = data_sizes[data_size]
    num_samples = size_cfg["num_samples"]
    train_samples = task_cfg["train_samples"]

    task_kwargs = {"batch_size": task_cfg["batch_size"], **kwargs}
    datamodule, metric, loss = build_task(
        task=task, root_dir=root_dir, seed=seed, **task_kwargs
    )

    if num_samples >= train_samples:
        if drop_last_train is not None:
            datamodule.drop_last_train = drop_last_train
        return datamodule, metric, loss

    resolved_subset_kwargs = dict(subset_kwargs or {})
    if subset_type == "random" and "seed" not in resolved_subset_kwargs:
        resolved_subset_kwargs["seed"] = seed

    datamodule.train_subset_type = subset_type
    datamodule.train_subset_size = num_samples
    datamodule.train_subset_kwargs = resolved_subset_kwargs
    datamodule.drop_last_train = (
        num_samples >= datamodule.batch_size
        if drop_last_train is None
        else drop_last_train
    )
    return datamodule, metric, loss



