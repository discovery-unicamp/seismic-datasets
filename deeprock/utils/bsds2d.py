from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch


THEBE_ORIGINAL_PANEL_SHAPE = (1537, 3174)
THEBE_BSDS_UPPER_BOUND = 800
THEBE_BSDS_LOWER_BOUND = 1300
THEBE_BSDS_SCALEFACTOR = 3.0
THEBE_BSDS_N_THRESHOLDS = 99
THEBE_BSDS_MAX_DIST = 0.0075


@dataclass(frozen=True)
class ThebeBSDS2DConfig:
    """Paper-aligned BSDS boundary evaluation settings for Thebe faults."""

    pybsds_path: Path | None = None
    upper_bound: int = THEBE_BSDS_UPPER_BOUND
    lower_bound: int = THEBE_BSDS_LOWER_BOUND
    scalefactor: float = THEBE_BSDS_SCALEFACTOR
    n_thresholds: int = THEBE_BSDS_N_THRESHOLDS
    max_dist: float = THEBE_BSDS_MAX_DIST
    max_panels: int | None = None
    progress: bool = True


@torch.no_grad()
def evaluate_thebe_bsds_from_model(
    model: torch.nn.Module,
    test_dataloader: Any,
    test_dataset: Any,
    config: ThebeBSDS2DConfig,
    device: torch.device | str,
) -> dict[str, float]:
    """Evaluate Thebe BSDS while keeping only one reconstructed panel in memory."""

    evaluate_boundaries, _backend_path = _load_an_evaluate_boundaries(
        config.pybsds_path
    )
    data_reader, label_reader = _get_thebe_patch_readers(test_dataset)
    patch_size = _require_tuple(data_reader.patch_size, "patch_size")
    patch_stride = _require_tuple(data_reader.patch_stride, "patch_stride")
    data_keys = [(path.parent.name, path.name) for path in data_reader.files]
    label_keys = [(path.parent.name, path.name) for path in label_reader.files]
    if data_keys != label_keys:
        raise ValueError("Thebe data and label readers must have aligned files.")

    thresholds = np.linspace(
        1.0 / float(config.n_thresholds + 1),
        float(config.n_thresholds) / float(config.n_thresholds + 1),
        int(config.n_thresholds),
    )
    count_r_overall = np.zeros((len(thresholds),), dtype=np.float64)
    sum_r_overall = np.zeros((len(thresholds),), dtype=np.float64)
    count_p_overall = np.zeros((len(thresholds),), dtype=np.float64)
    sum_p_overall = np.zeros((len(thresholds),), dtype=np.float64)
    count_r_best = 0.0
    sum_r_best = 0.0
    count_p_best = 0.0
    sum_p_best = 0.0

    panel_count = len(data_reader.files)
    if config.max_panels is not None:
        panel_count = min(panel_count, int(config.max_panels))
    if panel_count <= 0:
        raise ValueError("No Thebe test panels selected for BSDS evaluation.")

    panel_specs: list[tuple[int, int, int, int]] = []
    for panel_index in range(panel_count):
        rows, cols = _parse_panel_shape(data_reader.files[panel_index])
        row_patches, col_patches, patch_count = _panel_grid(
            rows=rows,
            cols=cols,
            patch_size=patch_size,
            patch_stride=patch_stride,
        )
        panel_specs.append((rows, cols, row_patches, col_patches))
        start, stop = _panel_logit_span(data_reader, panel_index, patch_count)
        if stop - start != patch_count:
            raise ValueError(
                f"Panel {panel_index} expected {patch_count} patches, got {stop - start}."
            )

    panels = range(panel_count)
    if config.progress:
        try:
            from tqdm.auto import tqdm

            panels = tqdm(panels, desc="BSDS2D[py-bsds500]", unit="panel")
        except Exception:
            pass

    model_device = torch.device(device)
    model = model.to(model_device)
    model.eval()
    dataloader_iter = iter(test_dataloader)
    batch_logits = torch.empty((0,), dtype=torch.float32)
    batch_offset = 0

    start_time = time.perf_counter()
    for panel_index in panels:
        rows, cols, row_patches, col_patches = panel_specs[panel_index]
        patch_count = row_patches * col_patches
        panel_chunks: list[torch.Tensor] = []
        remaining = patch_count

        while remaining > 0:
            if batch_offset >= len(batch_logits):
                try:
                    batch = next(dataloader_iter)
                except StopIteration as exc:
                    raise ValueError(
                        "BSDS evaluation needs complete test-panel predictions, "
                        f"but the dataloader ended while reading panel {panel_index}."
                    ) from exc
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                logits = model(x.to(model_device))
                if isinstance(logits, dict):
                    logits = logits["logits"]
                elif isinstance(logits, (list, tuple)):
                    logits = logits[0]
                batch_logits = logits.detach().cpu()
                batch_offset = 0

            take = min(remaining, len(batch_logits) - batch_offset)
            panel_chunks.append(batch_logits[batch_offset : batch_offset + take])
            batch_offset += take
            remaining -= take

        panel_logits = torch.cat(panel_chunks, dim=0)
        prob_panel = _reconstruct_panel_probs(
            logits=panel_logits,
            rows=rows,
            cols=cols,
            row_patches=row_patches,
            col_patches=col_patches,
            patch_size=patch_size,
            patch_stride=patch_stride,
        )
        gt_panel = np.load(label_reader.files[panel_index].as_posix())
        probs, gt = _prepare_for_bsds(prob_panel, gt_panel, config)

        count_r, sum_r, count_p, sum_p, _ = evaluate_boundaries(
            probs,
            gt,
            thresholds=thresholds,
            max_dist=float(config.max_dist),
            apply_thinning=False,
        )
        count_r = np.asarray(count_r, dtype=np.float64)
        sum_r = np.asarray(sum_r, dtype=np.float64)
        count_p = np.asarray(count_p, dtype=np.float64)
        sum_p = np.asarray(sum_p, dtype=np.float64)

        rec, prec, f1 = _compute_rec_prec_f1(count_r, sum_r, count_p, sum_p)
        best_idx = int(np.argmax(f1))

        count_r_overall += count_r
        sum_r_overall += sum_r
        count_p_overall += count_p
        sum_p_overall += sum_p
        count_r_best += float(count_r[best_idx])
        sum_r_best += float(sum_r[best_idx])
        count_p_best += float(count_p[best_idx])
        sum_p_best += float(sum_p[best_idx])

    rec_overall, prec_overall, f1_overall = _compute_rec_prec_f1(
        count_r_overall,
        sum_r_overall,
        count_p_overall,
        sum_p_overall,
    )
    ods_idx = int(np.argmax(f1_overall))
    rec_best, prec_best, f1_best = _compute_rec_prec_f1(
        np.asarray(count_r_best, dtype=np.float64),
        np.asarray(sum_r_best, dtype=np.float64),
        np.asarray(count_p_best, dtype=np.float64),
        np.asarray(sum_p_best, dtype=np.float64),
    )

    return {
        "ods": float(f1_overall[ods_idx]),
        "ods_threshold": float(thresholds[ods_idx]),
        "precision_at_ods": float(prec_overall[ods_idx]),
        "recall_at_ods": float(rec_overall[ods_idx]),
        "ois": float(f1_best),
        "precision_at_ois": float(prec_best),
        "recall_at_ois": float(rec_best),
        "area_pr": float(_area_under_pr(rec_overall, prec_overall)),
        "n_panels": float(panel_count),
        "elapsed_seconds": float(time.perf_counter() - start_time),
    }


def _load_an_evaluate_boundaries(
    pybsds_path: Path | None,
) -> tuple[
    Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    str,
]:
    errors: list[str] = []
    for candidate in _candidate_pybsds_paths(pybsds_path):
        candidate = candidate.resolve()
        if not (candidate / "bsds" / "evaluate_boundaries.py").exists():
            errors.append(f"{candidate}: missing bsds/evaluate_boundaries.py")
            continue
        if not list((candidate / "bsds").glob("correspond_pixels*.so")):
            errors.append(f"{candidate}: compiled correspond_pixels extension not found")
            continue
        try:
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            for module_name in (
                "bsds.evaluate_boundaries",
                "bsds.correspond_pixels",
                "bsds",
            ):
                sys.modules.pop(module_name, None)
            module = importlib.import_module("bsds.evaluate_boundaries")
            return module.evaluate_boundaries, candidate_str
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    detail = "; ".join(errors) if errors else "no candidate paths were checked"
    raise RuntimeError(
        "BSDS evaluation requires the paper's compiled py-bsds500 backend. "
        "Prepare it with `python deeprock/utils/setup_an_pybsds500.py`, "
        "or pass --bsds_pybsds_path pointing to CNNforFaultInterpretation/py-bsds500, "
        "or set AN_PYBSDS500_PATH. "
        f"Load errors: {detail}"
    )


def _candidate_pybsds_paths(pybsds_path: Path | None) -> list[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    values: list[Path | str | None] = [
        pybsds_path,
        os.environ.get("AN_PYBSDS500_PATH"),
        repo_root
        / ".cache"
        / "an_pybsds500"
        / "CNNforFaultInterpretation"
        / "py-bsds500",
        repo_root / ".cache" / "an_pybsds500" / "py-bsds500",
        repo_root / "third_party" / "CNNforFaultInterpretation" / "py-bsds500",
        repo_root / "third_party" / "an_pybsds500" / "py-bsds500",
    ]

    candidates: list[Path] = []
    for value in values:
        if value in (None, ""):
            continue
        path = Path(value).expanduser()
        for candidate in (
            path,
            path / "py-bsds500",
            path / "CNNforFaultInterpretation" / "py-bsds500",
        ):
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates


def _get_thebe_patch_readers(test_dataset: Any) -> tuple[Any, Any]:
    readers = getattr(test_dataset, "readers", None)
    if readers is None or len(readers) < 2:
        raise TypeError("Expected a SimpleDataset with Thebe data and label readers.")
    data_reader, label_reader = readers[0], readers[1]
    for reader in (data_reader, label_reader):
        for attr in ("files", "patch_size", "patch_stride", "patches"):
            if not hasattr(reader, attr):
                raise TypeError(f"Expected a NumpyPatchReader-like object with '{attr}'.")
    if data_reader.patch_size is None or data_reader.patch_stride is None:
        raise ValueError("Thebe BSDS evaluation requires patch-based test readers.")
    return data_reader, label_reader


def _require_tuple(value: Any, name: str) -> tuple[int, int]:
    if value is None or len(value) != 2:
        raise ValueError(f"Expected {name} with two spatial values.")
    return int(value[0]), int(value[1])


def _parse_panel_shape(path: Path) -> tuple[int, int]:
    rows, cols = path.stem.split("_")
    return int(rows), int(cols)


def _panel_grid(
    rows: int,
    cols: int,
    patch_size: tuple[int, int],
    patch_stride: tuple[int, int],
) -> tuple[int, int, int]:
    row_patches = ((rows - patch_size[0]) // patch_stride[0]) + 1
    col_patches = ((cols - patch_size[1]) // patch_stride[1]) + 1
    return row_patches, col_patches, row_patches * col_patches


def _panel_logit_span(
    reader: Any, panel_index: int, expected_count: int
) -> tuple[int, int]:
    stop = int(reader.patches[panel_index])
    start = 0 if panel_index == 0 else int(reader.patches[panel_index - 1])
    if stop - start != expected_count:
        raise ValueError(
            f"Panel {panel_index} expected {expected_count} patches, got {stop - start}."
        )
    return start, stop


def _reconstruct_panel_probs(
    logits: torch.Tensor,
    rows: int,
    cols: int,
    row_patches: int,
    col_patches: int,
    patch_size: tuple[int, int],
    patch_stride: tuple[int, int],
) -> np.ndarray:
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits[:, 0]
    if logits.ndim != 3:
        raise ValueError(
            f"Expected binary patch logits as (N,H,W), got {tuple(logits.shape)}"
        )
    if tuple(logits.shape[-2:]) != tuple(patch_size):
        raise ValueError(
            f"Expected patch logits with shape {patch_size}, got {tuple(logits.shape[-2:])}."
        )

    probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
    acc = np.zeros((rows, cols), dtype=np.float32)
    count = np.zeros((rows, cols), dtype=np.float32)
    patch_index = 0
    for row_idx in range(row_patches):
        for col_idx in range(col_patches):
            row = row_idx * patch_stride[0]
            col = col_idx * patch_stride[1]
            sl = (
                slice(row, row + patch_size[0]),
                slice(col, col + patch_size[1]),
            )
            acc[sl] += probs[patch_index]
            count[sl] += 1.0
            patch_index += 1
    if np.any(count == 0):
        raise ValueError("Patch reconstruction left uncovered pixels.")
    return acc / count


def _prepare_for_bsds(
    prob_panel: np.ndarray,
    gt_panel: np.ndarray,
    config: ThebeBSDS2DConfig,
) -> tuple[np.ndarray, np.ndarray]:
    prob = _center_crop_to_shape(
        np.asarray(prob_panel, dtype=np.float32), THEBE_ORIGINAL_PANEL_SHAPE
    )
    gt = _center_crop_to_shape(
        np.asarray(gt_panel, dtype=np.float32), THEBE_ORIGINAL_PANEL_SHAPE
    )

    h = min(prob.shape[0], gt.shape[0])
    w = min(prob.shape[1], gt.shape[1])
    prob = prob[:h, :w]
    gt = gt[:h, :w]

    upper = max(0, int(config.upper_bound))
    lower = min(h, int(config.lower_bound))
    if lower <= upper:
        raise ValueError(
            f"Invalid BSDS crop bounds for panel height {h}: {upper}:{lower}."
        )
    prob = prob[upper:lower, :]
    gt = gt[upper:lower, :]

    if float(config.scalefactor) != 1.0:
        import cv2

        out_h = max(1, int(prob.shape[0] / float(config.scalefactor)))
        out_w = max(1, int(prob.shape[1] / float(config.scalefactor)))
        prob = cv2.resize(prob.astype(np.float32, copy=False), (out_w, out_h))
        gt = cv2.resize(gt.astype(np.float32, copy=False), (out_w, out_h))

    prob = np.clip(prob, 0.0, 1.0).astype(np.float32, copy=False)
    gt = (gt > 0.5).astype(np.float32, copy=False)
    return prob, gt


def _center_crop_to_shape(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D panel, got shape {array.shape}.")
    target_h, target_w = int(shape[0]), int(shape[1])
    h, w = array.shape
    if h == target_h and w == target_w:
        return array
    if h < target_h or w < target_w:
        raise ValueError(
            f"Cannot crop panel shape {(h, w)} to larger original shape {(target_h, target_w)}."
        )
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    return array[top : top + target_h, left : left + target_w]


def _compute_rec_prec_f1(
    count_r: np.ndarray,
    sum_r: np.ndarray,
    count_p: np.ndarray,
    sum_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec = count_r / (sum_r + (sum_r == 0))
    prec = count_p / (sum_p + (sum_p == 0))
    f1 = 2.0 * prec * rec / (prec + rec + ((prec + rec) == 0))
    return rec, prec, f1


def _area_under_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    rec_unique, rec_unique_idx = np.unique(rec, return_index=True)
    prec_unique = prec[rec_unique_idx]
    if rec_unique.shape[0] <= 1:
        return 0.0
    prec_interp = np.interp(
        np.arange(0, 1, 0.01),
        rec_unique,
        prec_unique,
        left=0.0,
        right=0.0,
    )
    return float(prec_interp.sum() * 0.01)
