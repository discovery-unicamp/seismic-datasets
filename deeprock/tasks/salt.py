from deeprock.metrics import BinaryTGSMeanIoU
from deeprock.tasks.base import BinaryTask
from deeprock.datamodules.salt import SaltDataModule

from pathlib import Path
import json
from typing import List, Union

import numpy as np
from torchmetrics.classification import (
    # binary
    BinaryF1Score,
    BinaryJaccardIndex,
)
import lightning as L

from deeprock.model import DeepRockModel


class SaltTask(BinaryTask):
    def __init__(self, **datamodule_kwargs):
        super().__init__(SaltDataModule, **datamodule_kwargs)

    @property
    def metrics(self):
        metrics = super().metrics
        metrics["tgs-iou"] = BinaryTGSMeanIoU(
            pred_threshold=self.threshold, ignore_index=-1
        )
        return metrics

    def eval(
        self,
        model: DeepRockModel,
        logs_dir: Path,
        execution_id: int,
        ckpt_path: Path,
        ckpt_name: str,
        accelerator: str = "gpu",
        devices: Union[str, int, List[int]] = 1,
        precision: str = "32-true",
        **kwargs,
    ):
        # best threshold on validation set
        val_trainer = L.Trainer(accelerator=accelerator, devices=devices, precision=precision, logger=False, enable_checkpointing=False)  # type: ignore
        thresholds = np.round(np.linspace(0.05, 0.95, 19), decimals=3)
        metrics = {}
        for th in thresholds:
            metrics[f"f1-{th:.2f}"] = BinaryF1Score(threshold=th, ignore_index=-1)
            metrics[f"iou-{th:.2f}"] = BinaryJaccardIndex(threshold=th, ignore_index=-1)
            metrics[f"tgs-iou-{th:.2f}"] = BinaryTGSMeanIoU(
                threshold=th, ignore_index=-1
            )

        model.metrics["val"] = metrics
        val_trainer.validate(model, datamodule=self.datamodule, ckpt_path=ckpt_path)

        f1 = {}
        iou = {}
        tgs_iou = {}
        for th in thresholds:
            f1[th] = float(val_trainer.callback_metrics[f"val_f1-{th:.2f}"].item())
            iou[th] = float(val_trainer.callback_metrics[f"val_iou-{th:.2f}"].item())
            tgs_iou[th] = float(
                val_trainer.callback_metrics[f"val_tgs-iou-{th:.2f}"].item()
            )
        f1_best_thr = max(f1, key=f1.get)  # type: ignore
        iou_best_thr = max(iou, key=iou.get)  # type: ignore
        tgs_iou_best_thr = max(tgs_iou, key=tgs_iou.get)  # type: ignore

        _log_dir = self._interpolate_eval_log_dir(logs_dir, execution_id, ckpt_name)
        _log_dir.mkdir(parents=True, exist_ok=True)
        th_search_path = _log_dir / "th_search.json"

        with open(th_search_path, "w") as f:
            json.dump(
                {
                    "search_space": list(thresholds),
                    "f1": {
                        "best": f1_best_thr,
                        "search": f1,
                    },
                    "iou": {
                        "best": iou_best_thr,
                        "search": iou,
                    },
                    "tgs_iou": {
                        "best": tgs_iou_best_thr,
                        "search": tgs_iou,
                    },
                },
                f,
                indent=4,
            )
        self.threshold = tgs_iou_best_thr
        model.metrics["test"] = self.metrics

        return super().eval(
            model=model,
            logs_dir=logs_dir,
            execution_id=execution_id,
            ckpt_path=ckpt_path,
            ckpt_name=ckpt_name,
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            **kwargs,
        )
