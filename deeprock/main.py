import argparse
import copy
import os
from pathlib import Path
from typing import List, Union, Literal, Callable, Optional, Tuple, Dict, Any

import torch
from torch import nn
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger


from deeprock.datamodules import (
    DeepRockDataModule,
    ChannelIdentificationDataModule,
    FaciesDataModule,
    FaultsDataModule,
    SaltDataModule,
    SeismicAttributeDataModule,
    SuperResolutionDataModule,
)
from deeprock.model import DeepRockModel
from deeprock.prediction_heads.linear import LinearSegmentationHead

TASKS: Dict[str, Tuple[Callable[..., DeepRockDataModule], Dict[str, Any]]] = {
    "channel_identification:cigChannel": (
        ChannelIdentificationDataModule,
        {"dataset": "cigChannel"},
    ),
    "facies:aicrowd_seamai": (FaciesDataModule, {"dataset": "aicrowd_seamai"}),
    "faults:thebe": (FaultsDataModule, {"dataset": "thebe"}),
    "salt:tgs": (SaltDataModule, {"dataset": "tgs"}),
    "seismic_attribute_computation:F3:envelope": (
        SeismicAttributeDataModule,
        {"dataset": "F3", "attribute": "envelope"},
    ),
    "seismic_attribute_computation:F3:semblance": (
        SeismicAttributeDataModule,
        {"dataset": "F3", "attribute": "semblance"},
    ),
    "super_resolution:seismic_super_resolution": (
        SuperResolutionDataModule,
        {"dataset": "seismic_super_resolution"},
    ),
}

PREDICTION_HEADS: Dict[str, Callable[..., nn.Module]] = {
    "linear": LinearSegmentationHead
}


def checkpointing_callbacks(ckpt_path: Path):
    checkpoint_val = ModelCheckpoint(
        dirpath=ckpt_path,
        filename="best-val-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
    )
    checkpoint_train = ModelCheckpoint(
        dirpath=ckpt_path,
        filename="best-train-{epoch:02d}-{train_loss:.4f}",
        monitor="train_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
    )
    checkpoint_last = ModelCheckpoint(
        dirpath=ckpt_path,
        save_last=True,
        save_top_k=0,
        monitor=None,
    )
    return checkpoint_val, checkpoint_train, checkpoint_last


def eval_checkpoint(
    model: DeepRockModel,
    datamodule: DeepRockDataModule,
    checkpoint: Path,
    logs_dir: Path,
    run_name: str,
    device: Literal["cpu", "gpu"] = "gpu",
):
    logger = CSVLogger(save_dir=logs_dir, version=run_name)
    test_trainer = L.Trainer(accelerator=device, logger=logger)

    test_trainer.test(model, datamodule=datamodule, ckpt_path=checkpoint)


def vit_adapter(
    backbone: nn.Module, input_data: torch.Tensor, task_type: str
) -> torch.Tensor:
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


def benchmark(
    backbone: nn.Module,
    task: str,
    root_dir: Path,
    logs_dir: Path,
    prediction_head: Union[Literal["linear"], nn.Module] = "linear",
    backbone_adapter: Optional[Callable] = None,
    epochs: int = 100,
    learning_rate: Union[float, Tuple[float, float]] = 1e-4,
    freeze_backbone: bool = False,
    optimizer: type = torch.optim.Adam,
    norm: Optional[Literal["znorm", "clipnorm"]] = None,
    model_resolution: Optional[int] = None,
    patch_size: Optional[Tuple[int, int]] = None,
    channels: int = 3,
    enforce_interpolation: bool = True,
    device: Literal["cpu", "gpu"] = "gpu",
):
    """ """

    selected_task = TASKS.get(task)
    if selected_task is None:
        raise ValueError(
            f"Invalid task: {task}! Task must be one of the following: {', '.join(TASKS)}"
        )

    datamodule = selected_task[0](
        root_dir=root_dir,
        norm=norm,
        model_resolution=model_resolution,
        patch_size=patch_size,
        channels=channels,
        **selected_task[1],
    )

    datamodule.setup()

    meta_data = torch.from_numpy(datamodule.train_dataset[0][0]).unsqueeze(0).to("meta")
    meta_backbone = copy.deepcopy(backbone).to("meta")
    meta_output = (
        meta_backbone(meta_data)
        if backbone_adapter is None
        else backbone_adapter(meta_backbone, meta_data, datamodule.task_type)
    )
    if isinstance(prediction_head, nn.Module):
        meta_ph = copy.deepcopy(prediction_head).to("meta")
        try:
            meta_ph(meta_output)
        except:
            raise RuntimeError("Prediction Head is incompatible with backbone output!")
    else:
        embed_dim = meta_output.shape[1]
        prediction_head = PREDICTION_HEADS[prediction_head](
            embed_dim=embed_dim,
            out_channels=datamodule.out_channels,
            model_resolution=None if enforce_interpolation else model_resolution,
        )

    if isinstance(learning_rate, float):
        learning_rate = [learning_rate, learning_rate]
    elif len(learning_rate) == 1:
        learning_rate = [learning_rate[0], learning_rate[0]]
    elif len(learning_rate) > 2:
        raise ValueError(
            "At most 2 learning rate values can be provided! One for the backbone and the second one for the prediction_head"
        )

    if freeze_backbone:
        learning_rate[0] = 0

    model = DeepRockModel(
        backbone=backbone,
        prediction_head=prediction_head,
        adapter=backbone_adapter,
        loss_fn=datamodule.loss,
        task_type=datamodule.task,
        learning_rate=learning_rate,
        train_metrics=datamodule.train_metrics,
        val_metrics=datamodule.val_metrics,
        test_metrics=datamodule.test_metrics,
        optimizer=optimizer,
    )

    logs_dir = Path(logs_dir) / os.path.join(*task.lower().split(":"))
    ckpt_dir = logs_dir / "checkpoints"
    CSVlogger = CSVLogger(save_dir=logs_dir, version="train")
    checkpoint_val, checkpoint_train, checkpoint_last = checkpointing_callbacks(
        ckpt_dir
    )

    trainer = L.Trainer(
        max_epochs=epochs,
        logger=CSVlogger,
        callbacks=[checkpoint_val, checkpoint_train, checkpoint_last],
        accelerator=device,
    )

    # Train + Val
    trainer.fit(model, datamodule)

    # Test Last Checkpoint
    eval_checkpoint(
        model,
        datamodule,
        checkpoint_last.last_model_path,
        logs_dir,
        "last",
        device=device,
    )
    # Test Best Val Loss
    eval_checkpoint(
        model,
        datamodule,
        checkpoint_val.best_model_path,
        logs_dir,
        "best_val",
        device=device,
    )
    # Test Best Train Loss
    eval_checkpoint(
        model,
        datamodule,
        checkpoint_train.best_model_path,
        logs_dir,
        "best_train",
        device=device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-f",
        "--filename",
        type=Path,
        help="Zarr file to compute mask",
        required=True,
    )

    parser.add_argument(
        "-c",
        "--chunk-shape",
        type=List[int],
        default=[128, 128, -1],
        help="Chunk to be used in mask computation",
    )

    parser.add_argument(
        "-e",
        "--eps",
        type=float,
        default=1e-5,
        help="Epsilon to be used in comparison between Min and Max, and also to check STD",
    )

    parser.add_argument(
        "-s",
        "--storage-format",
        type=str,
        default="YXZ",
        help="Storage format in disk. Defaults to YXZ",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file",
        required=True,
    )

    parser.add_argument(
        "-w",
        "--overwrite",
        action="store_true",
        help="Ignore if file already exists",
    )

    args = parser.parse_args()
