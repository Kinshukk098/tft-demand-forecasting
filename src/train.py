import os

import lightning.pytorch as pl
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)

from lightning.pytorch.loggers import TensorBoardLogger

CHECKPOINT_DIR = "models"
BATCH_SIZE = 64


def get_dataloaders(training, validation):
    """
    Create PyTorch DataLoaders from the TimeSeriesDataSet objects.

    IMPORTANT: num_workers=0 is REQUIRED on Windows.
    """

    train_dl = training.to_dataloader(
        train=True,
        batch_size=BATCH_SIZE,
        num_workers=0,
    )

    val_dl = validation.to_dataloader(
        train=False,
        batch_size=BATCH_SIZE * 10,
        num_workers=0,
    )

    return train_dl, val_dl


def train(
    tft_model,
    train_dl,
    val_dl,
    max_epochs: int = 30,
):
    """
    Train the TFT model.

    Returns:
        trainer
        best_path
    """

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    early_stop = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-4,
        patience=10,
        mode="min",
        verbose=True,
    )

    lr_logger = LearningRateMonitor()

    checkpoint = ModelCheckpoint(
        dirpath=CHECKPOINT_DIR,
        filename="tft-best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        verbose=True,
    )

    logger = TensorBoardLogger(
        "lightning_logs",
        name="tft",
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        enable_progress_bar=True,
        gradient_clip_val=0.1,
        callbacks=[
            early_stop,
            lr_logger,
            checkpoint,
        ],
        logger=logger,
    )

    trainer.fit(
        tft_model,
        train_dataloaders=train_dl,
        val_dataloaders=val_dl,
    )

    best_path = trainer.checkpoint_callback.best_model_path

    print(f"Best checkpoint saved: {best_path}")

    return trainer, best_path