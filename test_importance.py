# test_importance.py

from pytorch_forecasting import TemporalFusionTransformer

from src.data_prep import load_data, create_datasets
from src.predict import save_interpretation_plot

data, special_days = load_data()

training, validation = create_datasets(
    data,
    special_days,
)

val_dl = validation.to_dataloader(
    train=False,
    batch_size=256,
    num_workers=0,
)

model = TemporalFusionTransformer.load_from_checkpoint(
    "models/tft-best.ckpt"
)

save_interpretation_plot(
    model,
    val_dl,
)