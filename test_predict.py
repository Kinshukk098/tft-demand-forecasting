from pytorch_forecasting import TemporalFusionTransformer

from src.data_prep import load_data, create_datasets
from src.predict import save_prediction_plots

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

save_prediction_plots(
    model,
    val_dl,
    n_plots=4,
)