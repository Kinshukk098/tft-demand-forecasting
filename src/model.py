from pytorch_forecasting import TemporalFusionTransformer, QuantileLoss


def build_tft(
    training_dataset,
    learning_rate: float = 0.03,
    hidden_size: int = 16,
    attention_head_size: int = 2,
    dropout: float = 0.1,
    hidden_continuous_size: int = 8,
) -> TemporalFusionTransformer:
    """
    Build a TFT model from a TimeSeriesDataSet.

    Args:
        training_dataset      -- your TimeSeriesDataSet (from data_prep.py)
        learning_rate         -- initial learning rate (scheduler adapts it)
        hidden_size           -- width of hidden layers (increase for more capacity)
        attention_head_size   -- number of attention heads
        dropout               -- dropout rate for regularisation (0=off, 0.3=aggressive)
        hidden_continuous_size -- width of continuous variable processing layers

    Returns:
        tft -- a TemporalFusionTransformer ready to be trained
    """

    tft = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        attention_head_size=attention_head_size,
        dropout=dropout,
        hidden_continuous_size=hidden_continuous_size,
        output_size=7,  # 7 quantiles: [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
        loss=QuantileLoss(),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )

    param_count = tft.size() / 1e3
    print(f"Model built — {param_count:.1f}k parameters")

    return tft