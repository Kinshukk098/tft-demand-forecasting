import numpy as np
import pandas as pd

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.examples import get_stallion_data

MAX_PREDICTION_LENGTH = 6
MAX_ENCODER_LENGTH = 24


def load_data():
    """
    Load the Stallion beer-sales dataset and engineer features.

    Returns:
        data         -- cleaned DataFrame with all features
        special_days -- list of holiday/event column names
    """

    print("Loading Stallion dataset...")
    data = get_stallion_data()

    data["time_idx"] = (
        data["date"].dt.year * 12
        + data["date"].dt.month
    )
    data["time_idx"] -= data["time_idx"].min()

    data["month"] = (
        data["date"]
        .dt.month
        .astype(str)
        .astype("category")
    )

    data["log_volume"] = np.log(
        data["volume"] + 1e-8
    )

    data["avg_volume_by_sku"] = (
        data.groupby(
            ["time_idx", "sku"],
            observed=True
        )["volume"]
        .transform("mean")
    )

    data["avg_volume_by_agency"] = (
        data.groupby(
            ["time_idx", "agency"],
            observed=True
        )["volume"]
        .transform("mean")
    )

    special_days = [
        "easter_day",
        "good_friday",
        "new_year",
        "christmas",
        "labor_day",
        "independence_day",
        "revolution_day_memorial",
        "regional_games",
        "fifa_u_17_world_cup",
        "football_gold_cup",
        "beer_capital",
        "music_fest",
    ]

    data[special_days] = (
        data[special_days]
        .apply(
            lambda col: col.map(
                {0: "-", 1: col.name}
            )
        )
        .astype("category")
    )

    print(
        f"Rows: {len(data):,} | "
        f"Agencies: {data['agency'].nunique()} | "
        f"SKUs: {data['sku'].nunique()}"
    )

    return data, special_days

def create_datasets(data, special_days):
    """
    Create training and validation TimeSeriesDataSet objects.
    """

    training_cutoff = (
        data["time_idx"].max() - MAX_PREDICTION_LENGTH
    )

    training = TimeSeriesDataSet(
        data[data.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="volume",
        group_ids=["agency", "sku"],

        min_encoder_length=MAX_ENCODER_LENGTH // 2,
        max_encoder_length=MAX_ENCODER_LENGTH,

        min_prediction_length=1,
        max_prediction_length=MAX_PREDICTION_LENGTH,

        static_categoricals=[
            "agency",
            "sku",
        ],

        time_varying_known_categoricals=[
            "special_days",
            "month",
        ],

        variable_groups={
            "special_days": special_days
        },

        time_varying_known_reals=[
            "time_idx",
            "price_regular",
            "discount_in_percent",
        ],

        time_varying_unknown_reals=[
            "volume",
            "log_volume",
            "avg_volume_by_agency",
            "avg_volume_by_sku",
        ],

        target_normalizer=GroupNormalizer(
            groups=["agency", "sku"],
            transformation="softplus",
        ),

        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        data,
        predict=True,
        stop_randomization=True,
    )

    print(
        f"Training samples: {len(training):,} | "
        f"Validation samples: {len(validation):,}"
    )

    return training, validation