import os
import warnings

warnings.filterwarnings("ignore")


def main():
    from src.data_prep import load_data, create_datasets
    from src.model import build_tft
    from src.train import get_dataloaders, train
    from src.predict import (
        save_prediction_plots,
        save_interpretation_plot,
    )
    from pytorch_forecasting import TemporalFusionTransformer

    print("=" * 60)
    print(" Temporal Fusion Transformer -- Demand Forecasting")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/4] Loading and preparing data...")
    data, special_days = load_data()

    print(
        f" Date range: {data['date'].min().date()} "
        f"to {data['date'].max().date()}"
    )

    # Step 2: Create datasets
    print("\n[2/4] Creating TFT dataset objects...")
    training, validation = create_datasets(
        data,
        special_days,
    )

    # Step 3: Build model and train
    print("\n[3/4] Building model and starting training...")
    print(" (Early stopping is active -- may finish before 30 epochs)")

    tft = build_tft(training)

    train_dl, val_dl = get_dataloaders(
        training,
        validation,
    )

    trainer, best_path = train(
        tft,
        train_dl,
        val_dl,
        max_epochs=30,
    )

    # Step 4: Generate output plots
    print("\n[4/4] Generating prediction plots...")

    best_tft = TemporalFusionTransformer.load_from_checkpoint(
        best_path
    )

    save_prediction_plots(
        best_tft,
        val_dl,
        n_plots=4,
    )

    save_interpretation_plot(
        best_tft,
        val_dl,
    )

    print("\n" + "=" * 60)
    print(" Training complete!")
    print(" Plots --> outputs/predictions.png")
    print(" Plots --> outputs/variable_importance.png")
    print(f" Model --> {best_path}")
    print("\n Launch dashboard:")
    print("     streamlit run app/dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    main()