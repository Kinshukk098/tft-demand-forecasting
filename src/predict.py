import os
from unittest import result

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

OUTPUTS_DIR = "outputs"


def save_prediction_plots(
    tft_model,
    val_dl,
    n_plots: int = 4,
) -> str:
    """
    Plot predicted quantiles vs actual values for n_plots time series.
    """

    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    out_path = os.path.join(
        OUTPUTS_DIR,
        "predictions.png",
    )

    print("Running inference on validation set...")

    result = tft_model.predict(
    val_dl,
    mode="raw",
    return_x=True,
    )

    raw_preds = result.output
    x = result.x

    n_cols = 2
    n_rows = (n_plots + 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows),
    )

    axes = axes.flatten()

    for i in range(min(n_plots, len(axes))):
        tft_model.plot_prediction(
            x,
            raw_preds,
            idx=i,
            ax=axes[i],
            add_loss_to_title=True,
        )

    for j in range(n_plots, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(
        "TFT Predictions vs Actuals (Validation Set)",
        fontsize=14,
        y=1.01,
    )

    plt.tight_layout()

    fig.savefig(
        out_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {out_path}")

    return out_path


def save_interpretation_plot(
    tft_model,
    val_dl,
) -> str:
    """
    Generate Variable Importance plots from TFT.
    """

    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    out_path = os.path.join(
        OUTPUTS_DIR,
        "variable_importance.png",
    )

    print("Computing variable importance...")

    result = tft_model.predict(
        val_dl,
        mode="raw",
        return_x=True,
    )

    raw_preds = result.output
    x = result.x

    interpretation = tft_model.interpret_output(
        raw_preds,
        reduction="sum",
    )

    figs = tft_model.plot_interpretation(
        interpretation
    )

    print(type(figs))

    if isinstance(figs, dict):

        print(figs.keys())

        for name, fig in figs.items():

            save_path = os.path.join(
                OUTPUTS_DIR,
                f"{name}.png"
            )

            fig.savefig(
                save_path,
                dpi=150,
                bbox_inches="tight",
            )

            plt.close(fig)

            print(f"Saved: {save_path}")

        return os.path.join(
            OUTPUTS_DIR,
            "encoder_variables.png"
        )

    else:

        figs.savefig(
            out_path,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(figs)

        print(f"Saved: {out_path}")

        return out_path