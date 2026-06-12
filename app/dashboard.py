import os
import sys
import glob
import warnings

warnings.filterwarnings("ignore")

# Add project root to Python path so we can import from src/
sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

# ---- Page Config -----------------------------------------------------------
st.set_page_config(
    page_title="TFT Demand Forecasting",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ---- Caching (avoids reloading data/model on every click) ------------------

@st.cache_data
def load_raw_data():
    """Load the dataset once and cache it in memory."""
    from src.data_prep import load_data

    data, special_days = load_data()
    return data, special_days


@st.cache_resource
def load_model_and_val():
    """Load best model checkpoint and validation dataloader once, then cache."""
    
    checkpoints = glob.glob("models/*.ckpt")
    
    if not checkpoints:
        return None, None

    from pytorch_forecasting import TemporalFusionTransformer
    from src.data_prep import create_datasets

    data, special_days = load_raw_data()
    training, validation = create_datasets(data, special_days)

    best_ckpt = checkpoints[0]

    tft = TemporalFusionTransformer.load_from_checkpoint(best_ckpt)

    val_dl = validation.to_dataloader(
        train=False,
        batch_size=256,
        num_workers=0
    )

    return tft, val_dl
# ---- Sidebar Navigation ----------------------------------------------------

st.sidebar.title("TFT Dashboard")
st.sidebar.markdown("**Temporal Fusion Transformer**")
st.sidebar.markdown("Retail demand forecasting on the Stallion dataset.")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate to",
    ["Overview", "Data Explorer", "Predictions", "Variable Importance"],
)

# ---- Load resources --------------------------------------------------------

data, special_days = load_raw_data()
tft, val_dl = load_model_and_val()

# ============================================================================
# PAGE: Overview
# ============================================================================

if page == "Overview":

    st.title("TFT Demand Forecasting Dashboard")

    st.markdown("""
    This app visualises a **Temporal Fusion Transformer (TFT)** trained to forecast
    beer demand 6 months ahead across multiple agencies and SKUs.
    """)

    st.subheader("What is TFT?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        TFT (Google DeepMind, 2021) is a state-of-the-art architecture for
        **multi-horizon time series forecasting**. It combines:

        - **Variable Selection Networks** -- learn which inputs matter most
        - **LSTM Encoder/Decoder** -- capture local temporal patterns
        - **Multi-Head Attention** -- capture long-range dependencies
        - **Quantile Outputs** -- give uncertainty bands, not just a single line
        """)

    with col2:
        st.markdown("""
        **The Stallion Dataset** is a real-world beer sales dataset:

        - 10 agencies (distributors)
        - 3 SKUs (products)
        - 24 months of monthly data
        - Features: price, discounts, holidays, weather, industry trends

        **Task**: Forecast next 6 months of volume for each (agency, SKU) pair.
        """)

    st.divider()

    st.subheader("Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{len(data):,}")
    c2.metric("Unique Agencies", data["agency"].nunique())
    c3.metric("Unique SKUs", data["sku"].nunique())

    c4.metric(
        "Date Range",
        f"{data['date'].dt.year.min()} to {data['date'].dt.year.max()}"
    )

    st.divider()

    if tft is None:
        st.warning(
            "No trained model found in models/. Run `python main.py` first."
        )
    else:
        st.success(
            f"Trained model loaded successfully! Parameters: **{tft.size()/1e3:.1f}k**"
        )

# ============================================================================
# PAGE: Data Explorer
# ============================================================================

# ============================================================================
# PAGE: Data Explorer
# ============================================================================

elif page == "Data Explorer":

    st.title("Data Explorer")

    col1, col2 = st.columns(2)

    sel_agency = col1.selectbox(
        "Agency",
        ["All"] + sorted(data["agency"].unique().tolist())
    )

    sel_sku = col2.selectbox(
        "SKU",
        ["All"] + sorted(data["sku"].unique().tolist())
    )

    filtered = data.copy()

    if sel_agency != "All":
        filtered = filtered[filtered["agency"] == sel_agency]

    if sel_sku != "All":
        filtered = filtered[filtered["sku"] == sel_sku]

    # Volume time series plot
    st.subheader("Volume Over Time")

    fig, ax = plt.subplots(figsize=(14, 4))

    if sel_agency != "All" and sel_sku != "All":

        ax.plot(
            filtered["date"],
            filtered["volume"],
            linewidth=2,
            color="#1f77b4",
            marker="o",
            markersize=4
        )

        ax.set_title(
            f"Volume: Agency={sel_agency} / SKU={sel_sku}",
            fontsize=13
        )

    else:

        agg = filtered.groupby("date")["volume"].sum().reset_index()

        ax.plot(
            agg["date"],
            agg["volume"],
            linewidth=2,
            color="#1f77b4"
        )

        ax.set_title(
            "Total Volume (aggregated across selection)",
            fontsize=13
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Price vs Volume scatter
    st.subheader("Price vs Volume")

    fig2, ax2 = plt.subplots(figsize=(8, 4))

    ax2.scatter(
        filtered["price_regular"],
        filtered["volume"],
        alpha=0.4,
        s=20,
        color="#ff7f0e"
    )

    ax2.set_xlabel("Regular Price")
    ax2.set_ylabel("Volume")
    ax2.set_title("Price vs Volume (negative correlation expected)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    # Raw data table
    st.subheader("Sample Records")

    st.dataframe(
        filtered[
            [
                "date",
                "agency",
                "sku",
                "volume",
                "price_regular",
                "discount_in_percent"
            ]
        ].head(50),
        use_container_width=True,
    )

    st.subheader("Summary Statistics")

    st.dataframe(
        filtered[
            [
                "volume",
                "price_regular",
                "discount_in_percent"
            ]
        ].describe().round(2),
        use_container_width=True,
    )
# ==========================================================
# PAGE: Predictions
# ==========================================================

elif page == "Predictions":

    st.title("Predictions vs Actuals")

    if tft is None:
        st.warning("Train the model first: run `python main.py` in the terminal.")

    else:
        pred_path = "outputs/predictions.png"

        st.markdown("""
Each subplot shows one (agency, SKU) time series:

- **Blue/grey line** = actual historical sales (encoder period)
- **Orange line** = model's median forecast (p50)
- **Shaded region** = 80% uncertainty band (p10 to p90)
- **Title** = MAE (Mean Absolute Error) for that series
""")

        if not os.path.exists(pred_path):
            with st.spinner("Generating predictions - this takes about 1 minute..."):
                from src.predict import save_prediction_plots

                save_prediction_plots(tft, val_dl, n_plots=4)

        st.image(pred_path, use_column_width=True)

        # ==========================================================
# PAGE: Variable Importance
# ==========================================================

elif page == "Variable Importance":

    st.title("Variable Importance")

    if tft is None:
        st.warning("Train the model first: run `python main.py` in the terminal.")

    else:
        vi_path = "outputs/variable_importance.png"

        st.markdown("""
TFT's **Variable Selection Networks** assign a learned importance weight to every input feature.

- A **higher bar** means the model relies more heavily on that feature
- Features with near-zero bars are mostly ignored
- This tells you what is actually driving demand in the data
""")

        if not os.path.exists(vi_path):
            with st.spinner("Computing variable importance - this takes about 1 minute..."):
                from src.predict import save_interpretation_plot

                save_interpretation_plot(tft, val_dl)

        st.image(vi_path, use_column_width=True)