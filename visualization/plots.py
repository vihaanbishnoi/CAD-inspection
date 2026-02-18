import streamlit as st
import matplotlib.pyplot as plt
import numpy as np


def show_results(results_df):

    st.subheader("📋 Model Error Comparison (RMSE & MAE)")
    st.dataframe(
        results_df.style.format({"RMSE": "{:.4f}", "MAE": "{:.4f}"}),
        use_container_width=True
    )

    models = results_df["Model"]
    rmse = results_df["RMSE"]
    mae = results_df["MAE"]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(x - width/2, rmse, width, label="RMSE")
    ax.bar(x + width/2, mae, width, label="MAE")

    ax.set_ylabel("Error Value")
    ax.set_title("Model Error Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30)
    ax.legend()

    st.pyplot(fig)

    st.subheader("✅ Recommended Model")
    st.success(results_df.iloc[0]["Model"])
