import streamlit as st
import pandas as pd
from services.model_recommender import run_full_pipeline
from visualization.plots import show_results

st.set_page_config(page_title="Automotive AI Algorithm Recommender")
st.title("🚗 AI-Based Algorithm Recommender (Time-Series)")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head())

    time_col = st.selectbox("Select time column", raw_df.columns)

    entity_type = st.radio(
        "Select dataset type",
        options=["Single Entity", "Multiple Entities"]
    )

    index_cols = []
    if entity_type == "Multiple Entities":
        index_cols = st.multiselect(
            "Select entity index column(s)",
            options=[c for c in raw_df.columns if c != time_col]
        )

    numeric_cols = raw_df.select_dtypes(include=["number"]).columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Dataset must contain at least two numeric columns.")
        st.stop()

    target_col = st.selectbox("Select target variable", numeric_cols)
    feature_cols = st.multiselect(
        "Select input features",
        [c for c in numeric_cols if c != target_col]
    )

    if st.button("Analyze & Recommend"):
        results_df = run_full_pipeline(
            uploaded_file,
            time_col,
            index_cols,
            feature_cols,
            target_col
        )

        show_results(results_df)
