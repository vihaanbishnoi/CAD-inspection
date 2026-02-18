import pandas as pd

from data_utils import load_and_clean_timeseries
from model_utils import create_windows_multivariate
from trainers.classical import train_classical_models
from trainers.deep_learning import train_deep_learning_models
from trainers.statistical import train_statistical_models


def run_full_pipeline(uploaded_file, time_col, index_cols, feature_cols, target_col):

    uploaded_file.seek(0)

    # Preprocessing
    df = load_and_clean_timeseries(
        uploaded_file,
        time_col=time_col,
        index_cols=index_cols,
        selected_cols=feature_cols + [target_col]
    )

    # Windowing
    WINDOW_SIZE = 10

    X, y = create_windows_multivariate(
        df,
        index_cols=index_cols,
        feature_cols=feature_cols,
        target_col=target_col,
        window_size=WINDOW_SIZE
    )

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    results = []

    # Classical ML
    results += train_classical_models(X_train, X_test, y_train, y_test)

    # Deep Learning
    results += train_deep_learning_models(X_train, X_test, y_train, y_test)

    # Statistical (ARIMA)
    results += train_statistical_models(
        df,
        feature_cols,
        index_cols,
        target_col
    )

    results_df = pd.DataFrame(
        results, columns=["Model", "RMSE", "MAE"]
    ).sort_values("RMSE")

    return results_df
