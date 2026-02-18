import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU
from tensorflow.keras.optimizers import Adam
from sklearn.ensemble import RandomForestRegressor

def create_windows_multivariate(
    df,
    index_cols,
    feature_cols,
    target_col,
    window_size
):
    """
    Create sliding windows per entity without mixing time-series.
    """

    X, y = [], []

    for _, group in df.groupby(level=0):


        # ensure correct time order
        group = group.sort_index()

        feature_values = group[feature_cols].values
        target_values = group[target_col].values

        for i in range(len(group) - window_size):
            X.append(feature_values[i:i + window_size])
            y.append(target_values[i + window_size])

    return np.array(X), np.array(y)
  
