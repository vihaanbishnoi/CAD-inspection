import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate_regression(y_true, y_pred):
    """
    Compute RMSE and MAE.
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mae


def plot_predictions(y_true, y_pred, title="Forecast vs Actual", n_points=200):
    """
    Plot predicted vs actual values.
    """
    plt.figure(figsize=(12, 4))
    plt.plot(y_true[:n_points], label="Actual")
    plt.plot(y_pred[:n_points], label="Predicted")
    plt.legend()
    plt.title(title)
    plt.xlabel("Time step")
    plt.ylabel("Value")
    plt.show()
