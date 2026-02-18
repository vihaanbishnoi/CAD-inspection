import matplotlib.pyplot as plt
from pandas.plotting import autocorrelation_plot

def plot_signal_analysis(df, value_col):
    """
    Plot rolling statistics and autocorrelation
    to understand signal behavior.
    """

    rolling_mean = df[value_col].rolling(window=50).mean()
    rolling_std = df[value_col].rolling(window=50).std()

    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df[value_col], label="Original", alpha=0.5)
    plt.plot(df.index, rolling_mean, label="Rolling Mean", linewidth=2)
    plt.plot(df.index, rolling_std, label="Rolling Std", linewidth=2)
    plt.legend()
    plt.title("Rolling Statistics")
    plt.show()

    plt.figure(figsize=(6, 4))
    autocorrelation_plot(df[value_col])
    plt.title("Autocorrelation Plot")
    plt.show()
