from statsmodels.tsa.arima.model import ARIMA

def train_arima(train_series, order=(5, 1, 0)):
    model = ARIMA(train_series, order=order)
    fitted_model = model.fit()
    return fitted_model


def forecast_arima(model, steps):
    return model.forecast(steps=steps)
