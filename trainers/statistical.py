from models.arima import train_arima, forecast_arima
from evaluation_utils import evaluate_regression


def train_statistical_models(df, feature_cols, index_cols, target_col):

    results = []

    use_arima = (
        len(feature_cols) == 1 and
        len(index_cols) <= 1
    )

    if not use_arima:
        return results

    try:
        if index_cols:
            entities = df.index.get_level_values(0).unique()
            if len(entities) != 1:
                return results
            series = df.xs(entities[0])[target_col]
        else:
            series = df[target_col]

        split_idx = int(0.8 * len(series))
        train_series = series.iloc[:split_idx]
        test_series = series.iloc[split_idx:]

        arima_model = train_arima(train_series)
        preds = forecast_arima(arima_model, len(test_series))

        results.append(
            ("ARIMA", *evaluate_regression(
                test_series.values,
                preds.values
            ))
        )

    except Exception:
        pass

    return results
