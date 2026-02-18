import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from xgboost import XGBRegressor
from models.random_forest import train_random_forest
from evaluation_utils import evaluate_regression


def train_classical_models(X_train, X_test, y_train, y_test):

    results = []

    X_train_2d = X_train.reshape(X_train.shape[0], -1)
    X_test_2d = X_test.reshape(X_test.shape[0], -1)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.001, max_iter=5000),
        "XGBoost": XGBRegressor(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42
        ),
    }

    for name, model in models.items():
        model.fit(X_train_2d, y_train)
        preds = model.predict(X_test_2d)
        results.append((name, *evaluate_regression(y_test, preds)))

    rf_model = train_random_forest(X_train_2d, y_train)
    preds = rf_model.predict(X_test_2d)
    results.append(("Random Forest", *evaluate_regression(y_test, preds)))

    return results
