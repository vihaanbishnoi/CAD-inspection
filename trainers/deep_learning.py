import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping

from models.lstm import build_lstm
from models.gru import build_gru
from models.cnn1d import build_cnn1d
from evaluation_utils import evaluate_regression


def train_deep_learning_models(X_train, X_test, y_train, y_test):

    results = []

    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()

    n_samples, n_steps, n_features = X_train.shape

    # Scale X
    X_train_2d = X_train.reshape(-1, n_features)
    X_test_2d = X_test.reshape(-1, n_features)

    X_train_scaled = x_scaler.fit_transform(X_train_2d)
    X_test_scaled = x_scaler.transform(X_test_2d)

    X_train_seq = X_train_scaled.reshape(n_samples, n_steps, n_features)
    X_test_seq = X_test_scaled.reshape(X_test.shape[0], n_steps, n_features)

    # Validation split
    val_split = int(0.8 * len(X_train_seq))
    X_tr, X_val = X_train_seq[:val_split], X_train_seq[val_split:]
    y_tr, y_val = y_train[:val_split], y_train[val_split:]

    y_tr_scaled = y_scaler.fit_transform(y_tr.reshape(-1, 1)).flatten()
    y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).flatten()

    callbacks = [EarlyStopping(patience=5, restore_best_weights=True)]

    models = {
        "LSTM": build_lstm((n_steps, n_features)),
        "GRU": build_gru((n_steps, n_features)),
        "1D CNN": build_cnn1d((n_steps, n_features)),
    }

    for name, model in models.items():
        model.fit(
            X_tr, y_tr_scaled,
            validation_data=(X_val, y_val_scaled),
            epochs=5,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )

        preds = y_scaler.inverse_transform(
            model.predict(X_test_seq)
        ).flatten()

        results.append((name, *evaluate_regression(y_test, preds)))

    return results
