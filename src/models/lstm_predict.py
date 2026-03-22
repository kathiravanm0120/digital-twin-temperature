import numpy as np
import tensorflow as tf
import joblib

from src.features.create_dataset import create_dataset


def predict_lstm(threshold=1.5):
    # Load model
    model = tf.keras.models.load_model("models/lstm_model.keras")

    # Load scalers
    scaler_X = joblib.load("models/scaler_X.pkl")
    scaler_y = joblib.load("models/scaler_y.pkl")

    _, X_test, _, y_test = create_dataset(window_size=10)

    # Scale input
    X_test_scaled = scaler_X.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

    # Reshape for LSTM
    X_test_scaled = X_test_scaled.reshape((X_test.shape[0], X_test.shape[1], 1))

    # Predict
    predictions_scaled = model.predict(X_test_scaled)

    # Convert back to original scale
    predictions = scaler_y.inverse_transform(predictions_scaled)

    # -------------------------
    # ANOMALY DETECTION
    # -------------------------
    error = np.abs(y_test - predictions.flatten())

    anomalies = error > threshold

    return y_test, predictions, error, anomalies


if __name__ == "__main__":
    predict_lstm()