import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.preprocessing import MinMaxScaler
import joblib

from src.features.create_dataset import create_dataset


def train_lstm():
    # Load dataset
    X_train, X_test, y_train, y_test = create_dataset(window_size=10)

    # ----------------------------
    # 🔥 SCALING (IMPORTANT FIX)
    # ----------------------------
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # Scale X
    X_train = scaler_X.fit_transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    X_test = scaler_X.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

    # Scale y
    y_train = scaler_y.fit_transform(y_train.reshape(-1, 1))
    y_test = scaler_y.transform(y_test.reshape(-1, 1))

    # Save scalers (VERY IMPORTANT for prediction)
    joblib.dump(scaler_X, "models/scaler_X.pkl")
    joblib.dump(scaler_y, "models/scaler_y.pkl")

    # ----------------------------
    # Reshape for LSTM
    # ----------------------------
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    # ----------------------------
    # Model
    # ----------------------------
    model = Sequential([
        Input(shape=(X_train.shape[1], 1)),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')

    print("🚀 Training LSTM...")

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=16,
        validation_data=(X_test, y_test),
        verbose=1
    )

    # Save model
    model.save("models/lstm_model.keras")

    print("✅ LSTM model trained and saved!")

    return model, history, X_test, y_test


if __name__ == "__main__":
    train_lstm()