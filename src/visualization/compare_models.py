import matplotlib.pyplot as plt

from src.models.predict import predict
from src.models.lstm_predict import predict_lstm


def compare():
    # Linear model
    y_test_lr, pred_lr = predict()

    # LSTM model
    y_test_lstm, pred_lstm = predict_lstm()

    plt.figure(figsize=(12, 6))

    # Real
    plt.plot(y_test_lr, label="Real", linewidth=2)

    # Linear
    plt.plot(pred_lr, label="Linear Regression")

    # LSTM
    plt.plot(pred_lstm, label="LSTM")

    plt.title("Model Comparison: Linear vs LSTM")
    plt.xlabel("Time")
    plt.ylabel("Temperature")

    plt.legend()
    plt.show()


if __name__ == "__main__":
    compare()