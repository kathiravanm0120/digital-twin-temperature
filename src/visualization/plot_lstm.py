import matplotlib.pyplot as plt
from src.models.lstm_predict import predict_lstm

def plot():
    y_test, predictions = predict_lstm()

    plt.plot(y_test, label="Real")
    plt.plot(predictions, label="LSTM Predicted")

    plt.legend()
    plt.title("LSTM Digital Twin Prediction")
    plt.show()


if __name__ == "__main__":
    plot()