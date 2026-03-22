import matplotlib.pyplot as plt
from src.models.predict import predict

def plot():
    y_test, predictions = predict()

    plt.plot(y_test, label="Real")
    plt.plot(predictions, label="Predicted")

    plt.xlabel("Time")
    plt.ylabel("Temperature")
    plt.title("Digital Twin Prediction")

    plt.legend()
    plt.show()


if __name__ == "__main__":
    plot()