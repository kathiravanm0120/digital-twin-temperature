import joblib
import numpy as np
from src.features.create_dataset import create_dataset

def predict():
    # Load model
    model = joblib.load("models/model.pkl")

    # Load data
    _, X_test, _, y_test = create_dataset()

    # Reshape
    X_test = X_test.reshape(X_test.shape[0], -1)

    # Predict
    predictions = model.predict(X_test)

    print("✅ Prediction done!")

    return y_test, predictions


if __name__ == "__main__":
    predict()