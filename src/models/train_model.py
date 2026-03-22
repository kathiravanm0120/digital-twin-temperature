import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

from src.features.create_dataset import create_dataset

def train():
    # Load dataset
    X_train, X_test, y_train, y_test = create_dataset()

    # Reshape for sklearn
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    # Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, "models/model.pkl")

    print("✅ Model trained and saved!")

    return model, X_test, y_test


if __name__ == "__main__":
    train()