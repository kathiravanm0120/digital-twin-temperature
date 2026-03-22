import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def create_dataset(window_size=5):
    # Load data
    df = pd.read_csv("data/raw/temperature_data.csv")
    temp = df["temperature"].values

    X, y = [], []

    # Sliding window
    for i in range(len(temp) - window_size):
        X.append(temp[i:i+window_size])
        y.append(temp[i+window_size])

    X = np.array(X)
    y = np.array(y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    print("✅ Dataset created!")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    return X_train, X_test, y_train, y_test


# Run independently
if __name__ == "__main__":
    create_dataset()