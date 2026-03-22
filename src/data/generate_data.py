import numpy as np
import pandas as pd

def generate_data():
    # Parameters
    T_env = 30   # ambient temperature
    T0 = 80      # initial temperature
    k = 0.05     # cooling constant

    time = np.arange(0, 200)

    # Temperature equation
    temperature = T_env + (T0 - T_env) * np.exp(-k * time)

    # Add noise (real-world simulation)
    noise = np.random.normal(0, 0.5, size=len(time))
    temperature = temperature + noise

    # Create DataFrame
    df = pd.DataFrame({
        "time": time,
        "temperature": temperature
    })

    # Save to CSV
    df.to_csv("data/raw/temperature_data.csv", index=False)

    print("✅ Data generated and saved!")

    return df


# Run independently
if __name__ == "__main__":
    generate_data()