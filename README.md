# 🌡️ Digital Twin Temperature System

## 📌 Overview

This project implements a **Digital Twin** for a temperature sensor using Machine Learning and Deep Learning techniques.
It simulates, predicts, monitors, and detects anomalies in temperature behavior through an interactive dashboard.

---

## 🎯 Objectives

* Predict future temperature values using historical data
* Detect abnormal behavior (anomalies)
* Compare Machine Learning vs Deep Learning models
* Provide an interactive visualization dashboard

---

## ⚙️ Features

* 📊 Time-series temperature simulation
* 🧮 Linear Regression model
* 🤖 LSTM (Long Short-Term Memory) model
* ⚠️ Anomaly detection using prediction error
* 📈 Interactive dashboard (Streamlit + Plotly)
* 📊 Performance metrics (MSE, anomaly percentage)

---

## 🧠 How It Works

1. **Data Generation**

   * Simulates temperature data using a mathematical model

2. **Feature Engineering**

   * Converts data into sequences (sliding window)

3. **Model Training**

   * Linear Regression (baseline model)
   * LSTM (sequence-based deep learning model)

4. **Prediction**

   * Models predict future temperature values

5. **Anomaly Detection**

   * Calculates error between actual and predicted values
   * Flags anomaly if error exceeds threshold

6. **Visualization**

   * Displays results in an interactive dashboard

---

## 🏗️ Project Structure

```
digital_twin_temperature/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── src/
│   ├── data/
│   │   └── generate_data.py
│   │
│   ├── features/
│   │   └── create_dataset.py
│   │
│   ├── models/
│   │   ├── train_model.py
│   │   ├── predict.py
│   │   ├── lstm_model.py
│   │   └── lstm_predict.py
│   │
│   ├── visualization/
│   │   ├── plot_results.py
│   │   ├── plot_lstm.py
│   │   └── compare_models.py
│
└── requirements.txt
```

---

## 🧪 Technologies Used

### Programming

* Python

### Machine Learning

* Scikit-learn (Linear Regression)

### Deep Learning

* TensorFlow / Keras (LSTM)

### Data Processing

* NumPy
* Pandas

### Visualization

* Matplotlib
* Plotly

### Dashboard

* Streamlit

---

## ▶️ How to Run

### 1. Install Dependencies

```
pip install -r requirements.txt
```

### 2. Run Dashboard

```
streamlit run app/dashboard.py
```

---

## 📊 Output

* Real vs Predicted temperature graphs
* Linear vs LSTM comparison
* Anomaly detection (highlighted points)
* Performance metrics (MSE, anomaly %)

---

## ⚠️ Anomaly Detection Logic

```
Error = |Actual − Predicted|

If Error > Threshold:
    → Anomaly Detected
```

---

## 🚀 Future Improvements

* Real-time sensor integration (ESP32)
* Live data streaming
* Email / alert system
* Cloud deployment
* Adaptive anomaly detection

---

## 💼 Applications

* Industrial monitoring
* Smart manufacturing
* HVAC systems
* Predictive maintenance
* IoT-based systems

---

## 👨‍💻 Author

Kathiravan

---

## 📌 Summary

This project demonstrates a complete pipeline from data simulation to deployment, combining machine learning, deep learning, and interactive visualization to create a functional digital twin system.
