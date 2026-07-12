# End-to-End Fraud Detection Pipeline & Real-Time Inference API

An end-to-end machine learning pipeline built on the **IEEE-CIS Fraud Detection** dataset (~590K financial transactions). The project implements data loading memory optimizations, feature engineering, comparative model training (Logistic Regression, Decision Tree, Random Forest, and XGBoost), threshold tuning, and a FastAPI inference service serving predictions in **under 135 ms**.

---

## 🏗️ Architecture Overview

```mermaid
graph TD
    A[DataSet.zip] -->|unzip_data.py| B[(data/ Directory)]
    B -->|train.py| C[Memory Optimization: float32/int32]
    C -->|preprocessing.py| D[Feature Engineering: Card UIDs & Aggregates]
    D -->|ColumnTransformer| E[Imputation & Scaling Pipeline]
    E -->|Model Benchmarking| F{Model Selection}
    F -->|Logistic Regression| G[LR Model]
    F -->|Decision Tree| H[DT Model]
    F -->|Random Forest| I[RF Model]
    F -->|XGBoost| J[XGBoost Model - BEST]
    J -->|joblib.dump| K[(models/fraud_detection_model.joblib)]
    K -->|app.py| L[FastAPI API Server]
    L -->|pytest| M[test_api.py - Latency Benchmark]
```

---

## 🧠 Machine Learning Intuition

### The Challenge: Severe Class Imbalance
In financial transactions, fraud is a needle in a haystack. In this dataset, the fraud rate is only **3.5%** (a ratio of ~28 clean transactions for every 1 fraudulent one). Standard metrics like Accuracy are useless here (a dummy model predicting "legitimate" for all transactions yields 96.5% accuracy but catches 0% fraud). 

### The Threshold Trade-Off (Recall vs. Precision & F1)
Our goal requires **improving fraud recall to 91%** (catching 91% of bad actors). 
* **At Default (0.50) Threshold**: XGBoost achieves a balanced performance: **Recall of 72.76%**, **Precision of 75.51%**, and a high **F1-Score of 0.7411**. 
* **At Tuned (0.1241) Threshold**: To capture 91% of the actual fraud, the model must lower its probability threshold to **12.4%**. This forces the model to flag a transaction even if there is only a 12.4% chance it is fraud. 
* **The Precision Cost**: While this catches **91.05%** of fraud, it introduces false positives (clean transactions flagged as fraud), dropping the tuned Precision to **24.27%** and F1-score to **0.3832**. In fraud systems, this is a standard trade-off where losing a small amount of precision is preferred over letting fraud pass undetected.

### Advanced Feature Engineering
To push the ROC-AUC from a baseline of ~0.93 to **0.965**, we engineered features targeting user identity and velocity:
1. **User Unique Identifier (`uid`)**: Combined `card1` (issuing bank), `card2`, `card3`, `card5`, and `addr1` to create a robust proxy for a single card/user.
2. **Normalized Aggregates**:
   * `Amt_to_mean_card1`: Ratio of current amount to card1 average amount.
   * `Amt_to_mean_uid`: Ratio of current amount to uid average amount.
   * `Amt_to_std_uid`: The amount's z-score relative to the user's historical transactions.
3. **Cyclical Time**: Converted raw `TransactionDT` seconds into sine and cosine cyclical representations of the transaction hour to capture nocturnal fraud patterns.
4. **Browser & Device Parsing**: Simplified raw device/browser logs to extract clean categories (e.g. `Chrome`, `Windows`, `Safari`).

---

## 📊 Model Performance Summary (Actual Terminal Data)

The pipeline was trained on the full **590,540 rows** with **221 features** using optimized datatypes to prevent RAM exhaustion.

| Model | ROC-AUC | Recall | Precision | F1-Score | Threshold | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.8464 | 91.07% | 6.15% | 0.1152 | 0.2673 | 118.89s |
| **Decision Tree** | 0.8616 | 93.59% | 5.02% | 0.0953 | 0.2152 | 64.09s |
| **Random Forest** | 0.9061 | 91.02% | 8.35% | 0.1530 | 0.2773 | 86.36s |
| **XGBoost (Best)** | **0.9645** | **91.05%** | **24.27%** | **0.3832** | **0.1241** | **100.96s** |

> [!NOTE]
> At default threshold (0.50), **XGBoost** achieves **75.51% Precision** and **72.76% Recall** (**F1: 0.7411**). The tuned metrics represent the threshold shift needed to hit exactly **91% Recall**.

---

## ⚡ FastAPI Inference & Benchmarking (Actual Pytest Data)

The FastAPI server loads the best trained XGBoost model and preprocessors to serve prediction endpoints.

### Real-Time Latency Benchmark
A load test simulating **100 sequential requests** was run to verify end-to-end feature engineering and XGBoost inference speed:
* **Average Prediction Latency**: **134.43 ms** (target constraint: < 300 ms).
* **Test Results**: All endpoints passed verification.

```text
tests/test_api.py::test_health_check PASSED
tests/test_api.py::test_single_prediction PASSED
tests/test_api.py::test_batch_prediction PASSED 
tests/test_api.py::test_latency_benchmark 
Average prediction latency over 100 requests: 134.43 ms
PASSED
```

---

## 🚀 Future Roadmap: Scaling to Production

Our upcoming plan involves scaling this pipeline to handle high-concurrency traffic without database bottlenecks.

```mermaid
graph LR
    Client1[GUI Simulator 1] --> Nginx[Nginx Load Balancer]
    Client2[GUI Simulator 2] --> Nginx
    Nginx --> Uvicorn1[Uvicorn Worker 1]
    Nginx --> Uvicorn2[Uvicorn Worker 2]
    Nginx --> Uvicorn3[Uvicorn Worker 3]
    Uvicorn1 --> Redis[(Redis Cache: User Profiles)]
    Uvicorn2 --> Redis
    Uvicorn3 --> Redis
    Redis -->|Cache Miss| DB[(SQL Database)]
```

### 1. Horizontal Scaling (Uvicorn Cluster)
Deploy multiple multi-process Uvicorn workers managed by a load balancer (such as **Nginx** or **Traefik**) to scale throughput horizontally and handle thousands of transactions per second.

### 2. Redis Feature Store for Caching
Instead of querying a SQL database to compute user aggregate metrics (like `Amt_to_mean_uid` and velocity) for every request:
* **User Profiles**: Store the rolling transaction count, mean transaction amount, and standard deviation in **Redis** keyed by `uid` (`card1_card2_card3_card5_addr1`).
* **Instant Lookups**: The Uvicorn worker reads the user's history from Redis in **< 2 ms**, engineers the features on-the-fly, updates the cache, and runs model inference.

### 3. Multi-Threaded GUI traffic Simulator
Build a desktop dashboard (using Python's **Tkinter**, **PyQt**, or **CustomTkinter**) simulating hundreds of users generating simultaneous credit card swipes. The GUI will spin up multi-threaded background processes to flood the API with predictions and plot real-time load, fraud alerts, and API latencies.

---

## ⚙️ Running the Project

### 1. Installation
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Extract Data & Run Training
```powershell
python src/unzip_data.py
python src/train.py
```

### 3. Run API and Tests
```powershell
# In terminal 1:
uvicorn src.app:app --reload

# In terminal 2 (with venv activated):
pytest tests/test_api.py -v -s
```
