# Iranian Stock Behavior Clustering & Price Prediction (KMeans + Regression + LSTM)

Discover **behavioral groups (clusters)** among Iranian stock tickers and then **predict stock prices** using classic regression models and deep learning (**LSTM**).

> **Disclaimer**: This project is for educational/research purposes and is **not** financial advice.

---

## ✨ Key Features
- **Unsupervised clustering (KMeans)** to group stocks with similar behavior
- Cluster evaluation via **Inertia (Elbow)** and **Silhouette Score**
- **Regression models** trained inside a cluster to validate cluster quality and predict prices
- **LSTM-based forecasting** notebook on a selected ticker (deep learning baseline)
- Reproducible notebooks and a clear end-to-end workflow for tabular time-series price data

---

## 🧠 Project Idea (High-Level)
1) **Cluster** tickers based on market/price-related features → group similar behavior.  
2) Within a selected cluster, **train regression models** to predict `Close` using other features and/or peer-tickers' signals.  
3) Run an **LSTM model** as a deep learning baseline for sequential forecasting.

---

## 📦 Dataset
- Market data from the Iranian stock exchange  
- Time range: **2005-01-01 → 2020-06-01**
- Size: **~1,028,177 rows**, **~710 tickers**
- Core columns commonly used: `Ticker`, date column (e.g., `DTYYYYMMDD`), `Open`, `High`, `Low`, `Close`, `Vol`, `Openint`

The dataset archive is included as:
- `best_data.rar` (extract to get `best_data.csv`)

---

## 🔬 Methodology

### 1) Clustering (Unsupervised)
Notebook: `Clustering_stock_behavior.ipynb`

- Removes non-informative columns (`TIME`, `Per`) and handles missing values
- Creates a hierarchical index (`Ticker`, `Date`) for better analysis
- Trains **KMeans** for a range of `k` values and picks the best `k` using:
  - **Inertia (Elbow)**
  - **Silhouette Score**
- Final clustering setup uses **k = 5** clusters

### 2) Regression (Supervised, inside one cluster)
In the clustering notebook, regression is trained on **one chosen cluster**:
- `Linear Regression`
- `Ridge Regression`
- `Lasso Regression`
- `Decision Tree Regressor`

Goal:
- Predict `Close` for a subset of tickers in the cluster
- Use prediction performance as a proxy for cluster consistency

### 3) LSTM Forecasting (Deep Learning baseline)
Notebook: `lstm_stock_v2.ipynb`

- Uses `MinMaxScaler`
- Builds stacked **LSTM** networks (with Dropout)
- Trains on one selected ticker’s time series as a baseline deep model

---

## 📊 Reported Results (from the report)
Inside the regression evaluation (cluster-based), the report highlights very high accuracy (≈ **99.9%**) for regression models, with MSE values reported for each model (e.g., Linear/Ridge/Lasso/DecisionTree).  
See `Article.pdf` for the full experimental detail and plots.

---

## 🗂️ Suggested Repository Structure
```text
.
├── data/
│   ├── best_data.rar
│   └── best_data.csv            # extracted from best_data.rar
├── notebooks/
│   ├── Clustering_stock_behavior.ipynb
│   └── lstm_stock_v2.ipynb
├── reports/
│   └── Article.pdf
├── LICENSE
└── README.md
```

---

## ⚙️ Installation
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -U pip
pip install numpy pandas scikit-learn matplotlib seaborn tensorflow keras
```

---

## ▶️ Usage

### 1) Prepare data
Extract the dataset:
- Extract `best_data.rar` into `data/`
- Ensure you have `data/best_data.csv`

### 2) Run clustering + regression
Open and run:
- `notebooks/Clustering_stock_behavior.ipynb`

### 3) Run LSTM forecasting
Open and run:
- `notebooks/lstm_stock_v2.ipynb`

---

## 🛠️ Important Path Fix (Required)
The notebooks currently load the dataset from a local Windows path like:
- `D://project/bource/best_data.csv`

Update it to a relative path:
```python
data = pd.read_csv("data/best_data.csv")
```

---

## 🔧 Recommended Improvements (if you want to level it up)
- Use **time-aware validation** (walk-forward / TimeSeriesSplit) instead of random splits
- Build proper **lookback windows** for LSTM (sliding window sequences)
- Add **baseline forecasting** (ARIMA/Prophet) + backtesting
- Track experiments with MLflow / Weights & Biases
- Add a small CLI to run experiments reproducibly

---

## 📄 License
Apache-2.0 (see `LICENSE`).

---

## 📬 Contact
**Pouria** — Backend (Django/DRF) & Flutter Developer  
LinkedIn: https://linkedin.com/in/pouriashiralipour  
Instagram: https://instagram.com/pouria.shirali
