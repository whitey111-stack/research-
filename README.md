# Travel Time Reliability Prediction Benchmark

[![CI](https://github.com/whitey111-stack/research-/actions/workflows/ci.yml/badge.svg)](https://github.com/whitey111-stack/research-/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Comparative open-source Python benchmarking framework evaluating classical statistical models, probabilistic graphical models, classical machine learning, and deep spatio-temporal neural architectures for **travel time reliability (TTR)** prediction in Intelligent Transportation Systems (ITS).

## Benchmark Pipeline

```mermaid
flowchart LR
    Raw["Traffic Datasets (PeMS-BAY, METR-LA, NYC Taxi)"] --> Clean["Cleaning, Feature Engineering & Normalization"]
    Clean --> Seq["Sliding-Window Sequence Builder (T=24)"]
    Seq --> Stat["Statistical & Probabilistic (ARIMA/SARIMAX, Kalman Filter, Bayesian Network)"]
    Seq --> ML["Classical ML (SVR, Random Forest)"]
    Seq --> DL["Deep Learning (LSTM, GRU, CNN-LSTM, Transformer, GNN)"]
    Stat --> Eval["ModelEvaluator (MAE, RMSE, MAPE + Time-Series Split)"]
    ML --> Eval
    DL --> Eval
    Eval --> Reports["CSV / JSON Reports & Comparison Plots"]
```

## Model Families Implemented

| Family | Models | Primary Library |
| --- | --- | --- |
| Statistical & State-Space | `ARIMAModel` (ARIMA / SARIMAX), `KalmanFilterModel` | `statsmodels`, `pykalman` |
| Probabilistic Graphical | `BayesianNetworkModel` (MLE / Bayesian Estimator + Variable Elimination) | `pgmpy` |
| Classical Machine Learning | `SVRModel` (GridSearchCV), Random Forest Regressor | `scikit-learn` |
| Deep Sequence & Hybrid | `LSTMModel`, `GRUModel`, `CNNLSTMModel`, `TransformerModel` | `tensorflow` / Keras |
| Graph Spatio-Temporal | `GNNModel` (Adjacency Matrix Construction + Graph Neural Architecture) | `tensorflow`, `networkx` |

## Quick Start

```bash
git clone https://github.com/whitey111-stack/research-.git
cd research-

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python travel_time_reliability.py
```

## Running Verification Checks

```bash
python -m py_compile travel_time_reliability.py
python -m unittest discover -s tests -v
```

## Repository Structure

```text
├── travel_time_reliability.py         # Data pipeline, 9 model wrappers, and ModelEvaluator harness
├── tests/
│   └── test_benchmark_structure.py    # Static & structural regression tests
├── pyproject.toml                     # Python project metadata
├── requirements.txt                   # Python dependencies
├── .github/workflows/ci.yml           # Syntax & test verification workflow
├── CONTRIBUTING.md                    # Contribution workflow
├── SECURITY.md                        # Vulnerability reporting policy
├── CODE_OF_CONDUCT.md                 # Community standards
├── NOTICE                             # Apache-2.0 attribution notice
└── LICENSE                            # Apache License 2.0
```

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before opening a pull request.
- Report security issues privately following [SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for attribution details.
