# Travel Time Reliability Prediction

[![CI](https://github.com/whitey111-stack/research-/actions/workflows/ci.yml/badge.svg)](https://github.com/whitey111-stack/research-/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Comparative Python research framework benchmarking statistical time-series methods against deep learning architectures for travel time reliability prediction in Intelligent Transportation Systems (ITS).

## Models Implemented

- **Statistical & Probabilistic Baselines**: ARIMA / SARIMAX, Kalman Filter, Bayesian Network (`pgmpy`)
- **Classical ML**: Support Vector Regression (SVR), Random Forest Regressor
- **Deep Learning**: LSTM, GRU, CNN-LSTM, Transformer, and Graph Neural Network (GNN)
- **Evaluation**: `ModelEvaluator` computing MAE, RMSE, and MAPE with time-series cross-validation and result reporting

## Quick Start

```bash
git clone https://github.com/whitey111-stack/research-.git
cd research-

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python travel_time_reliability.py
```

## Repository Structure

```text
├── travel_time_reliability.py  # Data pipeline, statistical/DL models, and experiment harness
├── requirements.txt            # Python dependencies
├── .github/workflows/ci.yml    # Syntax and static check workflow
└── LICENSE                     # Apache License 2.0
```

## License

Licensed under the [Apache License 2.0](LICENSE).
