# Contributing

Contributions, additional baseline or deep learning models, dataset adapters, and reproducibility fixes are welcome.

## Development Workflow

1. Fork the repository and create a branch from `main`.
2. Run static and structural checks locally before pushing:
   ```bash
   python -m py_compile travel_time_reliability.py
   python -m unittest discover -s tests -v
   ```
3. Open a pull request summarizing the benchmark addition or fix, evaluation metrics affected, and test results.

## Guidelines

- Keep model wrappers aligned with the `fit()` / `predict()` / `save_model()` / `load_model()` interface used by `ModelEvaluator`.
- Avoid committing raw traffic datasets, trained `.h5`/`.pkl` weights, or API credentials.
- By contributing, you agree that your contributions are licensed under the Apache License 2.0 ([LICENSE](LICENSE)).
