# Mini Production ML System – Customer Churn Prediction

## 1. Project Overview

This project implements an end-to-end production-style machine learning system for predicting telecom customer churn. It covers data ingestion, leakage-free preprocessing, model training, evaluation, artifact serialization, REST API serving, performance benchmarking, robustness testing and drift monitoring.

## 2. Dataset

- Dataset: IBM Telco Customer Churn
- Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Total records: 7,043
- Predictive features: 19
- Target variable: Churn
- Training records: 4,930
- Validation records: 1,056
- Testing records: 1,057

## 3. Technology Stack

Python 3.11.9, Pandas, NumPy, Scikit-learn, FastAPI, Uvicorn, Pydantic, Joblib, SciPy, Matplotlib, Seaborn and Pytest.

## 4. Environment Setup

Execute the following commands from the project root using Windows PowerShell:

`py -3.11 -m venv .venv`

`.\.venv\Scripts\Activate.ps1`

`python -m pip install -r requirements.txt`

`python -m pip check`

## 5. Data Preparation and Model Training

Execute the following commands sequentially:

`python -m src.data_pipeline`

`python -m src.eda`

`python -m src.train`

The training module compares a Dummy Classifier, Logistic Regression and Random Forest using Average Precision. Model selection and threshold optimization are performed using validation data before independent test evaluation.

The trained production pipeline and metadata are saved in the artifacts directory.

## 6. Start the REST API

`python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000`

Available endpoints:

- Health check: http://127.0.0.1:8000/health
- Swagger documentation: http://127.0.0.1:8000/docs
- Prediction: POST http://127.0.0.1:8000/predict

A sample prediction payload is provided in serving/sample_request.json.

Open a second terminal and execute:

`python -m serving.client`

## 7. Performance Benchmarking

Keep the API server running and execute:

`python -m monitoring.benchmark`

For comparative model inference profiling:

`python -m monitoring.model_profiling`

## 8. Automated Testing

`python -m pytest tests -v --junitxml=results/test_results.xml`

The tests cover data partition integrity, preprocessing, serialization, schema validation, missing values, unseen categories, malformed inputs and service failure handling.

## 9. Drift Monitoring

`python -m monitoring.drift_monitor`

The monitoring module compares training and incoming feature distributions using Population Stability Index and the Kolmogorov-Smirnov test. It also evaluates missing-value rates and prediction score drift under simulated production changes.

## 10. Experimental Results

| Metric | Observed result |
|---|---:|
| Production model | Logistic Regression |
| Test Average Precision | 0.6591 |
| Test ROC-AUC | 0.8448 |
| Optimized test recall | 78.65% |
| Optimized test precision | 50.46% |
| Optimized test macro F1 | 0.7081 |
| Classification threshold | 0.48788 |
| API benchmark requests | 1,000 |
| API success rate | 100% |
| API p50 latency | 5.06 ms |
| API p95 latency | 9.01 ms |
| API p99 latency | 13.81 ms |
| API throughput | 173.02 requests/sec |
| Automated tests passed | 31/31 |

## 11. Project Directory Structure

- data/ – Original dataset, partitions and simulated drift data.
- src/ – Configuration, data processing, EDA, training and evaluation.
- serving/ – REST API, schema validation, predictor and integration client.
- monitoring/ – API benchmarking, model profiling and drift monitoring.
- tests/ – Automated API and ML pipeline tests.
- artifacts/ – Serialized models, metadata and drift reference.
- results/ – Experimental results, logs and visualizations.
- requirements.txt – Pinned direct dependencies.

## 12. Limitations

The dataset is cross-sectional and does not contain suitable timestamps for temporal validation. Consequently, stratified partitioning is used.

The API benchmark represents a local sequential workload rather than a distributed concurrent production workload.

Model scores have not undergone probability calibration. Simulated drift demonstrates distribution changes but does not establish actual concept drift or performance degradation.

The monitoring and retraining policy is proposed rather than continuously deployed.

One non-blocking dependency deprecation warning was observed during automated testing.

## 13. Reproducibility

The project uses random state 42, pinned direct dependencies, serialized preprocessing pipelines and model metadata containing dataset and model SHA-256 hashes.

Retraining generates a new model version and may overwrite existing experimental outputs. Runtime measurements may vary depending on the execution environment.

## 14. Academic Context

Course: ML Model Engineering

Institution: BITS Pilani Digital

Assignment: Design & Build a Mini Production ML System

Use Case: Customer Churn Prediction