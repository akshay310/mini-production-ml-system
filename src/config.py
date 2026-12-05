from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

DATA_PATH = DATA_DIR / "customer_churn.csv"

# Create directories if they do not exist
for directory in [
    DATA_DIR,
    ARTIFACTS_DIR,
    RESULTS_DIR,
    PLOTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_STATE = 42

# Data partitioning
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Dataset configuration
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

FEATURE_COLUMNS = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)

# Model configuration
MODEL_PATH = ARTIFACTS_DIR / "model_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

# Business operating target
MINIMUM_PRECISION = 0.50
