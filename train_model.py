from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "university_student_stress_dataset.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Stress_Level"
RANDOM_STATE = 42

# Exclude Stress_Score because Stress_Level is derived from it.
EXCLUDED_COLUMNS = ["Stress_Score", TARGET]


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}\n"
        "Place the CSV inside the project's data folder."
    )

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found.\n"
        f"Available columns: {df.columns.tolist()}"
    )

if df[TARGET].isna().any():
    raise ValueError("The target column contains missing values.")

df = df.drop_duplicates().copy()

# Clean target labels.
df[TARGET] = df[TARGET].astype(str).str.strip()
df = df[df[TARGET] != ""]

if df.empty:
    raise ValueError("No valid records remain in the dataset.")

# Separate input features and target.
X = df.drop(
    columns=[col for col in EXCLUDED_COLUMNS if col in df.columns]
)
y = df[TARGET]

if X.shape[1] == 0:
    raise ValueError("No input features remain after exclusions.")

if y.nunique() < 2:
    raise ValueError("At least two target classes are required.")

# --------------------------------------------------
# 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

# Convert columns containing only numeric values to numeric types.
# Leave genuine text columns as categorical features.
for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        converted = pd.to_numeric(X[col], errors="coerce")
        non_missing = X[col].notna()

        if converted[non_missing].notna().all():
            X[col] = converted

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

print("=" * 60)
print("NEUROSHIELD HUB - STRESS CLASSIFICATION")
print("=" * 60)

print("\nDataset shape:", df.shape)
print("Input feature count:", X.shape[1])
print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)

print("\nTarget distribution:")
print(y.value_counts().sort_index())

# Ensure every class can be represented in the training and test sets.
class_counts = y.value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "Each target class needs at least two records for "
        "a stratified train/test split."
    )

# Split the data while preserving the class proportions.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

transformers = []

if numeric_features:
    transformers.append(
        ("numeric", numeric_pipeline, numeric_features)
    )

if categorical_features:
    transformers.append(
        ("categorical", categorical_pipeline, categorical_features)
    )

preprocessor = ColumnTransformer(transformers=transformers)


# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 6. TRAIN AND EVALUATE
# --------------------------------------------------

results = []
trained_models = {}

labels = sorted(y.unique())

for name, classifier in models.items():
    print(f"\nTraining {name}...")

    # Fit preprocessing only on training data.
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    result = {
        "model": name,
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4)
    }

    results.append(result)
    trained_models[name] = pipeline

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    ))

    print("Confusion matrix (labels:", labels, "):")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=labels
    ))


# --------------------------------------------------
# 7. SELECT AND SAVE THE BEST MODEL
# --------------------------------------------------

results.sort(
    key=lambda item: (item["macro_f1"], item["accuracy"]),
    reverse=True
)

best_result = results[0]
best_name = best_result["model"]
best_model = trained_models[best_name]

model_path = MODEL_DIR / "stress_model.joblib"
metadata_path = MODEL_DIR / "model_metadata.json"

joblib.dump(best_model, model_path)

metadata = {
    "project": "NeuroShield Hub",
    "target": TARGET,
    "excluded_columns": EXCLUDED_COLUMNS,
    "input_features": X.columns.tolist(),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "classes": labels,
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "random_state": RANDOM_STATE,
    "selected_model": best_name,
    "selection_metric": "macro_f1",
    "best_test_metrics": best_result,
    "all_test_results": results,
    "warning": (
        "Stress_Level is derived from Stress_Score. "
        "Stress_Score was excluded from model inputs, but other "
        "features may contribute to the score calculation. "
        "Performance measures prediction of dataset labels, "
        "not clinically validated stress diagnosis."
    )
}

with metadata_path.open("w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

for result in results:
    print(
        f"{result['model']}: "
        f"Accuracy={result['accuracy']:.4f}, "
        f"Macro F1={result['macro_f1']:.4f}"
    )

print("\nSelected model:", best_name)
print("Saved model:", model_path)
print("Saved metadata:", metadata_path)
print("\nTraining completed successfully.")