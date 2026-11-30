
from pathlib import Path
import json
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DATA_PATH = Path(
    "data/processed/feature_engineering/"
    "groundwater_feature_engineered_2025.csv"
)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "groundwater_lightgbm.pkl"
REPORT_PATH = MODEL_DIR / "evaluation_report.json"
PREDICTIONS_PATH = MODEL_DIR / "test_predictions.csv"

HIGH_THRESHOLD = 18.04
MEDIUM_THRESHOLD = 40.53

CLASS_ORDER = ["High", "Medium", "Low"]

print("\nLoading groundwater integrated dataset")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "Station Code",
    "Ground Water Level",
    "Monitoring Date",
    "Latitude",
    "Longitude",
    "District",
    "Block",
    "elevation_m",
    "slope_degrees",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["Monitoring Date"] = pd.to_datetime(
    df["Monitoring Date"], errors="coerce"
)

df["Ground Water Level"] = pd.to_numeric(
    df["Ground Water Level"], errors="coerce"
)

if df["Monitoring Date"].isna().any():
    raise ValueError("Invalid monitoring dates found.")

if df["Ground Water Level"].isna().any():
    raise ValueError("Missing groundwater target values found.")

df = df.sort_values(
    ["Station Code", "Monitoring Date"]
).reset_index(drop=True)

if df.duplicated(
    ["Station Code", "Monitoring Date"]
).any():
    raise ValueError("Duplicate station/date records found.")



def classify_groundwater(value):
    if value <= HIGH_THRESHOLD:
        return "High"
    elif value <= MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


df["Groundwater_Level_Class"] = (
    df["Ground Water Level"].apply(classify_groundwater)
)



grouped = df.groupby("Station Code", sort=False)

df["gw_level_lag_1"] = grouped[
    "Ground Water Level"
].shift(1)

df["gw_level_lag_2"] = grouped[
    "Ground Water Level"
].shift(2)

df["gw_level_lag_3"] = grouped[
    "Ground Water Level"
].shift(3)

df["gw_level_previous_change"] = (
    df["gw_level_lag_1"] - df["gw_level_lag_2"]
)

df["gw_rolling_mean_3"] = grouped[
    "Ground Water Level"
].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).mean()
)

df["gw_rolling_mean_6"] = grouped[
    "Ground Water Level"
].transform(
    lambda s: s.shift(1).rolling(6, min_periods=1).mean()
)

df["gw_rolling_std_3"] = grouped[
    "Ground Water Level"
].transform(
    lambda s: s.shift(1).rolling(3, min_periods=2).std()
)

df["days_since_previous_measurement"] = grouped[
    "Monitoring Date"
].diff().dt.days

df["month"] = df["Monitoring Date"].dt.month

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

numerical_features = [
    "Latitude",
    "Longitude",
    "elevation_m",
    "slope_degrees",
    "month_sin",
    "month_cos",
    "gw_level_lag_1",
    "gw_level_lag_2",
    "gw_level_lag_3",
    "gw_level_previous_change",
    "gw_rolling_mean_3",
    "gw_rolling_mean_6",
    "gw_rolling_std_3",
    "days_since_previous_measurement",
]

if "rainfall_30d_total_mm" in df.columns:
    numerical_features.append("rainfall_30d_total_mm")

categorical_features = ["District", "Block"]

feature_columns = numerical_features + categorical_features

for col in numerical_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

category_levels = {}

for col in categorical_features:
    category_levels[col] = sorted(
        df[col].dropna().astype(str).unique().tolist()
    )

    df[col] = pd.Categorical(
        df[col].astype(str),
        categories=category_levels[col]
    )

X = df[feature_columns].copy()
y = df["Groundwater_Level_Class"].copy()

train_mask = df["month"].between(1, 8)
valid_mask = df["month"].between(9, 10)
test_mask = df["month"].between(11, 12)

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_valid, y_valid = X.loc[valid_mask], y.loc[valid_mask]
X_test, y_test = X.loc[test_mask], y.loc[test_mask]

print("\nData split:")
print("Training:", len(X_train))
print("Validation:", len(X_valid))
print("Testing:", len(X_test))

for name, target in [
    ("Training", y_train),
    ("Validation", y_valid),
    ("Testing", y_test),
]:
    if target.nunique() != 3:
        raise ValueError(
            f"{name} partition does not contain all three classes."
        )

print("\nTraining LightGBM")

model = lgb.LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbosity=-1,
    n_jobs=-1,
)

model.fit(
    X_train,
    y_train,
    categorical_feature=categorical_features,
    eval_set=[(X_valid, y_valid)],
    eval_metric="multi_logloss",
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(50),
    ],
)

best_iteration = model.best_iteration_

print("\nBest iteration:", best_iteration)

X_final_train = pd.concat([X_train, X_valid])
y_final_train = pd.concat([y_train, y_valid])

final_model = lgb.LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=best_iteration or 100,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbosity=-1,
    n_jobs=-1,
)

final_model.fit(
    X_final_train,
    y_final_train,
    categorical_feature=categorical_features,
)


predictions = final_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
)

precision_macro = precision_score(
    y_test, predictions,
    average="macro",
    zero_division=0,
)

precision_weighted = precision_score(
    y_test, predictions,
    average="weighted",
    zero_division=0,
)

recall_macro = recall_score(
    y_test, predictions,
    average="macro",
    zero_division=0,
)

recall_weighted = recall_score(
    y_test, predictions,
    average="weighted",
    zero_division=0,
)

f1_macro = f1_score(
    y_test, predictions,
    average="macro",
    zero_division=0,
)

f1_weighted = f1_score(
    y_test, predictions,
    average="weighted",
    zero_division=0,
)


print("OVERALL MODEL PERFORMANCE")


metrics = {
    "Accuracy": accuracy,
    "Balanced Accuracy": balanced_accuracy,
    "Precision (Macro)": precision_macro,
    "Precision (Weighted)": precision_weighted,
    "Recall (Macro)": recall_macro,
    "Recall (Weighted)": recall_weighted,
    "F1 Score (Macro)": f1_macro,
    "F1 Score (Weighted)": f1_weighted,
}

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

report = classification_report(
    y_test,
    predictions,
    labels=CLASS_ORDER,
    output_dict=True,
    zero_division=0,
)


cm = confusion_matrix(
    y_test,
    predictions,
    labels=CLASS_ORDER,
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {c}" for c in CLASS_ORDER],
    columns=[f"Predicted {c}" for c in CLASS_ORDER],
)

print("CONFUSION MATRIX")

print(cm_df)

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": final_model.feature_importances_,
}).sort_values(
    "Importance",
    ascending=False,
)


bundle = {
    "model": final_model,
    "features": feature_columns,
    "categorical_features": categorical_features,
    "category_levels": category_levels,
    "class_order": CLASS_ORDER,
    "thresholds": {
        "high_max": HIGH_THRESHOLD,
        "medium_max": MEDIUM_THRESHOLD,
    },
}

joblib.dump(bundle, MODEL_PATH)

report_data = {
    "model": "LightGBM Classifier",
    "dataset": str(DATA_PATH),
    "target": "Groundwater_Level_Class",
    "thresholds": {
        "High": f"<= {HIGH_THRESHOLD}",
        "Medium": f"> {HIGH_THRESHOLD} and <= {MEDIUM_THRESHOLD}",
        "Low": f"> {MEDIUM_THRESHOLD}",
    },
    "training_period": "January-August 2025",
    "validation_period": "September-October 2025",
    "test_period": "November-December 2025",
    "train_rows": int(len(X_train)),
    "validation_rows": int(len(X_valid)),
    "test_rows": int(len(X_test)),
    "number_of_features": len(feature_columns),
    "features": feature_columns,
    "best_iteration": int(best_iteration or 0),
    "overall_metrics": {
        key: float(value)
        for key, value in metrics.items()
    },
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "class_order": CLASS_ORDER,
    "feature_importance": importance.to_dict(
        orient="records"
    ),
}

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report_data, f, indent=4)

test_output = df.loc[
    test_mask,
    [
        "Station Code",
        "Monitoring Date",
        "Ground Water Level",
        "Groundwater_Level_Class",
    ],
].copy()

test_output["Predicted_Class"] = predictions

test_output.to_csv(
    PREDICTIONS_PATH,
    index=False,
)

cm_df.to_csv(
    MODEL_DIR / "confusion_matrix.csv"
)

importance.to_csv(
    MODEL_DIR / "feature_importance.csv",
    index=False,
)

print("Model:", MODEL_PATH)
print("Test predictions:", PREDICTIONS_PATH)
print("Confusion matrix:", MODEL_DIR / "confusion_matrix.csv")
