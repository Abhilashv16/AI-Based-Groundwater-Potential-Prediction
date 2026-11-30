
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

df = pd.read_csv("models/test_predictions.csv")

y_actual = df["Groundwater_Level_Class"]
y_predicted = df["Predicted_Class"]

labels = ["High", "Medium", "Low"]

print("\nMODEL TEST RESULTS")
print("==============================")

print("Test samples:", len(df))

print(f"Accuracy: {accuracy_score(y_actual, y_predicted) * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy_score(y_actual, y_predicted) * 100:.2f}%"
)

print(
    f"Precision (Macro): "
    f"{precision_score(y_actual, y_predicted, average='macro', zero_division=0) * 100:.2f}%"
)

print(
    f"Recall (Macro): "
    f"{recall_score(y_actual, y_predicted, average='macro', zero_division=0) * 100:.2f}%"
)

print(
    f"F1 Score (Macro): "
    f"{f1_score(y_actual, y_predicted, average='macro', zero_division=0) * 100:.2f}%"
)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_actual,
    y_predicted,
    labels=labels,
    zero_division=0
))

print("\nCONFUSION MATRIX")

cm = confusion_matrix(
    y_actual,
    y_predicted,
    labels=labels
)

print(pd.DataFrame(
    cm,
    index=[f"Actual {label}" for label in labels],
    columns=[f"Predicted {label}" for label in labels]
))

print("\nCLASS-WISE ACCURACY")

for label in labels:
    class_data = df[df["Groundwater_Level_Class"] == label]

    if len(class_data) > 0:
        correct = (
            class_data["Groundwater_Level_Class"]
            == class_data["Predicted_Class"]
        ).sum()

        accuracy = correct / len(class_data) * 100

        print(f"{label}: {accuracy:.2f}% ({correct}/{len(class_data)})")
