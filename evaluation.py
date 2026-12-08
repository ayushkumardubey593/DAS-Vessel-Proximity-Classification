
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. LOAD PREPROCESSED DATA
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "output", "preprocessed")
RESULT_DIR = os.path.join(BASE_DIR, "output", "evaluation")

os.makedirs(RESULT_DIR, exist_ok=True)

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

print("\nDATA LOADED SUCCESSFULLY")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# --------------------------------------------------
# 2. FUNCTION TO FIND BEST THRESHOLD USING TRAINING
# --------------------------------------------------

def find_best_threshold(y_true, scores):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        scores,
        drop_intermediate=False
    )

    youden_j = tpr - fpr
    best_index = np.argmax(youden_j)

    threshold = thresholds[best_index]

    if not np.isfinite(threshold):
        raise ValueError("Invalid threshold selected.")

    return threshold


# --------------------------------------------------
# 3. SELECT BEST SINGLE FREQUENCY BAND
#    TRAINING DATA ONLY
# --------------------------------------------------

print("\nSELECTING BEST SINGLE FREQUENCY BAND...")

single_results = []

for band in range(X_train.shape[1]):

    train_scores = X_train[:, band]

    threshold = find_best_threshold(y_train, train_scores)

    train_predictions = (
        train_scores >= threshold
    ).astype(int)

    bal_acc = balanced_accuracy_score(
        y_train,
        train_predictions
    )

    f1 = f1_score(
        y_train,
        train_predictions,
        zero_division=0
    )

    single_results.append({
        "Frequency_Band": band + 1,
        "Threshold": threshold,
        "Balanced_Accuracy": bal_acc,
        "F1_Score": f1
    })

single_df = pd.DataFrame(single_results)

single_df = single_df.sort_values(
    by="Balanced_Accuracy",
    ascending=False
)

best_band = int(
    single_df.iloc[0]["Frequency_Band"] - 1
)

single_threshold = float(
    single_df.iloc[0]["Threshold"]
)

print("\nBEST SINGLE BAND:")
print("Frequency Band:", best_band + 1)
print("Training Threshold:", single_threshold)
print("Training Balanced Accuracy:",
      single_df.iloc[0]["Balanced_Accuracy"])

single_df.to_csv(
    os.path.join(RESULT_DIR, "single_band_training_comparison.csv"),
    index=False
)


# --------------------------------------------------
# 4. SELECT TOP 5 FREQUENCY BANDS
#    USING TRAINING DATA ONLY
# --------------------------------------------------

print("\nSELECTING TOP 5 FREQUENCY BANDS...")

band_scores = []

for band in range(X_train.shape[1]):

    far_values = X_train[y_train == 0, band]
    nearby_values = X_train[y_train == 1, band]

    mean_difference = (
        np.mean(nearby_values) - np.mean(far_values)
    )

    pooled_std = np.sqrt(
        (np.var(nearby_values) + np.var(far_values)) / 2
    )

    if pooled_std == 0:
        separation = 0
    else:
        separation = mean_difference / pooled_std

    band_scores.append(separation)

band_scores = np.array(band_scores)

top_5_bands = np.argsort(band_scores)[-5:][::-1]

print("Selected Bands:", (top_5_bands + 1).tolist())


# --------------------------------------------------
# 5. CREATE MULTI-FREQUENCY SCORE
# --------------------------------------------------

train_multi_scores = np.mean(
    X_train[:, top_5_bands],
    axis=1
)

test_multi_scores = np.mean(
    X_test[:, top_5_bands],
    axis=1
)

multi_threshold = find_best_threshold(
    y_train,
    train_multi_scores
)

print("Multi-band Training Threshold:", multi_threshold)


# --------------------------------------------------
# 6. TEST DATA PREDICTIONS
# --------------------------------------------------

test_single_scores = X_test[:, best_band]

single_predictions = (
    test_single_scores >= single_threshold
).astype(int)

multi_predictions = (
    test_multi_scores >= multi_threshold
).astype(int)


# --------------------------------------------------
# 7. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(name, y_true, predictions, scores):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, scores),
        "True_Negatives": int(cm[0, 0]),
        "False_Positives": int(cm[0, 1]),
        "False_Negatives": int(cm[1, 0]),
        "True_Positives": int(cm[1, 1])
    }

    print("\n", name)
    print("-" * 40)

    for key, value in results.items():
        if key != "Model":
            print(f"{key}: {value:.4f}" if isinstance(value, float)
                  else f"{key}: {value}")

    print("Confusion Matrix:")
    print(cm)

    return results, cm


# --------------------------------------------------
# 8. EVALUATE BOTH MODELS ON TEST DATA
# --------------------------------------------------

single_results_test, single_cm = evaluate_model(
    "Single Frequency Band",
    y_test,
    single_predictions,
    test_single_scores
)

multi_results_test, multi_cm = evaluate_model(
    "Five Frequency Bands",
    y_test,
    multi_predictions,
    test_multi_scores
)

comparison = pd.DataFrame([
    single_results_test,
    multi_results_test
])

comparison.to_csv(
    os.path.join(RESULT_DIR, "model_comparison.csv"),
    index=False
)


# --------------------------------------------------
# 9. CONFUSION MATRIX PLOTS
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(
    confusion_matrix=single_cm,
    display_labels=["Far", "Nearby"]
).plot(ax=axes[0], cmap="Blues", colorbar=False)

axes[0].set_title(
    f"Single Band: Band {best_band + 1}"
)

ConfusionMatrixDisplay(
    confusion_matrix=multi_cm,
    display_labels=["Far", "Nearby"]
).plot(ax=axes[1], cmap="Greens", colorbar=False)

axes[1].set_title("Five Frequency Bands")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrices.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. ROC CURVE COMPARISON
# --------------------------------------------------

single_fpr, single_tpr, _ = roc_curve(
    y_test,
    test_single_scores
)

multi_fpr, multi_tpr, _ = roc_curve(
    y_test,
    test_multi_scores
)

plt.figure(figsize=(8, 6))

plt.plot(
    single_fpr,
    single_tpr,
    label=f"Single Band (AUC = {single_results_test['ROC_AUC']:.3f})"
)

plt.plot(
    multi_fpr,
    multi_tpr,
    label=f"Five Bands (AUC = {multi_results_test['ROC_AUC']:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Baseline"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "roc_comparison.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. SAVE PREDICTIONS AND SUMMARY
# --------------------------------------------------

np.save(
    os.path.join(RESULT_DIR, "single_predictions.npy"),
    single_predictions
)

np.save(
    os.path.join(RESULT_DIR, "multi_predictions.npy"),
    multi_predictions
)

summary = {
    "best_single_band": best_band + 1,
    "single_band_threshold": single_threshold,
    "selected_five_bands": (top_5_bands + 1).tolist(),
    "multi_band_threshold": multi_threshold,
    "test_observations": len(y_test),
    "results": comparison.to_dict(orient="records")
}

with open(
    os.path.join(RESULT_DIR, "evaluation_summary.json"),
    "w"
) as file:
    json.dump(summary, file, indent=4)


print("\n====================================")
print("EVALUATION COMPLETED SUCCESSFULLY")
print("====================================")
print("Results saved inside:", RESULT_DIR)
print("\nGenerated files:")
print("- single_band_training_comparison.csv")
print("- model_comparison.csv")
print("- confusion_matrices.png")
print("- roc_comparison.png")
print("- single_predictions.npy")
print("- multi_predictions.npy")
print("- evaluation_summary.json")
