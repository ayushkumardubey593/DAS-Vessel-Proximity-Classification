
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PREPROCESS_DIR = os.path.join(OUTPUT_DIR, "preprocessed")
EVALUATION_DIR = os.path.join(OUTPUT_DIR, "evaluation")

VISUAL_DIR = os.path.join(OUTPUT_DIR, "visualizations")
os.makedirs(VISUAL_DIR, exist_ok=True)

print("=" * 60)
print("PROJECT VISUALIZATION")
print("=" * 60)


# ==========================================================
# 2. CHECK AND LOAD REQUIRED FILES
# ==========================================================

required_files = [
    os.path.join(OUTPUT_DIR, "features.npy"),
    os.path.join(OUTPUT_DIR, "labels.npy"),
    os.path.join(PREPROCESS_DIR, "X_test.npy"),
    os.path.join(PREPROCESS_DIR, "y_test.npy"),
    os.path.join(EVALUATION_DIR, "single_predictions.npy"),
    os.path.join(EVALUATION_DIR, "multi_predictions.npy"),
    os.path.join(EVALUATION_DIR, "evaluation_summary.json"),
    os.path.join(EVALUATION_DIR, "model_comparison.csv")
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    print("\nERROR: Required files are missing:")

    for path in missing_files:
        print("-", path)

    raise FileNotFoundError(
        "Please check that preprocessing.py and evaluation.py "
        "have completed successfully."
    )


features = np.load(
    os.path.join(OUTPUT_DIR, "features.npy")
)

labels = np.load(
    os.path.join(OUTPUT_DIR, "labels.npy")
)

X_test = np.load(
    os.path.join(PREPROCESS_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(PREPROCESS_DIR, "y_test.npy")
)

single_predictions = np.load(
    os.path.join(EVALUATION_DIR, "single_predictions.npy")
)

multi_predictions = np.load(
    os.path.join(EVALUATION_DIR, "multi_predictions.npy")
)

with open(
    os.path.join(EVALUATION_DIR, "evaluation_summary.json"),
    "r"
) as file:
    summary = json.load(file)

comparison = pd.read_csv(
    os.path.join(EVALUATION_DIR, "model_comparison.csv")
)


# ==========================================================
# 3. VALIDATE DATA
# ==========================================================

if features.ndim != 2:
    raise ValueError("features.npy must be a 2D array.")

if len(features) != len(labels):
    raise ValueError("Features and labels have different lengths.")

if X_test.ndim != 2:
    raise ValueError("X_test.npy must be a 2D array.")

if len(X_test) != len(y_test):
    raise ValueError("Test features and labels have different lengths.")

if len(y_test) != len(single_predictions):
    raise ValueError("Single-band predictions have incorrect length.")

if len(y_test) != len(multi_predictions):
    raise ValueError("Multi-band predictions have incorrect length.")

if not np.isfinite(features).all():
    raise ValueError("Features contain NaN or infinite values.")

if not np.isfinite(X_test).all():
    raise ValueError("Test features contain NaN or infinite values.")

if not set(np.unique(labels)).issubset({0, 1}):
    raise ValueError("Labels must contain only 0 and 1.")

if not set(np.unique(y_test)).issubset({0, 1}):
    raise ValueError("Test labels must contain only 0 and 1.")

if not set(np.unique(single_predictions)).issubset({0, 1}):
    raise ValueError("Single predictions must contain only 0 and 1.")

if not set(np.unique(multi_predictions)).issubset({0, 1}):
    raise ValueError("Multi predictions must contain only 0 and 1.")

best_band = int(summary["best_single_band"])
selected_bands = summary["selected_five_bands"]

if not 1 <= best_band <= features.shape[1]:
    raise ValueError("Selected single band is outside the feature range.")

if not selected_bands:
    raise ValueError("No multi-frequency bands found.")

if min(selected_bands) < 1 or max(selected_bands) > features.shape[1]:
    raise ValueError("Selected multi-frequency band is outside the feature range.")

if X_test.shape[1] != features.shape[1]:
    raise ValueError("Training and test feature counts do not match.")

if not {"Model", "Accuracy", "Balanced_Accuracy",
        "Precision", "Recall", "F1_Score", "ROC_AUC"}.issubset(
            comparison.columns
        ):
    raise ValueError("model_comparison.csv has unexpected columns.")

print("\nData loaded and validated successfully.")
print("Total observations:", len(features))
print("Total frequency bands:", features.shape[1])
print("Test observations:", len(y_test))
print("Best single band:", best_band)
print("Selected five bands:", selected_bands)


# ==========================================================
# 4. CLASS DISTRIBUTION GRAPH
# ==========================================================

far_count = int(np.sum(labels == 0))
nearby_count = int(np.sum(labels == 1))

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Far", "Nearby"],
    [far_count, nearby_count]
)

plt.title("Distribution of Vessel Proximity Classes")
plt.xlabel("Vessel State")
plt.ylabel("Number of Observations")

for bar, value in zip(bars, [far_count, nearby_count]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "09_class_distribution.png"),
    dpi=300
)

plt.close()


# ==========================================================
# 5. SELECTED BAND MEAN COMPARISON
# ==========================================================


# ==========================================================
# 5. SELECTED BAND MEAN COMPARISON - IMPROVED POINT PLOT
# ==========================================================

bands_to_plot = sorted(
    set([best_band] + [int(b) for b in selected_bands])
)

far_means = []
nearby_means = []

for band_number in bands_to_plot:

    band_index = band_number - 1

    far_values = features[labels == 0, band_index]
    nearby_values = features[labels == 1, band_index]

    far_means.append(np.mean(far_values))
    nearby_means.append(np.mean(nearby_values))

x = np.arange(len(bands_to_plot))

plt.figure(figsize=(11, 6))

# Plot both class means as points
plt.plot(
    x,
    far_means,
    marker="o",
    markersize=8,
    linewidth=2,
    label="Far"
)

plt.plot(
    x,
    nearby_means,
    marker="s",
    markersize=8,
    linewidth=2,
    label="Nearby"
)

# Show exact values beside each point
for i, value in enumerate(far_means):
    plt.annotate(
        f"{value:.2f}",
        (x[i], value),
        xytext=(0, -15),
        textcoords="offset points",
        ha="center",
        fontsize=8
    )

for i, value in enumerate(nearby_means):
    plt.annotate(
        f"{value:.2f}",
        (x[i], value),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8
    )

plt.xticks(
    x,
    [f"Band {b}" for b in bands_to_plot]
)

plt.xlabel("Frequency Band")
plt.ylabel("Mean Feature Value")

plt.title(
    "Mean Feature Values of Far and Nearby Classes"
)

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUAL_DIR,
        "10_selected_band_mean_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# ==========================================================
# 6. MODEL PERFORMANCE COMPARISON
# ==========================================================

metrics = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(12, 6))

for index, row in comparison.iterrows():

    values = [float(row[m]) for m in metrics]

    plt.bar(
        x + (index - 0.5) * width,
        values,
        width,
        label=str(row["Model"])
    )

plt.xticks(
    x,
    [
        "Accuracy",
        "Balanced\nAccuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]
)

plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.title("Performance Comparison of Detection Methods")
plt.legend()
plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "11_model_performance_comparison.png"),
    dpi=300
)

plt.close()


# ==========================================================
# 7. CONFUSION MATRIX COMPARISON
# ==========================================================

single_cm = confusion_matrix(
    y_test,
    single_predictions,
    labels=[0, 1]
)

multi_cm = confusion_matrix(
    y_test,
    multi_predictions,
    labels=[0, 1]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay(
    confusion_matrix=single_cm,
    display_labels=["Far", "Nearby"]
).plot(
    ax=axes[0],
    cmap="Blues",
    colorbar=False
)

axes[0].set_title(f"Single Band: Band {best_band}")

ConfusionMatrixDisplay(
    confusion_matrix=multi_cm,
    display_labels=["Far", "Nearby"]
).plot(
    ax=axes[1],
    cmap="Greens",
    colorbar=False
)

axes[1].set_title("Five Frequency Bands")

plt.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_DIR, "12_confusion_matrix_comparison.png"),
    dpi=300
)

plt.close()


# ==========================================================
# 8. ROC CURVE COMPARISON
# ==========================================================

single_scores = X_test[:, best_band - 1]

multi_scores = np.mean(
    X_test[:, np.array(selected_bands) - 1],
    axis=1
)

single_fpr, single_tpr, _ = roc_curve(
    y_test,
    single_scores
)

multi_fpr, multi_tpr, _ = roc_curve(
    y_test,
    multi_scores
)

single_auc = auc(single_fpr, single_tpr)
multi_auc = auc(multi_fpr, multi_tpr)

plt.figure(figsize=(8, 6))

plt.plot(
    single_fpr,
    single_tpr,
    label=f"Single Band (AUC = {single_auc:.3f})"
)

plt.plot(
    multi_fpr,
    multi_tpr,
    label=f"Five Bands (AUC = {multi_auc:.3f})"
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
    os.path.join(VISUAL_DIR, "13_roc_curve_comparison.png"),
    dpi=300
)

plt.close()


# ==========================================================
# 9. SAVE VISUALIZATION SUMMARY
# ==========================================================

visualization_summary = {
    "total_observations": int(len(features)),
    "total_frequency_bands": int(features.shape[1]),
    "far_observations": far_count,
    "nearby_observations": nearby_count,
    "best_single_band": best_band,
    "selected_five_bands": [int(b) for b in selected_bands],
    "test_observations": int(len(y_test)),
    "single_band_test_auc": float(single_auc),
    "five_band_test_auc": float(multi_auc),
    "generated_graphs": [
        "09_class_distribution.png",
        "10_selected_band_mean_comparison.png",
        "11_model_performance_comparison.png",
        "12_confusion_matrix_comparison.png",
        "13_roc_curve_comparison.png"
    ]
}

with open(
    os.path.join(VISUAL_DIR, "visualization_summary.json"),
    "w"
) as file:
    json.dump(visualization_summary, file, indent=4)


# ==========================================================
# 10. COMPLETION MESSAGE
# ==========================================================

print("\n" + "=" * 60)
print("VISUALIZATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated graphs:")

for filename in visualization_summary["generated_graphs"]:
    print("-", filename)

print("\nResults folder:")
print(VISUAL_DIR)

print("\nAll graphs were saved successfully.")
