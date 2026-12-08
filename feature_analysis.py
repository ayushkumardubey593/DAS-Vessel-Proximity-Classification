import os
import json
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# DAS FEATURE ANALYSIS - NORTH SEA, ZEEBRUGGE
# Reuses the existing feature cache when its settings match.
# No PCA, SVM, Random Forest, or other ML classifier is used.
# ============================================================

FILE_PATH = "dataset_sensor_range_1440_1690_0.h5"
OUTPUT = "output"

FEATURE_FILE = os.path.join(OUTPUT, "features.npy")
LABEL_FILE = os.path.join(OUTPUT, "labels.npy")
META_FILE = os.path.join(OUTPUT, "feature_metadata.json")

THRESHOLD = 1000
BATCH_SIZE = 128

# Kept unchanged from your previous code to allow cache reuse.
# Verify from the dataset documentation that these channels are noisy.
NOISY_CHANNELS = [59, 60, 61]

os.makedirs(OUTPUT, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

print("=" * 65)
print("DAS FEATURE ANALYSIS")
print("North Sea - Zeebrugge, Belgium")
print("=" * 65)

# 1. CHECK DATASET
if not os.path.isfile(FILE_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {FILE_PATH}. "
        "Keep the HDF5 file in the same folder as this Python file."
    )

with h5py.File(FILE_PATH, "r") as f:
    if "X" not in f or "y" not in f:
        raise KeyError("The HDF5 file must contain datasets named X and y.")
    total, channels, bands = f["X"].shape
    distance = np.asarray(f["y"][:], dtype=np.float64).reshape(-1)

if len(distance) != total:
    raise ValueError("The number of X observations and y distances differs.")
if bands != 100:
    raise ValueError(f"Expected 100 frequency bands, found {bands}.")

print(f"\nObservations: {total:,}")
print(f"Spatial channels: {channels}")
print(f"Frequency bands: {bands}")
print(f"Nearby threshold: {THRESHOLD} m")

# 2. CHECK FEATURE CACHE
# These keys match the previous version so valid cached arrays are reused.
metadata = {
    "file_size": os.path.getsize(FILE_PATH),
    "file_modified": os.path.getmtime(FILE_PATH),
    "threshold": THRESHOLD,
    "noisy_channels": NOISY_CHANNELS,
    "batch_size": BATCH_SIZE,
    "observations": total,
    "channels": channels,
    "bands": bands
}

cache_valid = False
if (
    os.path.exists(FEATURE_FILE)
    and os.path.exists(LABEL_FILE)
    and os.path.exists(META_FILE)
):
    try:
        with open(META_FILE, "r", encoding="utf-8") as f:
            old_metadata = json.load(f)

        if old_metadata == metadata:
            old_features = np.load(FEATURE_FILE, mmap_mode="r")
            old_labels = np.load(LABEL_FILE, mmap_mode="r")
            if old_features.shape == (total, bands) and old_labels.shape == (total,):
                cache_valid = True
                print("\nValid feature cache found. Reusing saved features.")
            else:
                print("\nCache dimensions differ. Re-extraction is required.")
        else:
            print("\nCache settings differ. Re-extraction is required.")
    except Exception as exc:
        print(f"\nCache could not be read ({exc}). Re-extraction is required.")

# 3. FEATURE EXTRACTION - ONLY IF CACHE IS INVALID
if not cache_valid:
    print("\nStarting feature extraction...")
    keep_channels = [i for i in range(channels) if i not in NOISY_CHANNELS]
    if not keep_channels:
        raise ValueError("No usable spatial channels remain.")

    feature_map = np.lib.format.open_memmap(
        FEATURE_FILE,
        mode="w+",
        dtype=np.float64,
        shape=(total, bands)
    )

    with h5py.File(FILE_PATH, "r") as f:
        X = f["X"]
        for start in range(0, total, BATCH_SIZE):
            end = min(start + BATCH_SIZE, total)

            # Read one batch and retain the selected spatial channels.
            block = np.asarray(X[start:end, :, :], dtype=np.float64)
            block = block[:, keep_channels, :]

            # Average energy across spatial channels for each frequency band.
            energy = np.nanmean(block, axis=1)
            energy = np.nan_to_num(
                energy, nan=0.0, posinf=0.0, neginf=0.0
            )
            energy = np.log10(np.maximum(energy, 1e-30))
            feature_map[start:end, :] = energy
            print(f"Processed {end:,}/{total:,}")

    feature_map.flush()
    del feature_map

    # 0 = Far, 1 = Nearby, -1 = invalid distance.
    labels = np.full(total, -1, dtype=np.int8)
    finite_distance = np.isfinite(distance)
    labels[finite_distance] = (
        distance[finite_distance] <= THRESHOLD
    ).astype(np.int8)

    np.save(LABEL_FILE, labels)
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print("\nFeature extraction and cache saving completed.")

# 4. LOAD AND VALIDATE ARRAYS
features = np.load(FEATURE_FILE, mmap_mode="r")
labels = np.load(LABEL_FILE, mmap_mode="r")

valid_label_rows = (
    np.isfinite(labels) & (labels >= 0) & (labels <= 1)
)
finite_feature_rows = np.all(np.isfinite(features), axis=1)
valid_rows = valid_label_rows & finite_feature_rows

if not np.any(valid_rows):
    raise ValueError("No observations have both valid labels and finite features.")

valid_features = np.asarray(features[valid_rows], dtype=np.float64)
valid_labels = np.asarray(labels[valid_rows], dtype=np.int8)

print("\n" + "=" * 55)
print("DATA VALIDATION")
print("=" * 55)
print("Feature matrix:", features.shape)
print("Valid observations:", int(valid_rows.sum()))
print("Invalid observations:", int(total - valid_rows.sum()))
print("Far observations:", int(np.sum(valid_labels == 0)))
print("Nearby observations:", int(np.sum(valid_labels == 1)))

# 5. CORRELATION MATRIX
print("\nCalculating correlation matrix...")

# Pearson correlation is calculated across observations for each pair of bands.
correlation = np.corrcoef(valid_features, rowvar=False)
correlation = np.nan_to_num(
    correlation, nan=0.0, posinf=0.0, neginf=0.0
)
correlation = (correlation + correlation.T) / 2.0
np.fill_diagonal(correlation, 1.0)

upper_values = correlation[np.triu_indices(bands, k=1)]
print("\nCORRELATION VALIDATION")
print("Minimum:", float(np.min(upper_values)))
print("Maximum:", float(np.max(upper_values)))
print("Mean:", float(np.mean(upper_values)))
print("Median:", float(np.median(upper_values)))
print("Negative pairs:", int(np.sum(upper_values < 0)))
print("Pairs above 0.9:", f"{np.mean(upper_values > 0.9) * 100:.2f}%")

band_names = [f"Band_{i+1}" for i in range(bands)]
pd.DataFrame(
    correlation, index=band_names, columns=band_names
).to_csv(os.path.join(OUTPUT, "correlation_matrix.csv"))

# Full 100 x 100 overview. Values are kept in the CSV because writing
# 10,000 numbers on one figure would make the graph unreadable.
plt.figure(figsize=(12, 10))
sns.heatmap(
    correlation, cmap="coolwarm", vmin=-1, vmax=1, center=0,
    square=True, xticklabels=10, yticklabels=10,
    cbar_kws={"label": "Pearson correlation"}
)
plt.title("DAS Frequency-Band Correlation (All 100 Bands)")
plt.xlabel("Frequency band")
plt.ylabel("Frequency band")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "03_correlation_heatmap_full.png"),
            dpi=300, bbox_inches="tight")
plt.close()


# Readable 5 x 5 correlation heatmap for the report
display_indices = np.linspace(0, bands - 1, 5, dtype=int)
display_corr = correlation[np.ix_(display_indices, display_indices)]
display_labels = [str(i + 1) for i in display_indices]

plt.figure(figsize=(10, 8))

sns.heatmap(
    display_corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 16, "weight": "bold"},
    square=True,
    xticklabels=display_labels,
    yticklabels=display_labels,
    linewidths=1,
    linecolor="white",
    cbar_kws={"label": "Pearson correlation"}
)

plt.title("DAS Correlation Heatmap (Selected Frequency Bands)",
          fontsize=16, fontweight="bold", pad=15)
plt.xlabel("Frequency band", fontsize=13)
plt.ylabel("Frequency band", fontsize=13)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12, rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT, "03_correlation_heatmap.png"),
    dpi=400,
    bbox_inches="tight"
)

plt.close()



# 6. COVARIANCE MATRIX
print("\nCalculating covariance matrix...")
covariance = np.cov(valid_features, rowvar=False, ddof=1)
covariance = np.nan_to_num(
    covariance, nan=0.0, posinf=0.0, neginf=0.0
)
covariance = (covariance + covariance.T) / 2.0

print("\nCOVARIANCE VALIDATION")
print("Minimum:", float(np.min(covariance)))
print("Maximum:", float(np.max(covariance)))
print("Mean:", float(np.mean(covariance)))
print("Diagonal minimum (variance):", float(np.min(np.diag(covariance))))
print("Diagonal maximum (variance):", float(np.max(np.diag(covariance))))

pd.DataFrame(
    covariance, index=band_names, columns=band_names
).to_csv(os.path.join(OUTPUT, "covariance_matrix.csv"))

cov_limit = float(np.max(np.abs(covariance)))
if not np.isfinite(cov_limit) or cov_limit == 0:
    cov_limit = 1.0
    
    
# Readable 5 x 5 covariance heatmap with actual values
display_indices = np.linspace(0, bands - 1, 5, dtype=int)

display_cov = covariance[np.ix_(display_indices, display_indices)]
display_labels = [str(i + 1) for i in display_indices]

plt.figure(figsize=(9, 8))

sns.heatmap(
    display_cov,
    cmap="coolwarm",
    vmin=-cov_limit,
    vmax=cov_limit,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 12, "weight": "bold"},
    square=True,
    xticklabels=display_labels,
    yticklabels=display_labels,
    linewidths=0.6,
    linecolor="white",
    cbar_kws={"label": "Covariance of log10 energy"}
)

plt.title("DAS Covariance Heatmap (Selected Frequency Bands)", fontsize=14, pad=15)
plt.xlabel("Frequency band", fontsize=11)
plt.ylabel("Frequency band", fontsize=11)
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT, "04_covariance_heatmap_readable.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()





# Annotated representative 10 x 10 covariance heatmap.
display_cov = covariance[np.ix_(display_indices, display_indices)]
plt.figure(figsize=(11, 9))
sns.heatmap(
    display_cov, cmap="coolwarm",
    vmin=-cov_limit, vmax=cov_limit, center=0,
    annot=True, fmt=".3g", annot_kws={"size": 7},
    square=True, xticklabels=display_labels, yticklabels=display_labels,
    linewidths=0.4, linecolor="white",
    cbar_kws={"label": "Covariance of log10 energy"}
)
plt.title("DAS Covariance Heatmap (Selected Bands with Values)")
plt.xlabel("Frequency band")
plt.ylabel("Frequency band")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, "04_covariance_heatmap.png"),
            dpi=300, bbox_inches="tight")
plt.close()


# 7. FAR VS NEARBY FEATURE DISTRIBUTIONS
# Use the same bin edges for both classes. Limit the display to the
# central 98% of the combined observations so extreme tails do not
# compress the main distribution.
selected_bands = [0, 24, 49, 74, 99]
print("\nCreating feature distribution plots...")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for plot_index, band_index in enumerate(selected_bands):
    values = valid_features[:, band_index]
    far_values = values[valid_labels == 0]
    nearby_values = values[valid_labels == 1]

    low, high = np.percentile(values, [1, 99])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(np.min(values)), float(np.max(values))
    if high <= low:
        high = low + 1e-6

    bins = np.linspace(low, high, 51)
    far_visible = far_values[(far_values >= low) & (far_values <= high)]
    near_visible = nearby_values[
        (nearby_values >= low) & (nearby_values <= high)
    ]

    if len(far_visible):
        axes[plot_index].hist(
            far_visible, bins=bins, density=True, histtype="step",
            linewidth=1.8, label=f"Far (n={len(far_values):,})"
        )
        axes[plot_index].axvline(
            np.median(far_values), linestyle="--", linewidth=1.2
        )

    if len(near_visible):
        axes[plot_index].hist(
            near_visible, bins=bins, density=True, histtype="step",
            linewidth=1.8, label=f"Nearby (n={len(nearby_values):,})"
        )
        axes[plot_index].axvline(
            np.median(nearby_values), linestyle=":", linewidth=1.5
        )

    axes[plot_index].set_title(f"Frequency Band {band_index + 1}")
    axes[plot_index].set_xlabel("Log10 mean energy")
    axes[plot_index].set_ylabel("Probability density")
    axes[plot_index].legend(fontsize=8)
    axes[plot_index].grid(alpha=0.25)

fig.delaxes(axes[5])
fig.suptitle("DAS Energy Distributions: Far vs Nearby", fontsize=15)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT, "05_feature_distribution.png"),
    dpi=300, bbox_inches="tight"
)
plt.close()


# 8. FEATURE BOXPLOTS
print("Creating feature boxplots...")
fig, axes = plt.subplots(1, 5, figsize=(17, 5))

for plot_index, band_index in enumerate(selected_bands):
    values = valid_features[:, band_index]
    far_values = values[valid_labels == 0]
    nearby_values = values[valid_labels == 1]

    axes[plot_index].boxplot(
        [far_values, nearby_values],
        showfliers=False
    )
    axes[plot_index].set_xticks([1, 2])
    axes[plot_index].set_xticklabels(["Far", "Nearby"])
    axes[plot_index].set_title(f"Band {band_index + 1}")
    axes[plot_index].set_ylabel("Log10 energy")
    axes[plot_index].grid(alpha=0.2)

fig.suptitle("DAS Energy Comparison by Vessel Proximity")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT, "06_feature_boxplot.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 9. FEATURE SUMMARY
print("Creating feature summary...")
summary_rows = []

for band_index in range(bands):
    values = valid_features[:, band_index]
    far_values = values[valid_labels == 0]
    nearby_values = values[valid_labels == 1]

    summary_rows.append({
        "Frequency_Band": band_index + 1,
        "Overall_Mean": float(np.mean(values)),
        "Overall_Standard_Deviation": float(np.std(values, ddof=1)),
        "Overall_Minimum": float(np.min(values)),
        "Overall_Maximum": float(np.max(values)),
        "Far_Mean": float(np.mean(far_values)) if len(far_values) else np.nan,
        "Nearby_Mean": float(np.mean(nearby_values)) if len(nearby_values) else np.nan,
        "Far_Observations": int(len(far_values)),
        "Nearby_Observations": int(len(nearby_values))
    })

pd.DataFrame(summary_rows).to_csv(
    os.path.join(OUTPUT, "feature_summary.csv"),
    index=False
)

# 10. COMPLETION
print("\n" + "=" * 65)
print("FEATURE ANALYSIS COMPLETED")
print("=" * 65)
print("Feature matrix:", features.shape)
print("Valid observations:", int(valid_rows.sum()))
print("\nGenerated files in output/:")
for filename in [
    "03_correlation_heatmap.png",
    "03_correlation_heatmap_full.png",
    "04_covariance_heatmap.png",
    "04_covariance_heatmap_full.png",
    "05_feature_distribution.png",
    "06_feature_boxplot.png",
    "correlation_matrix.csv",
    "covariance_matrix.csv",
    "feature_summary.csv"
]:
    print(filename)

print("\nFeature cache files retained:")
print("features.npy")
print("labels.npy")
print("feature_metadata.json")
print("\nNo PCA, SVM, Random Forest, or other ML classifier was used.")
print("=" * 65)
