
import os
import json
import h5py
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


# ==================================================
# 1. SETTINGS
# ==================================================

DATASET = "dataset_sensor_range_1440_1690_0.h5"

FEATURE_FILE = "output/features.npy"
LABEL_FILE = "output/labels.npy"

OUTPUT = "output/preprocessed"

os.makedirs(OUTPUT, exist_ok=True)

print("=" * 60)
print("DAS DATA PREPROCESSING")
print("=" * 60)


# ==================================================
# 2. CHECK AND LOAD FEATURES AND LABELS
# ==================================================

if not os.path.exists(DATASET):
    raise FileNotFoundError(f"Dataset not found: {DATASET}")

if not os.path.exists(FEATURE_FILE):
    raise FileNotFoundError(f"Features not found: {FEATURE_FILE}")

if not os.path.exists(LABEL_FILE):
    raise FileNotFoundError(f"Labels not found: {LABEL_FILE}")

features = np.load(FEATURE_FILE, mmap_mode="r")
labels = np.load(LABEL_FILE)

labels = np.asarray(labels).reshape(-1)

print("\nFEATURE VALIDATION")
print("-" * 40)

print("Features shape:", features.shape)
print("Labels shape:", labels.shape)

if features.ndim != 2:
    raise ValueError("Features must be a 2D array.")

if len(features) != len(labels):
    raise ValueError(
        f"Feature-label mismatch: {len(features)} vs {len(labels)}"
    )

if len(labels) == 0:
    raise ValueError("No observations found.")

if not np.isin(labels, [0, 1]).all():
    raise ValueError("Labels must contain only 0 and 1.")

print("Feature-label alignment: PASSED")
print("Number of frequency bands:", features.shape[1])


# ==================================================
# 3. LOAD AND VALIDATE TIMESTAMPS
# ==================================================

print("\nTIMESTAMP VALIDATION")
print("-" * 40)

with h5py.File(DATASET, "r") as f:

    if "datetimes" not in f:
        raise KeyError("The datetimes dataset is missing in HDF5.")

    raw_dates = f["datetimes"][:]

if len(raw_dates) != len(labels):
    raise ValueError(
        f"Timestamp-label mismatch: {len(raw_dates)} vs {len(labels)}"
    )

decoded_dates = []

for value in raw_dates:

    if isinstance(value, (bytes, np.bytes_)):
        decoded_dates.append(value.decode("utf-8"))
    else:
        decoded_dates.append(str(value))

dates = pd.to_datetime(
    decoded_dates,
    utc=True,
    errors="coerce"
)

print("First timestamp:", dates.min())
print("Last timestamp:", dates.max())

print("Total timestamps:", len(dates))
print("Invalid timestamps:", dates.isna().sum())


# ==================================================
# 4. REMOVE INVALID OBSERVATIONS
# ==================================================

print("\nDATA QUALITY CHECK")
print("-" * 40)

valid_features = np.zeros(len(labels), dtype=bool)

# Check features in chunks to avoid unnecessary memory usage.
CHUNK_SIZE = 10000

for start in range(0, len(labels), CHUNK_SIZE):

    end = min(start + CHUNK_SIZE, len(labels))

    chunk = np.asarray(
        features[start:end],
        dtype=np.float64
    )

    valid_features[start:end] = np.isfinite(chunk).all(axis=1)

valid_labels = np.isin(labels, [0, 1])

valid_timestamps = ~dates.isna()

valid = (
    valid_features
    & valid_labels
    & valid_timestamps
)

X = np.asarray(
    features[valid],
    dtype=np.float64
)

y = labels[valid]

valid_dates = dates[valid]

print("Total observations:", len(labels))
print("Valid observations:", len(y))
print("Removed observations:", len(labels) - len(y))

if len(y) == 0:
    raise ValueError("No valid observations remain.")

if not np.isfinite(X).all():
    raise ValueError("Invalid numerical values remain in features.")


# ==================================================
# 5. RECORDING DAY ANALYSIS
# ==================================================

print("\nRECORDING DAY ANALYSIS")
print("-" * 40)

day_values = valid_dates.strftime("%Y-%m-%d").to_numpy()

unique_days = np.sort(np.unique(day_values))

print("Total recording days:", len(unique_days))

for day in unique_days:
    count = np.sum(day_values == day)
    print(f"{day}: {count} observations")

if len(unique_days) < 3:
    raise ValueError(
        "At least 3 recording days are required "
        "for this training/testing split."
    )


# ==================================================
# 6. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==================================================

# Reserve the last two recording days for testing.

test_days = unique_days[-2:]

train_mask = ~np.isin(day_values, test_days)
test_mask = np.isin(day_values, test_days)

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

train_dates = valid_dates[train_mask]
test_dates = valid_dates[test_mask]

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Training or testing dataset is empty.")

print("\nTRAINING DAYS:", unique_days[:-2])
print("TESTING DAYS:", test_days)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==================================================
# 7. CLASS DISTRIBUTION VALIDATION
# ==================================================

print("\nTRAINING CLASS DISTRIBUTION")
print("-" * 40)

train_counts = pd.Series(
    y_train
).value_counts().reindex([0, 1], fill_value=0)

print(train_counts)

print("\nTESTING CLASS DISTRIBUTION")
print("-" * 40)

test_counts = pd.Series(
    y_test
).value_counts().reindex([0, 1], fill_value=0)

print(test_counts)

for class_id in [0, 1]:

    if train_counts[class_id] == 0:
        print(f"WARNING: Class {class_id} is missing in training.")

    if test_counts[class_id] == 0:
        print(f"WARNING: Class {class_id} is missing in testing.")


# ==================================================
# 8. FEATURE SCALING
# ==================================================

print("\nFEATURE SCALING")
print("-" * 40)

scaler = StandardScaler()

# Fit only on training observations.
X_train_scaled = scaler.fit_transform(X_train)

# Apply training parameters to testing observations.
X_test_scaled = scaler.transform(X_test)

print("Scaling completed.")

print(
    "Training mean (first 5 features):",
    np.round(X_train_scaled.mean(axis=0)[:5], 4)
)

print(
    "Training standard deviation (first 5 features):",
    np.round(X_train_scaled.std(axis=0)[:5], 4)
)


# ==================================================
# 9. SAVE PREPROCESSED DATA
# ==================================================

print("\nSAVING PREPROCESSED DATA")
print("-" * 40)

np.save(
    os.path.join(OUTPUT, "X_train.npy"),
    X_train_scaled
)

np.save(
    os.path.join(OUTPUT, "X_test.npy"),
    X_test_scaled
)

np.save(
    os.path.join(OUTPUT, "y_train.npy"),
    y_train
)

np.save(
    os.path.join(OUTPUT, "y_test.npy"),
    y_test
)

joblib.dump(
    scaler,
    os.path.join(OUTPUT, "scaler.pkl")
)

# Save split information for reproducibility.
split_metadata = {
    "total_observations": int(len(labels)),
    "valid_observations": int(len(y)),
    "removed_observations": int(len(labels) - len(y)),
    "total_recording_days": int(len(unique_days)),
    "training_days": unique_days[:-2].tolist(),
    "testing_days": test_days.tolist(),
    "training_shape": list(X_train_scaled.shape),
    "testing_shape": list(X_test_scaled.shape),
    "training_class_distribution": {
        str(k): int(v) for k, v in train_counts.items()
    },
    "testing_class_distribution": {
        str(k): int(v) for k, v in test_counts.items()
    },
    "scaling": "StandardScaler fitted on training data only"
}

with open(
    os.path.join(OUTPUT, "preprocessing_metadata.json"),
    "w",
    encoding="utf-8"
) as f:

    json.dump(split_metadata, f, indent=4)


# ==================================================
# 10. FINAL VERIFICATION
# ==================================================

print("\nFINAL VERIFICATION")
print("-" * 40)

for filename in [
    "X_train.npy",
    "X_test.npy",
    "y_train.npy",
    "y_test.npy"
]:

    path = os.path.join(OUTPUT, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Output missing: {filename}")

    print(filename, "SAVED")

print("\nTraining observations:", len(y_train))
print("Testing observations:", len(y_test))

print("Training features:", X_train_scaled.shape)
print("Testing features:", X_test_scaled.shape)

print("\nAll scaled features finite:",
      np.isfinite(X_train_scaled).all()
      and np.isfinite(X_test_scaled).all())

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)
