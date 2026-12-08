
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

FILE_PATH = "dataset_sensor_range_1440_1690_0.h5"

os.makedirs("output", exist_ok=True)

with h5py.File(FILE_PATH, "r") as f:

    # 1. Vessel distance
    distance = f["y"][:]

    # 2. Timestamps
    raw_dates = f["datetimes"][:]

    dates = [
        x.decode("utf-8") if isinstance(x, bytes)
        else str(x)
        for x in raw_dates
    ]

    dates = pd.to_datetime(dates, utc=True)

    # 3. Vessel information
    ship_types = f["ship_info/type"][:]

    ship_types = [
        x.decode("utf-8", errors="replace").strip()
        if isinstance(x, bytes) else str(x)
        for x in ship_types
    ]

# 4. Create DataFrame
df = pd.DataFrame({
    "Date": dates,
    "Distance_m": distance,
    "Ship_Type": ship_types
})

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["Distance_m"])

print("\n===== VESSEL DISTANCE ANALYSIS =====")

print("Minimum distance:", df["Distance_m"].min())
print("Maximum distance:", df["Distance_m"].max())
print("Average distance:", df["Distance_m"].mean())

print("\nDistance percentiles:")
print(df["Distance_m"].describe(
    percentiles=[0.25, 0.50, 0.75]
))

# 5. Distance-based reference classes
THRESHOLD = 1000

df["Vessel_Class"] = np.where(
    df["Distance_m"] <= THRESHOLD,
    "Nearby",
    "Far"
)

print("\n===== CLASS DISTRIBUTION =====")
print(df["Vessel_Class"].value_counts())

print("\n===== VESSEL TYPES =====")
print(df["Ship_Type"].value_counts().head(15))

print("\n===== RECORDING PERIOD =====")
print("Start:", df["Date"].min())
print("End:", df["Date"].max())

# 6. Graph: Distance distribution
plt.figure(figsize=(9, 5))

plt.hist(
    df["Distance_m"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    THRESHOLD,
    linestyle="--",
    label="1 km reference threshold"
)

plt.xlabel("Vessel Distance (metres)")
plt.ylabel("Number of Observations")
plt.title("Vessel Distance Distribution")

plt.legend()
plt.tight_layout()
plt.savefig("output/01_distance_distribution.png", dpi=300)
plt.show()

# 7. Graph: Class distribution
plt.figure(figsize=(7, 5))

df["Vessel_Class"].value_counts().plot(
    kind="bar",
    edgecolor="black"
)

plt.xlabel("Vessel Class")
plt.ylabel("Number of Observations")
plt.title("Nearby vs Far Vessel Observations")

plt.tight_layout()
plt.savefig("output/02_class_distribution.png", dpi=300)
plt.show()

# 8. Save dataset summary
df.to_csv("output/distance_analysis.csv", index=False)

print("\nAnalysis completed!")
print("Graphs and CSV saved in output folder.")
