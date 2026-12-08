
import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. SETTINGS
# ==========================================

DATASET = "dataset_sensor_range_1440_1690_0.h5"
OUTPUT = "output"

THRESHOLD = 1000

os.makedirs(OUTPUT, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 55)
print("MARKOV CHAIN ANALYSIS")
print("Vessel Proximity - North Sea, Zeebrugge")
print("=" * 55)


# ==========================================
# 2. LOAD DISTANCE AND TIMESTAMPS
# ==========================================

print("\nLoading dataset...")

with h5py.File(DATASET, "r") as f:

    distance = np.asarray(
        f["y"][:],
        dtype=np.float64
    ).reshape(-1)

    raw_dates = f["datetimes"][:]


dates = pd.to_datetime(
    [
        x.decode("utf-8") if isinstance(x, bytes)
        else str(x)
        for x in raw_dates
    ],
    utc=True,
    errors="coerce"
)

if len(distance) != len(dates):
    raise ValueError("Distance and timestamp counts differ.")

print("Total observations:", len(distance))


# ==========================================
# 3. DATA CLEANING AND TIME ORDERING
# ==========================================

df = pd.DataFrame({
    "Timestamp": dates,
    "Distance_m": distance
})

df = df.dropna()

df = df[
    np.isfinite(df["Distance_m"])
    & (df["Distance_m"] >= 0)
]

df = df.sort_values(
    "Timestamp",
    kind="stable"
).reset_index(drop=True)

print("Valid observations:", len(df))

print("Recording starts:", df["Timestamp"].min())
print("Recording ends:", df["Timestamp"].max())


# ==========================================
# 4. DEFINE TWO PROXIMITY STATES
# ==========================================

df["State"] = np.where(
    df["Distance_m"] <= THRESHOLD,
    1,
    0
)

print("\n===== STATE DISTRIBUTION =====")

state_counts = df["State"].value_counts().sort_index()

print("Far (0):", state_counts.get(0, 0))
print("Nearby (1):", state_counts.get(1, 0))


# ==========================================
# 5. CALCULATE TRANSITION COUNTS
# ==========================================
states = df["State"].to_numpy()

# Calculate time difference between consecutive observations
time_diffs = (
    df["Timestamp"].diff().dt.total_seconds().to_numpy()
)

# Find normal observation interval
positive_diffs = time_diffs[
    np.isfinite(time_diffs) & (time_diffs > 0)
]

median_interval = np.median(positive_diffs)

MAX_GAP = 1.5 * median_interval

# Keep only valid consecutive observations
valid_pairs = (
    (time_diffs[1:] > 0) &
    (time_diffs[1:] <= MAX_GAP)
)

current_states = states[:-1][valid_pairs]
next_states = states[1:][valid_pairs]

# Calculate transition counts
transition_counts = np.zeros(
    (2, 2),
    dtype=np.int64
)

np.add.at(
    transition_counts,
    (current_states, next_states),
    1
)

print("\n===== TIME GAP VALIDATION =====")
print("Median interval:", median_interval, "seconds")
print("Maximum allowed gap:", MAX_GAP, "seconds")
print("Valid transitions:", len(current_states))
print("Ignored transitions:", len(states) - 1 - len(current_states))


print("\n===== TRANSITION COUNTS =====")
print(transition_counts)


# ==========================================
# 6. TRANSITION PROBABILITY MATRIX
# ==========================================

row_totals = transition_counts.sum(axis=1)

transition_matrix = np.divide(
    transition_counts,
    row_totals[:, None],
    out=np.zeros((2, 2), dtype=float),
    where=row_totals[:, None] != 0
)

print("\n===== TRANSITION PROBABILITY MATRIX =====")

print(pd.DataFrame(
    transition_matrix,
    index=["Far", "Nearby"],
    columns=["Next Far", "Next Nearby"]
))


# ==========================================
# 7. SAVE TRANSITION MATRICES
# ==========================================

pd.DataFrame(
    transition_counts,
    index=["Far", "Nearby"],
    columns=["Next Far", "Next Nearby"]
).to_csv(
    f"{OUTPUT}/markov_transition_counts.csv"
)

pd.DataFrame(
    transition_matrix,
    index=["Far", "Nearby"],
    columns=["Next Far", "Next Nearby"]
).to_csv(
    f"{OUTPUT}/markov_transition_matrix.csv"
)


# ==========================================
# 8. TRANSITION HEATMAP
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    transition_matrix,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    xticklabels=["Next Far", "Next Nearby"],
    yticklabels=["Current Far", "Current Nearby"],
    cbar_kws={"label": "Transition Probability"}
)

plt.title("Markov Chain: Vessel Proximity Transitions")
plt.xlabel("Next Observation State")
plt.ylabel("Current Observation State")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT}/07_markov_transition_heatmap.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. STATE TIMELINE
# ==========================================


# ==========================================
# 9. STATE TIMELINE (GAP-CORRECTED)
# ==========================================

sample_size = min(1000, len(df))

sample_df = df.iloc[:sample_size].copy()

timeline_times = sample_df["Timestamp"].tolist()
timeline_states = sample_df["State"].to_numpy()

# Create plotting arrays with breaks at large time gaps
plot_times = []
plot_states = []

for i in range(sample_size):

    if i > 0:

        gap = (
            timeline_times[i] - timeline_times[i - 1]
        ).total_seconds()

        # Break the line when recording gap exceeds MAX_GAP
        if gap > MAX_GAP:

            midpoint = (
                timeline_times[i - 1]
                + (timeline_times[i] - timeline_times[i - 1]) / 2
            )

            plot_times.append(midpoint)
            plot_states.append(np.nan)

    plot_times.append(timeline_times[i])
    plot_states.append(timeline_states[i])

plt.figure(figsize=(14, 5))

plt.step(
    plot_times,
    plot_states,
    where="post",
    linewidth=1.2
)

plt.yticks(
    [0, 1],
    ["Far", "Nearby"]
)

plt.ylim(-0.05, 1.05)

plt.xlabel("Recording Time")
plt.ylabel("Vessel Proximity State")

plt.title(
    "Vessel Proximity State Over Time "
    "(First 1000 Observations, Recording Gaps Removed)"
)

plt.xticks(rotation=30)
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT}/08_vessel_state_timeline.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 10. INTERPRETATION
# ==========================================

print("\n===== MARKOV ANALYSIS INTERPRETATION =====")

if row_totals[0] > 0:
    print(
        "Probability of staying Far:",
        round(transition_matrix[0, 0], 4)
    )

    print(
        "Probability of moving from Far to Nearby:",
        round(transition_matrix[0, 1], 4)
    )

if row_totals[1] > 0:
    print(
        "Probability of moving from Nearby to Far:",
        round(transition_matrix[1, 0], 4)
    )

    print(
        "Probability of staying Nearby:",
        round(transition_matrix[1, 1], 4)
    )


# ==========================================
# 11. FINAL STATUS
# ==========================================

print("\n" + "=" * 55)
print("MARKOV ANALYSIS COMPLETED")
print("=" * 55)

print("\nGenerated files:")

print("07_markov_transition_heatmap.png")
print("08_vessel_state_timeline.png")
print("markov_transition_counts.csv")
print("markov_transition_matrix.csv")

print("\nAll files saved in:", OUTPUT)
