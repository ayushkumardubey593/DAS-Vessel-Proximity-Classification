
import h5py
import numpy as np

FILE_PATH = "dataset_sensor_range_1440_1690_0.h5"

with h5py.File(FILE_PATH, "r") as f:

    # 1. Vessel distance
    y = np.asarray(f["y"][:])

    print("\n===== VESSEL DISTANCE =====")
    print("Minimum:", np.nanmin(y))
    print("Maximum:", np.nanmax(y))
    print("Average:", np.nanmean(y))
    print("First 20 values:", y[:20])

    # 2. Timestamp information
    dates = f["datetimes"]

    print("\n===== TIMESTAMPS =====")
    print("First 5:")
    for d in dates[:5]:
        print(d)

    print("Last 5:")
    for d in dates[-5:]:
        print(d)

    # 3. Ship information
    print("\n===== SHIP INFORMATION =====")

    ship = f["ship_info"]

    for key in ship.keys():

        data = ship[key]

        print("\nField:", key)
        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("First 5 values:", data[:5])

    # 4. DAS measurements
    print("\n===== DAS SIGNAL ANALYSIS =====")

    X = f["X"]

    sample = np.asarray(X[:100], dtype=np.float64)

    print("Sample shape:", sample.shape)
    print("Minimum:", np.nanmin(sample))
    print("Maximum:", np.nanmax(sample))
    print("Mean:", np.nanmean(sample))
    print("Standard deviation:", np.nanstd(sample))

    print("\nPercentiles:")
    print(np.nanpercentile(sample, [0, 25, 50, 75, 100]))

print("\nINSPECTION COMPLETED!")
