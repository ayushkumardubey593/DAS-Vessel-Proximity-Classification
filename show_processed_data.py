
import numpy as np
import pandas as pd

# Load preprocessed training and testing data
X_train = np.load("output/preprocessed/X_train.npy")
X_test = np.load("output/preprocessed/X_test.npy")
y_train = np.load("output/preprocessed/y_train.npy")
y_test = np.load("output/preprocessed/y_test.npy")

print("TRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)

# Display first 5 training observations
columns = [f"Band_{i}" for i in range(1, X_train.shape[1] + 1)]

df = pd.DataFrame(X_train[:5], columns=columns)
df.insert(0, "Label", y_train[:5])

print("\nFIRST 5 TRAINING OBSERVATIONS:")
print(df.to_string(index=False))

# Export sample to Excel
df.to_excel("Processed_Data_Sample.xlsx", index=False)

print("\nExcel file created: Processed_Data_Sample.xlsx")
