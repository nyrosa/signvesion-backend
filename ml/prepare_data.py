
import pandas as pd
import numpy as np

# 1. Load the original datasets
train_df = pd.read_csv("data/sign_mnist_train.csv")
test_df = pd.read_csv("data/sign_mnist_test.csv")

# 2. Separate features (X) and labels (y)
X_train = train_df.drop("label", axis=1).to_numpy(dtype=np.float32)
y_train = train_df["label"].to_numpy(dtype=np.int64)

X_test = test_df.drop("label", axis=1).to_numpy(dtype=np.float32)
y_test = test_df["label"].to_numpy(dtype=np.int64)

# 3. Check the image dimensions
assert X_train.shape[1] == 784
assert X_test.shape[1] == 784

# 4. Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# 5. Reshape images for CNN input
X_train = X_train.reshape(-1, 1, 28, 28)
X_test = X_test.reshape(-1, 1, 28, 28)

# 6. Create a mapping for the 24 alphabet classes
original_classes = sorted(np.unique(y_train))

label_mapping = {
    original_label: new_label
    for new_label, original_label in enumerate(original_classes)
}

# 7. Remap training and testing labels
if not set(np.unique(y_test)).issubset(label_mapping):
    raise ValueError("Test dataset contains an unknown label.")

y_train = np.array(
    [label_mapping[label] for label in y_train],
    dtype=np.int64
)

y_test = np.array(
    [label_mapping[label] for label in y_test],
    dtype=np.int64
)

# 8. Save processed datasets
np.savez_compressed(
    "data/processed_sign_mnist.npz",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    original_classes=np.array(original_classes)
)

# 9. Display preprocessing results
print("\n===== PREPROCESSING RESULTS =====")

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)

print("\n===== NORMALIZATION =====")
print("Minimum pixel:", X_train.min())
print("Maximum pixel:", X_train.max())

print("\n===== CLASS INFORMATION =====")
print("Number of classes:", len(original_classes))
print("Label mapping:", label_mapping)

print("\nProcessed dataset saved successfully!")
