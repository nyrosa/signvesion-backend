
import pandas as pd
import numpy as np

# 1. Define dataset paths
train_path = "data/sign_mnist_train.csv"
test_path = "data/sign_mnist_test.csv"

# 2. Load CSV datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 3. Display dataset information
print("\n===== DATASET INFORMATION =====")

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# 4. Display the first five records
print("\n===== FIRST FIVE ROWS =====")
print(train_df.head())

# 5. Check column information
print("\n===== COLUMN INFORMATION =====")
print(train_df.info())

# 6. Check missing values
print("\n===== MISSING VALUES =====")
print("Training missing values:", train_df.isnull().sum().sum())
print("Testing missing values:", test_df.isnull().sum().sum())

# 7. Check label distribution
print("\n===== LABEL DISTRIBUTION =====")
print(train_df["label"].value_counts().sort_index())

# 8. Check pixel value range
pixel_columns = train_df.columns.drop("label")

print("\n===== PIXEL INFORMATION =====")
print("Minimum pixel value:", train_df[pixel_columns].min().min())
print("Maximum pixel value:", train_df[pixel_columns].max().max())

# 9. Check duplicate records
print("\n===== DUPLICATE RECORDS =====")
print("Duplicates:", train_df.duplicated().sum())

