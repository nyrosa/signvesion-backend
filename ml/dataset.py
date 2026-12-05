
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SignLanguageDataset(Dataset):

    def __init__(self, images, labels):
        self.images = torch.from_numpy(images).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        return image, label


def load_datasets():
    data = np.load("data/processed_sign_mnist.npz")

    train_dataset = SignLanguageDataset(
        data["X_train"],
        data["y_train"]
    )

    test_dataset = SignLanguageDataset(
        data["X_test"],
        data["y_test"]
    )

    return train_dataset, test_dataset

from torch.utils.data import DataLoader

from ml.dataset import load_datasets


# Load datasets
train_dataset, test_dataset = load_datasets()

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# Get one batch
images, labels = next(iter(train_loader))

print("\n===== DATASET INFORMATION =====")
print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))

print("\n===== BATCH INFORMATION =====")
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

print("\n===== IMAGE INFORMATION =====")
print("Image data type:", images.dtype)
print("Label data type:", labels.dtype)
print("Minimum pixel:", images.min().item())
print("Maximum pixel:", images.max().item())

print("\n===== FIRST 10 LABELS =====")
print(labels[:10].tolist())
