
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_PROCESSED_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed_sign_mnist.npz"


class SignLanguageDataset(Dataset):
    """PyTorch Dataset wrapping preprocessed Sign MNIST images and labels."""

    def __init__(self, images, labels):
        self.images = torch.from_numpy(images).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        return image, label


def load_datasets(data_path: str | Path = DEFAULT_PROCESSED_DATA_PATH):
    """Load preprocessed Sign MNIST train and test datasets from an .npz archive."""
    data = np.load(data_path)

    train_dataset = SignLanguageDataset(
        data["X_train"],
        data["y_train"],
    )

    test_dataset = SignLanguageDataset(
        data["X_test"],
        data["y_test"],
    )

    return train_dataset, test_dataset
