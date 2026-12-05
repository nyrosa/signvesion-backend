from pathlib import Path
import sys

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset import load_datasets


def main():
    """Verify SignLanguageDataset and DataLoader batch shapes and value ranges."""
    train_dataset, test_dataset = load_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
    )

    images, labels = next(iter(train_loader))
    test_images, test_labels = next(iter(test_loader))

    print("\n===== DATASET INFORMATION =====")
    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))

    print("\n===== BATCH INFORMATION =====")
    print("Train images shape:", images.shape)
    print("Train labels shape:", labels.shape)
    print("Test images shape:", test_images.shape)
    print("Test labels shape:", test_labels.shape)

    print("\n===== IMAGE INFORMATION =====")
    print("Image data type:", images.dtype)
    print("Label data type:", labels.dtype)
    print("Minimum pixel:", images.min().item())
    print("Maximum pixel:", images.max().item())

    print("\n===== FIRST 10 LABELS =====")
    print(labels[:10].tolist())


if __name__ == "__main__":
    main()
