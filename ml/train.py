import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.services.recognition import SignCNN
from ml.dataset import DEFAULT_PROCESSED_DATA_PATH, load_datasets


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    """Return (average_loss, accuracy) on a dataset loader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train_model(
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    data_path: Path = DEFAULT_PROCESSED_DATA_PATH,
    output_path: Path = Path(settings.model_path),
    seed: int = 42,
) -> float:
    """Train SignCNN on processed Sign MNIST data and save the best checkpoint."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, test_dataset = load_datasets(data_path)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = SignCNN.create().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        train_loss = running_loss / total
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | test_loss={test_loss:.4f} | test_acc={test_acc:.4f}"
        )

        if test_acc >= best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), output_path)

    print(f"Saved best model (test_acc={best_acc:.4f}) to {output_path}")
    return best_acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SignCNN on Sign Language MNIST.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_PROCESSED_DATA_PATH)
    parser.add_argument("--output", type=Path, default=Path(settings.model_path))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_path=args.data_path,
        output_path=args.output,
        seed=args.seed,
    )
