from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app.core.config import settings

LABELS = [letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if letter not in {"J", "Z"}]


class ModelUnavailableError(Exception):
    """Raised when no usable trained model is configured."""


class SignCNN:
    """Defined lazily so API startup does not require importing PyTorch."""

    @staticmethod
    def create():
        try:
            import torch.nn as nn
        except ImportError as exc:
            raise ModelUnavailableError("Inference dependencies are missing; install requirements.txt.") from exc

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.25), nn.Linear(128, 24)
                )

            def forward(self, image):
                return self.classifier(self.features(image))

        return Network()


@lru_cache(maxsize=1)
def _load_model(model_path_str: str):
    model_path = Path(model_path_str)
    if not model_path.is_file():
        raise ModelUnavailableError(
            f"Trained model not found at {model_path}. Train the SignCNN and set MODEL_PATH."
        )
    try:
        import torch
        model = SignCNN.create()
        weights = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(weights, dict) and "state_dict" in weights:
            weights = weights["state_dict"]
        model.load_state_dict(weights)
        model.eval()
        return model
    except ModelUnavailableError:
        raise
    except Exception as exc:
        raise ModelUnavailableError(f"Could not load the trained model at {model_path}.") from exc


def predict_image(image: Image.Image) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailableError("Inference dependencies are missing; install requirements.txt.") from exc

    model = _load_model(settings.model_path)
    # Sign MNIST is grayscale with a dark background and light hand shape.
    image = ImageOps.grayscale(image).resize((28, 28), Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        class_id = int(torch.argmax(probabilities).item())
    return {
        "success": True,
        "label": LABELS[class_id],
        "class_id": class_id,
        "confidence": float(probabilities[class_id].item()),
    }
