import unittest

import numpy as np
import torch

from app.services.recognition import SignCNN
from ml.dataset import SignLanguageDataset


class MLModuleTests(unittest.TestCase):
    def test_sign_language_dataset_shapes_and_dtypes(self):
        images = np.random.rand(10, 1, 28, 28).astype(np.float32)
        labels = np.arange(10, dtype=np.int64)

        dataset = SignLanguageDataset(images, labels)
        self.assertEqual(len(dataset), 10)

        sample_img, sample_label = dataset[0]
        self.assertEqual(sample_img.shape, (1, 28, 28))
        self.assertEqual(sample_img.dtype, torch.float32)
        self.assertEqual(sample_label.dtype, torch.int64)
        self.assertEqual(sample_label.item(), 0)

    def test_sign_cnn_output_shape(self):
        model = SignCNN.create()
        batch = torch.randn(4, 1, 28, 28)
        logits = model(batch)
        self.assertEqual(logits.shape, (4, 24))


if __name__ == "__main__":
    unittest.main()
