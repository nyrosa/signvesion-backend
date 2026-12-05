
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load training dataset
df = pd.read_csv("data/sign_mnist_train.csv")

# 2. Separate features and labels
X = df.drop("label", axis=1)
y = df["label"]

# 3. Get all available classes
classes = sorted(y.unique())

# 4. Create a 4 x 6 visualization grid
fig, axes = plt.subplots(4, 6, figsize=(12, 9))

# 5. Display one image for each class
for ax, label in zip(axes.flat, classes):

    # Find the first sample belonging to this class
    sample_index = y[y == label].index[0]

    # Extract its 784 pixel values
    pixels = X.loc[sample_index].to_numpy()

    # Reshape 784 values into a 28 x 28 image
    image = pixels.reshape(28, 28)

    # Convert numerical label into alphabet letter
    letter = chr(label + 65)

    # Display the image
    ax.imshow(image, cmap="gray")
    ax.set_title(f"Letter: {letter}")
    ax.axis("off")

plt.suptitle("Sign Language MNIST - Alphabet Visualization")
plt.tight_layout()

# Save the visualization
plt.savefig("ml/alphabet_visualization.png", dpi=150)

# Display the visualization
plt.show()
