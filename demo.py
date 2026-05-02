import argparse

import numpy as np
from torchvision import datasets

from classifier import DigitClassifier


def load_mnist_image(index: int) -> tuple[np.ndarray, int]:
    """Return (image_28x28x1, true_label) from MNIST test set."""
    ds = datasets.MNIST("data", train=False, download=True)
    img_tensor, label = ds[index]
    image = np.array(img_tensor).squeeze()[:, :, np.newaxis]  # (28, 28, 1)
    return image, int(label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo DigitClassifier")
    parser.add_argument("--index", type=int, default=0, help="MNIST test-set index")
    args = parser.parse_args()

    image, _ = load_mnist_image(args.index)
    print(f"Test image index : {args.index}")
    print(f"Image shape      : {image.shape}\n")

    for algo in ["cnn", "rf", "rand"]:
        clf = DigitClassifier(algo)
        pred = clf.predict(image)
        print(f"  {clf}  →  prediction={pred}")

    # Demonstrate that train() raises NotImplementedError
    print()
    try:
        DigitClassifier("rand").train()
    except NotImplementedError as e:
        print(f"train() correctly raises NotImplementedError:\n  {e}")


if __name__ == "__main__":
    main()
