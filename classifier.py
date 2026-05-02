from __future__ import annotations

from abc import ABC, abstractmethod

import joblib
import numpy as np
import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────────────────────────────────────

class DigitClassificationInterface(ABC):
    """Abstract base class every digit-classification backend must implement."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Return predicted digit (0-9) for a 28×28×1 uint8/float image."""

    def train(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "Training is not implemented in DigitClassifier. "
            "Use train_models.py to train and save model weights."
        )


# ──────────────────────────────────────────────────────────────────────────────
# CNN backend
# ──────────────────────────────────────────────────────────────────────────────

class _LeNet(nn.Module):
    """Compact LeNet-style CNN for 28×28 greyscale images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                              # → 14×14
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                              # → 7×7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class CNNClassifier(DigitClassificationInterface):
    """
    CNN-based MNIST classifier.

    Parameters
    ----------
    model_path : str
        Path to a ``torch.save``-d state-dict file (produced by train_models.py).
    device : str, optional
        ``"cuda"`` or ``"cpu"``. Defaults to CUDA when available.
    """

    def __init__(self, model_path: str = "models/cnn.pt", device: str | None = None) -> None:
        self._device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._net = _LeNet().to(self._device)
        state = torch.load(model_path, map_location=self._device, weights_only=True)
        self._net.load_state_dict(state)
        self._net.eval()

    def predict(self, image: np.ndarray) -> int:
        """
        Parameters
        ----------
        image : np.ndarray, shape (28, 28, 1), dtype uint8 or float32

        Returns
        -------
        int
            Predicted digit 0-9.
        """
        arr = image.astype(np.float32) / 255.0          # normalise to [0, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (1, 28, 28)
        tensor = tensor.unsqueeze(0).to(self._device)    # (1, 1, 28, 28)
        with torch.no_grad():
            logits = self._net(tensor)
        return int(logits.argmax(dim=1).item())


# ──────────────────────────────────────────────────────────────────────────────
# Random-Forest backend
# ──────────────────────────────────────────────────────────────────────────────

class RandomForestClassifier(DigitClassificationInterface):
    """
    Random-Forest MNIST classifier backed by scikit-learn.

    Parameters
    ----------
    model_path : str
        Path to a ``joblib``-serialised ``sklearn.ensemble.RandomForestClassifier``
        (produced by train_models.py).
    """

    def __init__(self, model_path: str = "models/rf.pkl") -> None:
        self._model = joblib.load(model_path)

    def predict(self, image: np.ndarray) -> int:
        """
        Parameters
        ----------
        image : np.ndarray, shape (28, 28, 1), dtype uint8 or float32

        Returns
        -------
        int
            Predicted digit 0-9.
        """
        flat = image.astype(np.float32).reshape(1, 784) / 255.0  # → (1, 784)
        return int(self._model.predict(flat)[0])


# ──────────────────────────────────────────────────────────────────────────────
# Random baseline
# ──────────────────────────────────────────────────────────────────────────────

class RandomClassifier(DigitClassificationInterface):
    """
    Baseline classifier that returns a uniformly random digit.

    Internally uses the 10×10 centre crop of the image (consumed but not used
    for the prediction, satisfying the interface contract).

    Parameters
    ----------
    seed : int | None
        Optional random seed for reproducibility in testing.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _centre_crop(image: np.ndarray) -> np.ndarray:
        """Extract the 10×10 centre crop from a 28×28×1 image."""
        r0, c0 = (28 - 10) // 2, (28 - 10) // 2  # 9, 9
        return image[r0:r0 + 10, c0:c0 + 10, 0]   # → (10, 10)

    def predict(self, image: np.ndarray) -> int:
        """
        Parameters
        ----------
        image : np.ndarray, shape (28, 28, 1), dtype uint8 or float32

        Returns
        -------
        int
            Random digit 0-9.
        """
        _crop = self._centre_crop(image)  # consumed as per contract
        return int(self._rng.integers(0, 10))


# ──────────────────────────────────────────────────────────────────────────────
# Public facade
# ──────────────────────────────────────────────────────────────────────────────

_ALGORITHM_MAP: dict[str, type[DigitClassificationInterface]] = {
    "cnn":  CNNClassifier,
    "rf":   RandomForestClassifier,
    "rand": RandomClassifier,
}


class DigitClassifier:
    """
    Unified interface for MNIST digit classification.

    All algorithms accept a **28×28×1** numpy array and return a single
    integer (0-9), regardless of which backend is active.  Input
    preprocessing (flattening, cropping, tensor conversion) is handled
    internally by each backend.

    Parameters
    ----------
    algorithm : {"cnn", "rf", "rand"}
        Backend to use.
    **kwargs
        Forwarded verbatim to the selected backend's ``__init__``.
        E.g. ``model_path="models/cnn.pt"`` for CNN/RF backends.

    Examples
    --------
    >>> clf = DigitClassifier("cnn")
    >>> clf.predict(image)   # image.shape == (28, 28, 1)
    7

    >>> clf = DigitClassifier("rf")
    >>> clf.predict(image)
    7

    >>> clf = DigitClassifier("rand", seed=0)
    >>> clf.predict(image)
    5
    """

    def __init__(self, algorithm: str, **kwargs) -> None:
        if algorithm not in _ALGORITHM_MAP:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Choose from: {list(_ALGORITHM_MAP)}"
            )
        self._algorithm = algorithm
        self._backend: DigitClassificationInterface = _ALGORITHM_MAP[algorithm](**kwargs)

    # Training is explicitly NOT supported at this level.
    def train(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "DigitClassifier does not implement training. "
            "Run train_models.py to produce pre-trained model files."
        )

    def predict(self, image: np.ndarray) -> int:
        """
        Classify a single handwritten digit image.

        Parameters
        ----------
        image : np.ndarray, shape (28, 28, 1), dtype uint8 or float32
            Greyscale MNIST-format image.

        Returns
        -------
        int
            Predicted digit in [0, 9].
        """
        if image.shape != (28, 28, 1):
            raise ValueError(
                f"Expected image shape (28, 28, 1), got {image.shape}"
            )
        return self._backend.predict(image)

    def __repr__(self) -> str:
        return f"DigitClassifier(algorithm={self._algorithm!r})"
