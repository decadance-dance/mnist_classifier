# MNIST Digit Classifier — OOP Design

Three interchangeable backends behind a single `DigitClassifier` facade.

## Class hierarchy

```
DigitClassificationInterface  (ABC)
    ├── CNNClassifier          PyTorch LeNet  — 28×28×1 input
    ├── RandomForestClassifier sklearn RF     — flattened to 784-d internally
    └── RandomClassifier       random digit   — uses 10×10 centre crop internally

DigitClassifier                public facade, selects backend by name
```

Every backend receives the same **28×28×1 numpy array** through `DigitClassifier.predict()` and returns a single `int` (0–9). Preprocessing (flattening, cropping, tensor conversion) is encapsulated inside each backend class.

## API usage

```python
import numpy as np
from classifier import DigitClassifier

image = np.zeros((28, 28, 1), dtype=np.uint8)  # replace with real image

# CNN backend (best accuracy)
clf = DigitClassifier("cnn")
clf.predict(image)  # → int

# Random Forest backend
clf = DigitClassifier("rf")
clf.predict(image)  # → int

# Random baseline
clf = DigitClassifier("rand")
clf.predict(image)  # → int

# Training is intentionally not supported at this level
clf.train()  # raises NotImplementedError
```

## Docker

```bash
# build
docker build -t mnist-classifier .

# run
docker run --rm mnist-classifier
```

## Adding a new backend

1. Subclass `DigitClassificationInterface` and implement `predict(image) -> int`.
2. Register it in `_ALGORITHM_MAP` in `classifier.py`.

```python
class MyModel(DigitClassificationInterface):
    def predict(self, image: np.ndarray) -> int:
        ...

_ALGORITHM_MAP["my"] = MyModel
```