"""Optional camera review suggestions using the existing 14-class linear classifier."""
from pathlib import Path

import numpy as np

from backend.catalog import ACTIVE_CLASSES

ADVISOR_PATH = Path(__file__).resolve().parents[2] / 'models/dino-clip/camera14.npz'


class CameraAdvisor:
    def __init__(self, ids, weights, bias):
        if (not np.array_equal(ids, sorted(ACTIVE_CLASSES)) or ids.dtype.kind not in 'iu'
                or weights.shape != (len(ids), 512) or bias.shape != ids.shape
                or not np.isfinite(weights).all() or not np.isfinite(bias).all()):
            raise ValueError('Unexpected camera classifier mapping or dimensions')
        self.ids = ids
        self.weights = weights
        self.bias = bias

    def predict(self, features):
        # The training script normalizes CLIP embeddings before logistic regression.
        x = features.detach().cpu().numpy()
        if x.ndim != 2 or x.shape[1] != 512 or not np.isfinite(x).all():
            raise ValueError('Invalid camera features')
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if (norm <= 0).any():
            raise ValueError('Empty camera feature')
        logits = (x / norm) @ self.weights.T + self.bias
        values = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = values / values.sum(axis=1, keepdims=True)
        return [(int(self.ids[i]), float(row[i])) for row, i in zip(probs, probs.argmax(axis=1), strict=True)]


def load_advisor(path=ADVISOR_PATH):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return CameraAdvisor(data['ids'], data['weights'], data['bias'])
