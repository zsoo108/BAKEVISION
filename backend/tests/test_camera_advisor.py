import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from backend.catalog import ACTIVE_CLASSES
from backend.services.camera_advisor import CameraAdvisor, load_advisor


class CameraAdvisorTests(unittest.TestCase):
    def test_normalizes_features_and_preserves_sparse_class_ids(self):
        ids = np.array(sorted(ACTIVE_CLASSES))
        weights = np.eye(len(ids), 512) * 6
        advisor = CameraAdvisor(ids, weights, np.zeros(len(ids)))
        features = torch.eye(512)[:len(ids)] * 7
        predictions = advisor.predict(features)
        self.assertEqual([p[0] for p in predictions], ids.tolist())
        self.assertAlmostEqual(predictions[-1][1], np.exp(6) / (np.exp(6) + len(ids) - 1))
        with self.assertRaises(ValueError):
            advisor.predict(torch.zeros((1, 512)))

    def test_missing_and_invalid_models_are_not_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'camera14.npz'
            self.assertIsNone(load_advisor(target))
            np.savez(target, ids=np.arange(14), weights=np.zeros((14, 512)), bias=np.zeros(14))
            with self.assertRaises(ValueError):
                load_advisor(target)
            np.savez(target, ids=np.array(sorted(ACTIVE_CLASSES)), weights=np.zeros((14, 513)), bias=np.zeros(14))
            with self.assertRaises(ValueError):
                load_advisor(target)
