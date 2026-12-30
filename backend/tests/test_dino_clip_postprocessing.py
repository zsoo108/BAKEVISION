import math
import unittest

import torch
from torchvision.ops import nms

from backend.services.dino_clip import clip_class_vectors, clip_relative_scores, filter_detection_boxes


class PostprocessingTests(unittest.TestCase):
    def test_oversize_box_cannot_suppress_valid_box(self):
        boxes = torch.tensor([[0., 0., 50., 50.], [0., 0., 40., 40.]])
        counts = {}
        remaining, scores = filter_detection_boxes(boxes, torch.tensor([.9, .8]), 100, 100, nms, counts)
        torch.testing.assert_close(remaining, boxes[1:])
        torch.testing.assert_close(scores, torch.tensor([.8]))
        self.assertEqual(counts, {'after_max_area': 1, 'after_nms': 1, 'after_relative_area': 1})

    def test_median_interpolates_and_is_computed_after_nms(self):
        boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.],
                              [20., 0., 22., 2.], [30., 0., 33., 3.]])
        remaining, _ = filter_detection_boxes(boxes, torch.tensor([.9, .8, .7, .6]), 100, 100, nms)
        torch.testing.assert_close(remaining, boxes[[0, 2, 3]])
        remaining, _ = filter_detection_boxes(boxes[[0, 2]], torch.tensor([.9, .7]), 100, 100, nms)
        torch.testing.assert_close(remaining, boxes[:1])

    def test_clip_averages_normalized_features_and_applies_logit_scale(self):
        features = torch.tensor([[10., 0.], [20., 0.], [0., 1.],
                                 [0., 1.], [0., 2.], [0., 3.]])
        vectors = clip_class_vectors(features, [3, 3])
        torch.testing.assert_close(vectors, torch.tensor([[2 / math.sqrt(5), 1 / math.sqrt(5)], [0., 1.]]))
        scores = clip_relative_scores(torch.tensor([[5., 0.]]), vectors, torch.tensor(math.log(2)))
        expected = torch.tensor([[4 / math.sqrt(5), 0.]]).softmax(dim=-1)
        torch.testing.assert_close(scores, expected)
