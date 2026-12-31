import math
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image
from torchvision.ops import nms

from backend.services.dino_clip import (
    LocalRunner, camera_detection_boxes, clip_class_vectors, clip_relative_scores, filter_detection_boxes,
)


class PostprocessingTests(unittest.TestCase):
    def test_closeup_reuses_only_a_dominant_single_box(self):
        boxes = torch.tensor([[0., 0., 80., 80.], [5., 5., 15., 15.], [60., 60., 75., 75.]])
        scores = torch.tensor([.45, .29, .28])
        counts = {}
        for n in (1, 2):
            result, _ = camera_detection_boxes(boxes[:n], scores[:n], 100, 100, nms, counts)
            torch.testing.assert_close(result, boxes[:1])
            self.assertEqual(counts['after_relative_area'], 1)
        result, _ = camera_detection_boxes(boxes, scores, 100, 100, nms, counts)
        torch.testing.assert_close(result, boxes[1:])
        for weak in (torch.tensor([.28, .2]), torch.tensor([.4, .5])):
            result, _ = camera_detection_boxes(boxes[:2], weak, 100, 100, nms, counts)
            torch.testing.assert_close(result, boxes[1:2])
        # A frame-sized region or two competing large boxes should not be rescued.
        for candidates in (
            torch.tensor([[0., 0., 95., 95.]]),
            torch.tensor([[0., 0., 60., 60.], [40., 40., 100., 100.]]),
        ):
            result, _ = camera_detection_boxes(candidates, torch.ones(len(candidates)), 100, 100, nms, counts)
            self.assertEqual(len(result), 0)

    def test_camera_text_is_cached_by_class_and_leaves_ordinary_prompts_intact(self):
        runner = LocalRunner.__new__(LocalRunner)
        runner.torch = torch
        runner.classes = ['pretzel', 'bagel', 'croissant']
        runner.class_vectors = torch.eye(3)
        runner.clip_processor = Mock(return_value={})
        runner.clip = Mock()
        runner.clip.get_text_features.return_value = torch.tensor([[0., 0., 1.]] * 3 + [[1., 0., 0.]] * 3)
        torch.testing.assert_close(runner.camera_class_vectors, torch.eye(3)[[2, 1, 0]])
        torch.testing.assert_close(runner.class_vectors, torch.eye(3))
        self.assertIs(runner.camera_class_vectors, runner.camera_class_vectors)
        runner.clip.get_text_features.assert_called_once()
        self.assertIn('pretzel', runner.clip_processor.call_args.kwargs['text'][0])

    def test_camera_profile_preserves_original_crop_and_skips_small_frames_uploads_and_trials(self):
        runner = LocalRunner.__new__(LocalRunner)
        runner.torch, runner.nms = torch, nms
        runner.dino_processor = Mock()
        runner.dino_processor.return_value = type('Inputs', (dict,), {'input_ids': None})()
        runner.dino_processor.post_process_grounded_object_detection.return_value = [
            {'boxes': torch.tensor([[20., 15., 170., 85.]]), 'scores': torch.tensor([.9])}
        ]
        runner.dino = Mock()
        runner.clip = Mock(logit_scale=torch.tensor(1.))
        runner.clip.get_image_features.return_value = torch.tensor([[1., 0.]])
        runner.clip_processor = Mock(return_value={})
        runner.classes = ['bagel', 'croissant']
        runner.class_vectors, runner.camera_class_vectors = torch.eye(2), torch.eye(2).flip(0)
        runner.camera_advisor = None
        for size, kwargs, optimized in [
            ((960, 720), {'camera': True}, True),
            ((365, 547), {'camera': True}, False),
            ((960, 720), {}, False),
            ((960, 720), {'camera': True, 'trial': True}, False),
        ]:
            with self.subTest(size=size, kwargs=kwargs):
                detections = runner(Image.new('RGB', size), **kwargs)
                self.assertEqual(detections[0][2][0], 'croissant' if optimized else 'bagel')
                self.assertEqual(runner.dino_processor.call_args.kwargs.get('size'),
                                 {'shortest_edge': 640, 'longest_edge': 1067} if optimized else None)
                self.assertEqual(runner.clip_processor.call_args.kwargs['images'][0].size, (150, 70))
                post = runner.dino_processor.post_process_grounded_object_detection
                self.assertEqual(post.call_args.kwargs['target_sizes'], [size[::-1]])

    def test_camera_advisor_is_cached_and_receives_all_crop_batches_once(self):
        runner = LocalRunner.__new__(LocalRunner)
        runner.torch = torch
        batches = [torch.ones(16, 512), torch.zeros(2, 512)]
        with patch('backend.services.camera_advisor.load_advisor') as load:
            self.assertIsNone(runner._camera_predictions([]))
            load.assert_not_called()
            advisor = load.return_value
            advisor.predict.return_value = [(17, .8)] * 18
            self.assertEqual(runner._camera_predictions(batches), [(17, .8)] * 18)
            advisor.predict.assert_called_once()
            torch.testing.assert_close(advisor.predict.call_args.args[0], torch.cat(batches))
            advisor.predict.return_value = [(17, .8)]
            self.assertIsNone(runner._camera_predictions(batches))
            advisor.predict.side_effect = ValueError('bad features')
            self.assertIsNone(runner._camera_predictions(batches))
            load.assert_called_once_with()

    def test_unavailable_camera_advisor_does_not_abort_analysis(self):
        runner = LocalRunner.__new__(LocalRunner)
        with patch('backend.services.camera_advisor.load_advisor', side_effect=OSError('missing')) as load:
            self.assertIsNone(runner._camera_predictions([torch.ones(1, 512)]))
            self.assertIsNone(runner._camera_predictions([torch.ones(1, 512)]))
            load.assert_called_once_with()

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
