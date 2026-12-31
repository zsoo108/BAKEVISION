import math
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image
from torchvision.ops import nms

from backend.services.dino_clip import (
    LocalRunner, _context_crop, _review_nested_fragments, camera_detection_boxes,
    clip_class_vectors, clip_relative_scores, filter_detection_boxes,
)
from backend.services.dino_clip_process import DinoClipProcess


class PostprocessingTests(unittest.TestCase):
    def test_local_process_limits_small_cpu_threads_without_overriding_explicit_settings(self):
        for cores, env, expected in [
            (8, {}, '3'), (2, {}, None), (16, {}, None),
            (8, {'OMP_NUM_THREADS': '2'}, '2'), (8, {'MKL_NUM_THREADS': '4'}, None),
        ]:
            with self.subTest(cores=cores, env=env), patch.dict('os.environ', env, clear=True), \
                    patch('os.cpu_count', return_value=cores), patch('subprocess.Popen') as launch:
                DinoClipProcess()._start()
                worker_env = launch.call_args.kwargs['env']
                self.assertEqual(worker_env.get('OMP_NUM_THREADS'), expected)
                self.assertEqual(worker_env.get('MKL_NUM_THREADS'), env.get('MKL_NUM_THREADS'))

    def test_aligned_large_peers_recover_two_items_from_one_partial_box(self):
        boxes = torch.tensor([[62., 22., 90., 52.], [0., 20., 55., 70.], [45., 10., 100., 60.],
                              [1., 20., 56., 70.], [45., 11., 100., 61.]])
        scores = torch.tensor([.23, .38, .35, .29, .27])
        counts = {}
        found, values = camera_detection_boxes(boxes, scores, 100, 100, nms, counts)
        torch.testing.assert_close(found, boxes[[1, 2]])
        torch.testing.assert_close(values, scores[[1, 2]])
        self.assertEqual(counts['count_review_boxes'], 2)
        # A missing supporting proposal is insufficient to increase the count.
        counts = {}
        found, _ = camera_detection_boxes(boxes[:-1], scores[:-1], 100, 100, nms, counts)
        self.assertEqual(len(found), 1)
        self.assertNotIn('count_review_boxes', counts)

    def test_overlapping_parts_can_form_one_item_but_separate_breads_are_preserved(self):
        boxes = torch.tensor([[10., 10., 60., 60.], [10., 11., 60., 61.],
                              [12., 12., 56., 40.], [12., 32., 55., 59.], [18., 17., 38., 29.]])
        scores = torch.tensor([.45, .28, .35, .23, .21])
        counts = {}
        found, _ = camera_detection_boxes(boxes, scores, 100, 100, nms, counts)
        torch.testing.assert_close(found, boxes[:1])
        self.assertEqual(counts['count_review_boxes'], 1)
        for separate, second in [(41, .23), (32, .31)]:
            boxes[3, 1] = separate
            scores[3] = second
            counts = {}
            found, _ = camera_detection_boxes(boxes, scores, 100, 100, nms, counts)
            self.assertEqual(len(found), 3)
            self.assertNotIn('count_review_boxes', counts)

    def test_only_one_fully_nested_weaker_same_product_is_suppressed(self):
        item = dict(box=[0, 0, 60, 60], confidence=.45, needs_review=False, product_id=9, detection_id=1)
        part = dict(item, box=[1, 1, 24, 24], confidence=.25, detection_id=2)
        parent, = _review_nested_fragments([dict(item), part])
        self.assertTrue(parent['camera_count_review'])
        for change in [dict(product_id=5), dict(needs_review=True), dict(confidence=.43),
                       dict(box=[1, 1, 62, 24]), dict(camera_alternative={'product_id': 5})]:
            self.assertEqual(len(_review_nested_fragments([dict(item), dict(part, **change)])), 2)
        sibling = dict(part, detection_id=3, box=[30, 30, 53, 53])
        self.assertEqual(len(_review_nested_fragments([dict(item), part, sibling])), 3)

    def test_chip_variant_needs_both_views_or_remains_only_a_hint(self):
        runner = LocalRunner.__new__(LocalRunner)
        runner.classes = ['melonbread', 'chocolatemuffin']
        runner.class_ids = dict(melonbread=13, chocolatemuffin=8)
        runner.camera_view_changes, runner.camera_variant_hints = set(), {}
        runner.clip_processor = Mock(return_value={})
        runner.clip = Mock()
        runner.camera_class_vectors = runner.camera_variant_vectors = torch.eye(2)
        scores = torch.tensor([[.6, .4], [.6, .4]])
        wide = torch.tensor([[.10, .90], [.10, .90]])
        close = torch.tensor([[.20, .80], [.60, .40]])
        with patch('backend.services.dino_clip.clip_relative_scores', side_effect=[scores.clone(), wide, close]):
            runner._check_camera_views(Image.new('RGB', (80, 80)), [[20, 20, 40, 50]] * 2, scores, 16, torch.eye(2))
        torch.testing.assert_close(scores, torch.tensor([[.15, .85], [.6, .4]]))
        self.assertEqual(runner.camera_view_changes, {16})
        self.assertEqual(runner.camera_variant_hints[17][0], 'chocolatemuffin')
        self.assertEqual(runner.clip.get_image_features.call_count, 1)

    def test_context_is_square_padded_at_edges_and_bounded_for_wide_frames(self):
        image = Image.new('RGB', (2000, 800), 'red')
        crop = _context_crop(image, (0, 0, 100, 40))
        self.assertEqual(crop.size, (150, 150))
        self.assertEqual(crop.getpixel((0, 0)), (128, 128, 128))
        self.assertEqual(crop.getpixel((75, 75)), (255, 0, 0))
        self.assertEqual(_context_crop(image, (100, 200, 1800, 400)).size, (1024, 1024))

    def test_second_view_only_changes_uncertain_boxes_with_strong_active_evidence(self):
        runner = LocalRunner.__new__(LocalRunner)
        runner.classes = ['melonbread', 'croissant', 'inactive']
        runner.class_ids = dict(melonbread=13, croissant=1, inactive=9)
        runner.camera_view_changes = set()
        runner.clip_processor = Mock(return_value={})
        runner.clip = Mock()
        runner.camera_class_vectors = torch.eye(3)
        scores = torch.tensor([[.05, .90, .05], [.05, .65, .30], [.15, .65, .20],
                               [.05, .65, .30], [.05, .65, .30]])
        old = scores.clone()
        context = torch.tensor([[.95, .03, .02], [.60, .30, .10],
                                [.05, .05, .90], [.05, .90, .05]])
        with patch('backend.services.dino_clip.clip_relative_scores', return_value=context):
            runner._check_camera_views(Image.new('RGB', (80, 80)), [[20, 20, 40, 50]] * 5, scores, 16, None)
        self.assertEqual(len(runner.clip_processor.call_args.kwargs['images']), 4)
        self.assertEqual(runner.camera_view_changes, {17})
        old[1] = (old[1] + context[0]) / 2
        torch.testing.assert_close(scores, old)

    def test_stronger_whole_box_replaces_a_fragment_without_adding_an_item(self):
        boxes = torch.tensor([[10., 10., 40., 40.], [65., 10., 95., 40.],
                              [0., 0., 45., 50.], [1., 1., 46., 51.]])
        scores = torch.tensor([.35, .30, .39, .48])
        original = boxes.clone()
        counts = {}
        found, values = camera_detection_boxes(boxes, scores, 100, 100, nms, counts)
        torch.testing.assert_close(found, boxes[[3, 1]])
        torch.testing.assert_close(values, scores[[3, 1]])
        torch.testing.assert_close(original, boxes)
        self.assertEqual(counts['after_relative_area'], 2)
        # Ordinary photo filtering still drops both oversized proposals.
        photo, _ = filter_detection_boxes(boxes, scores, 100, 100, nms)
        torch.testing.assert_close(photo, boxes[:2])

    def test_partial_box_is_not_expanded_into_a_group_or_an_unrelated_item(self):
        for candidate, score in [
            ([0., 0., 85., 45.], .50),  # covers the neighbor
            ([0., 0., 75., 65.], .60),  # too large
            ([20., 10., 70., 55.], .60),  # misses part of the item
            ([0., 0., 50., 50.], .30),  # weaker than the original
        ]:
            with self.subTest(candidate=candidate):
                boxes = torch.tensor([[10., 10., 40., 40.], [70., 10., 95., 40.], candidate])
                scores = torch.tensor([.35, .31, score])
                found, values = camera_detection_boxes(boxes, scores, 100, 100, nms, {})
                torch.testing.assert_close(found, boxes[:2])
                torch.testing.assert_close(values, scores[:2])

    def test_single_fragment_must_span_both_dimensions_of_the_larger_box(self):
        for width, height, expected in [(25., 25., 1), (15., 45., 0)]:
            boxes = torch.tensor([[0., 0., width, height], [0., 0., 50., 55.]])
            found, _ = camera_detection_boxes(boxes, torch.tensor([.25, .4]), 100, 100, nms, {})
            torch.testing.assert_close(found, boxes[[expected]])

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
