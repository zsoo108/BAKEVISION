"""Small deterministic examples test the comparison, not the detector."""
import unittest

from experiments.containment_trays_20261230.evaluate import assess


def item(q, code, box):
    return dict(query=q, class_id=code, box=box)


def compare(rows, truth, scope="full", ignored=()):
    return assess("example", rows, dict(truth=truth, ignored=ignored, scope=scope))


class TestScoring(unittest.TestCase):
    def test_fragment_inside_bread(self):
        whole = item(0, 17, [0, 0, 100, 100])
        piece = item(1, 1, [40, 70, 80, 90])
        result = compare([whole, piece], [whole])
        self.assertEqual((result["before"]["fp"], result["after"]["fp"]), (1, 0))
        self.assertEqual(result["lost_correct"], [])

    def test_genuine_small_bread_can_be_lost(self):
        # The smaller bread is real in this artificial case, not an extra detection.
        small = item(1, 1, [30, 20, 60, 60])
        large = item(0, 17, [0, 0, 100, 100])
        result = compare([large, small], [large, small])
        self.assertEqual(result["before"]["merged"], [0])
        self.assertEqual(result["lost_positions"], [1])
        self.assertEqual(result["lost_correct"], [1])
        self.assertEqual(result["after"]["quantity_error"], 1)
        self.assertEqual(result["guarded_lost_correct"], [1])

    def test_group_review_preserves_distinct_children(self):
        big = item(9, 8, [0, 0, 100, 100])
        one = item(1, 8, [0, 0, 40, 90])
        two = item(2, 8, [50, 0, 95, 90])
        r = compare([big, one, two], [one, two])
        self.assertEqual(r["lost_correct"], [0, 1])
        self.assertEqual(r["guarded_lost_correct"], [])
        self.assertEqual(set(r["groups"][9]), {1, 2})
        self.assertEqual(r["guarded"]["fp"], 1)

    def test_target_only_and_ignore_regions(self):
        a = item(3, 1, [0, 0, 10, 10])
        other = item(4, 5, [20, 0, 30, 10])
        clipped = item(5, 1, [40, 0, 50, 10])
        result = compare([a, other, clipped], [a], "target", [clipped["box"]])
        self.assertEqual(result["before"]["correct"], 1)
        self.assertEqual(result["before"]["ignored"], [5])
        self.assertEqual(result["before"]["fp"], 0)

    def test_class_error_counts_both_shortage_and_excess(self):
        a = item(2, 1, [0, 0, 10, 10])
        result = compare([dict(a, class_id=5)], [a])
        self.assertEqual(result["after"]["quantity_error"], 2)
        self.assertEqual(result["after"]["missed"], 1)

    def test_inactive_label_and_empty_tray(self):
        a = item(0, 9, [0, 0, 10, 10])
        self.assertEqual(compare([a], [a])["active"], 0)
        self.assertEqual(compare([dict(a, class_id=1)], [], "synthetic_empty")["after"]["fp"], 1)
        self.assertEqual(compare([], [], "synthetic_empty")["after"]["fp"], 0)

    def test_no_label_leakage(self):
        a = item(0, 1, [0, 0, 50, 50])
        b = item(1, 5, [20, 0, 40, 30])
        self.assertEqual(compare([a,b], [a])["removed"], compare([a,b], [a,b])["removed"])
