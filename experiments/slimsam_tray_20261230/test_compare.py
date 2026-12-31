"""Offline rule checks. The last test needs the local run_01 files."""
import unittest
import numpy as np

from experiments.slimsam_tray_20261230.compare import HERE, compare, load_run, suppress_parts


class ContainmentTests(unittest.TestCase):
    def test_boundary_and_order(self):
        big = dict(query=2, box=[0, 0, 20, 20])
        small = dict(query=1, box=[11, 0, 21, 10])
        for rows in ([big, small], [small, big]):
            kept, removed = suppress_parts(rows)
            self.assertEqual(kept, [big])
            self.assertEqual(removed, [dict(part=1, whole=2, fraction=.9)])
        small["box"] = [12, 0, 22, 10]
        self.assertEqual(len(suppress_parts([small, big])[0]), 2)

    def test_same_box_disjoint_masks(self):
        rows = [dict(query=i, box=[0, 0, 2, 2], area=2) for i in range(2)]
        diagonal = np.eye(2, dtype=bool)
        self.assertEqual(len(suppress_parts(rows)[0]), 1)
        self.assertEqual(len(suppress_parts(rows, {0: diagonal, 1: ~diagonal})[0]), 2)

    def test_empty_input_and_invalid_box(self):
        self.assertEqual(suppress_parts([]), ([], []))
        with self.assertRaises(ValueError):
            suppress_parts([dict(query=1, box=[0, 0, 0, 2])])

    @unittest.skipUnless((HERE / "run_01/results.json").is_file(), "local masks unavailable")
    def test_saved_run(self):
        sample, report, masks = load_run(HERE / "run_01")
        self.assertEqual((report["raw_masks"], len(masks)), (27, 9))
        result = compare(sample, report, masks)
        for key, expected in [("dino", (5, 4, 3, 3)), ("sam", (8, 5, 3, 3)),
                              ("boxes_only", (4, 3, 3, 0)), ("mask_parts", (4, 3, 3, 0))]:
            self.assertEqual(tuple(result[key][k] for k in ("raw","scoped","correct","fp")), expected)
        for key in ("boxes_only", "mask_parts"):
            self.assertEqual(set(result[key]["queries"]), {1, 4, 15, 17})
            self.assertEqual(result[key]["ignored"], [1])
