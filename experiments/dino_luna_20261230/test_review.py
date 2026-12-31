"""Tests use only the compact replay data and artificial boxes."""
import unittest

from experiments.dino_luna_20261230.run import HERE, compare, evaluate, read


def row(code=1, x=0):
    return dict(box=[x, 0, x + 30, 20], class_id=code, score=.20, clip_margin=.05)


class ReviewTests(unittest.TestCase):
    def test_exact_thresholds_and_product_zero(self):
        self.assertFalse(compare([row(0)], [row(0, 10)])["review"])
        self.assertTrue(compare([row()], [row(x=11)])["review"])

    def test_equal_totals_but_swapped_labels(self):
        result = compare([row(), row(11, 60)], [row(11), row(1, 60)])
        self.assertFalse(result["count_mismatch"])
        self.assertTrue(all(result["d_flags"]))
        self.assertTrue(all(result["l_flags"]))
        self.assertTrue(result["review"])

    def test_multiple_matches_in_either_direction(self):
        for a, b in [(1, 2), (2, 1)]:
            result = compare([row()] * a, [row()] * b)
            self.assertTrue(result["count_mismatch"])
            self.assertTrue(all(result["d_flags"] + result["l_flags"]))

    def test_unknown_and_existing_review_do_not_pass(self):
        self.assertTrue(compare([row(None)], [row(None)])["review"])
        self.assertTrue(compare([dict(row(), clip_margin=.049)], [row()])["review"])
        self.assertTrue(compare([dict(row(), score=.199)], [row()], trial=True)["review"])

    def test_empty_and_missing(self):
        self.assertTrue(compare([], [])["review"])
        self.assertTrue(compare([row()], [])["review"])
        with self.assertRaises(ValueError):
            compare([], None)

    def test_replay(self):
        sample = read(HERE / "sample.json")
        results = evaluate(sample)
        for key, expected in [("기본", (2, 3, 2, 1)), ("완화", (8, 5, 1, 0))]:
            r = results[key]
            self.assertTrue(r["review"] and r["count_mismatch"])
            self.assertEqual((sum(map(bool, r["d_flags"])), sum(map(bool, r["l_flags"])),
                              r["unflagged"]["correct"], r["unflagged"]["fp"]), expected)
            i = next(i for i, p in enumerate(sample["dino"][key]["rows"]) if p["query"] == 7)
            self.assertAlmostEqual(r["links"][i][0][1], .85617, places=5)
            self.assertEqual(bool(r["d_flags"][i]), key == "완화")
        relaxed = results["완화"]["dino"]
        self.assertEqual((relaxed["croissant"]["raw"], relaxed["croissant"]["scoped"], relaxed["correct"]),
                         (5, 4, 3))

    def test_review_does_not_see_truth_or_ignored_regions(self):
        sample = read(HERE / "sample.json")
        before = evaluate(sample)
        sample["truth"] = sample["truth"][:1]
        sample["ignored"] = []
        after = evaluate(sample)
        for mode in before:
            for field in ("counts", "links", "review", "d_flags", "l_flags"):
                self.assertEqual(before[mode][field], after[mode][field])
