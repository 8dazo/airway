import random
import unittest
import numpy as np
from reproduce import read, estimate, fingerprint
from scoring import tokens, word_counts
from validation import validate
from supplement import summarize, flip


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {
            n + ".csv": read(n + ".csv")
            for n in ("scores", "trials", "digests", "passes", "clipping")
        }
        cls.scores = cls.tables["scores.csv"]
        cls.specs = read("contrasts.csv") + read("additional.csv")

    def test_shuffle(self):
        shuffled = self.scores.copy()
        random.Random(17).shuffle(shuffled)
        validate(shuffled, self.tables["trials.csv"], self.tables["digests.csv"])
        self.assertEqual(fingerprint(shuffled), fingerprint(self.scores))
        for spec in self.specs:
            expected = [
                float(spec[k])
                for k in ("estimate" if "direction" in spec else "gain", "low", "high")
            ]
            np.testing.assert_allclose(
                estimate(shuffled, spec), expected, rtol=0, atol=1e-9
            )

    def test_bad_scores(self):
        target = next(
            i
            for i, r in enumerate(self.scores)
            if r["study"] == "6D" and r["group"] == "voice"
        )
        for field, value in [
            ("subject", "02"),
            ("words", "0"),
            ("words", "12"),
            ("group", "synthetic"),
            ("w2v", "-1"),
            ("vosk", "2.0"),
            ("dns", "nan"),
            ("estoi", "inf"),
            ("stoi", ""),
            ("bytes", "3701"),
        ]:
            with self.subTest(field=field, value=value):
                broken = self.scores.copy()
                broken[target] = {**broken[target], field: value}
                with self.assertRaises(ValueError):
                    validate(
                        broken, self.tables["trials.csv"], self.tables["digests.csv"]
                    )

    def test_metadata(self):
        for name, field, value in [
            ("trials", "condition", "white10"),
            ("trials", "gate", "2"),
            ("trials", "masker", ""),
            ("digests", "packet_sha256", "wrong"),
            ("digests", "source", "6E"),
        ]:
            with self.subTest(field=field):
                broken = self.tables[name + ".csv"].copy()
                broken[0] = {**broken[0], field: value}
                with self.assertRaises(ValueError):
                    validate(
                        self.scores,
                        broken if name == "trials" else self.tables["trials.csv"],
                        broken if name == "digests" else self.tables["digests.csv"],
                    )

    def test_missing_duplicate_and_mismatched_pair(self):
        for rows in (self.scores[:-1], self.scores + self.scores[:1]):
            with self.assertRaises(ValueError):
                validate(rows, self.tables["trials.csv"], self.tables["digests.csv"])
        rows = [
            r
            for r in self.scores
            if not (
                r["study"] == "6D"
                and r["subject"] == "0"
                and r["method"] == "R4"
                and r["group"] == "original"
            )
        ]
        with self.assertRaises(ValueError):
            estimate(
                rows,
                next(s for s in self.specs if s["study"] == "6D" and "direction" in s),
            )

    def test_sweep(self):
        tables = summarize(self.tables)
        self.assertEqual(len(tables["pass_summary.csv"]), 56)
        p = tables["pass_comparisons.csv"]
        self.assertEqual(len(p), 20)
        self.assertAlmostEqual(min(r["p"] for r in p), 0.13708877563476562)
        self.assertTrue(all(r["holm_p"] == 1 for r in p))
        rows = [
            r
            for r in tables["replay.csv"]
            if r["group"] in ("challenge", "original") and r["metric"] == "vosk"
        ]
        self.assertEqual(
            [
                sum(r[k] for r in rows)
                for k in ("outputs", "transcript_changes", "edit_count_changes")
            ],
            [360, 25, 16],
        )
        with self.assertRaises(ValueError):
            summarize({**self.tables, "passes.csv": self.tables["passes.csv"][1:]})

    def test_gate_and_packet_replays(self):
        for field in ("packet_sha256", "pcm_sha256"):
            bad = [dict(row) for row in self.tables["digests.csv"]]
            row = next(
                r
                for r in bad
                if r["study"] == "7"
                and r["method"] == "R4_gate"
                and r["group"] == "voice"
            )
            row[field] = "0" * 64
            with self.assertRaises(ValueError):
                validate(self.scores, self.tables["trials.csv"], bad)

    def test_unchanged_counts_do_not_imply_identical_text(self):
        changed = [r for r in self.tables["passes.csv"] if r["vosk_changed"] == "1"]
        self.assertEqual(len(changed), 25)
        broken = [dict(row) for row in self.tables["passes.csv"]]
        broken[0]["pcm_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            summarize({**self.tables, "passes.csv": broken})

    def test_scoring(self):
        self.assertEqual(
            tokens("Don't—IT’S a ２-part test."),
            ["dont", "its", "a", "2", "part", "test"],
        )
        self.assertEqual(word_counts("one two", ""), (2, 2))
        self.assertEqual(word_counts("one", "ONE two three"), (1, 2))
        self.assertEqual(word_counts("a b", "a c"), (2, 1))
        self.assertEqual(flip([0, 0, 0]), 1)
        self.assertEqual(flip([2, 1, 1]), 0.25)
