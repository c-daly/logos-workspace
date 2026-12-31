"""Counterexamples for the measurement procedure. No experiments run on import."""

import copy
import json
from pathlib import Path
import unittest

from audit import verify
from reader import decide
from score import analyze, grade
from stream import Buffer, RESERVE, SIZE, SLOT, TICKS, captures


class RetentionTests(unittest.TestCase):
    def test_streaming_bound_and_order(self) -> None:
        for policy in RESERVE[:-1]:
            rows = iter(captures(1234, 0, 0))
            anchors = [next(rows), next(rows)]
            buffer = Buffer(policy, {a.bearing: a.distance for a in anchors})
            for event in rows:
                buffer.push(event)
                self.assertLessEqual(sum(map(len, buffer.slots)), SIZE * SLOT.size)
            saved = [r.tick for r in buffer.drain()]
            self.assertEqual(len(saved), SIZE)
            self.assertEqual(saved, sorted(saved))
            self.assertFalse(buffer.slots)
            if policy == "recent":
                self.assertEqual(saved, list(TICKS)[-SIZE:])

    def test_attachments_and_order(self) -> None:
        events = [
            dict(body="A", life="body:A", tick=t, bearing=a, distance=d)
            for t, a, d in [
                (100, 20, 200),
                (101, 70, 800),
                (102, 20, 790),
                (103, 70, 810),
            ]
        ]
        self.assertEqual(decide("A", events[::-1], [102, 103]), ["revise", "maintain"])
        self.assertEqual(decide("B", events, [102]), ["unknown"])
        self.assertEqual(decide("A", events + [events[2]], [102]), ["unknown"])
        self.assertEqual(decide("A", events[1:], [102]), ["unknown"])
        self.assertEqual(decide("A", events, [104]), ["unknown"])

    def test_against_full_native_control(self) -> None:
        for folder, count in (("run-01", 80), ("run-02", 144)):
            with self.subTest(folder=folder):
                rows = verify(Path(__file__).parent / folder / "cases.jsonl")
                self.assertEqual(len(rows), count)
                for row in rows:
                    self.assertEqual(row["wrong"], 0)
                    self.assertEqual(row["unknown"], 0 if row["policy"] == "all" else 8)

    def test_recorded_matrix(self) -> None:
        cases = Path(__file__).parent / "run-01" / "cases.jsonl"
        grades, _ = analyze(cases)
        self.assertEqual(len(grades), 80)
        rows = [json.loads(line) for line in cases.read_text().splitlines()]
        source = next(r for r in rows if r["policy"] == "all" and r["swap"] is not None)
        # Preserve all IDs, sessions, times and the multiset of measurements.
        corrupted = copy.deepcopy(source)
        first = 102 + 2 * source["swap"]
        events = {e["tick"]: e for e in corrupted["evidence"]}
        a, b = events[first], events[first + 1]
        a["distance"], b["distance"] = b["distance"], a["distance"]
        with self.assertRaises(AssertionError):
            grade(corrupted)
        for field, bad in (("session", "new"), ("frame", "other"), ("event", "copy")):
            corrupted = copy.deepcopy(source)
            corrupted["evidence"][0][field] = bad
            with self.assertRaises(AssertionError):
                grade(corrupted)
        missing = copy.deepcopy(source)
        removed = missing["evidence"].pop()
        # A stale answer without its support must fail. A genuine missing
        # answer should abstain and still count against native recovery.
        with self.assertRaises(AssertionError):
            grade(missing)
        missing["decisions"] = decide(
            missing["peripheral"], missing["evidence"], [*TICKS, 114]
        )
        self.assertIn(removed["tick"], grade(missing)["missing_native"])


if __name__ == "__main__":
    unittest.main()
