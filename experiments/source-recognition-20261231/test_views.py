"""Controls for training exposure, hidden labels, wrong links and abstention."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import unittest

import numpy as np
from experiment import inputs, observed, prepared, run_reader
from orientation import report
from reader import compare, decide, fit
from reliefs import profiles, scene_batch
from score import grade, credit

HERE = Path(__file__).resolve().parent
ROOT = HERE / "run-01"


class Recognition(unittest.TestCase):
    def test_profile_split_and_distractors(self) -> None:
        practice, galleries = profiles()
        held = [q for _, queries in galleries for q in queries]
        self.assertEqual(len(set(practice + held)), 48 + 96)
        for start in (0, 4):
            self.assertTrue(
                {x[start : start + 4] for x in practice}.isdisjoint(
                    {x[start : start + 4] for x in held}
                )
            )
        self.assertEqual(len({tuple(sorted(p)) for p in practice + held}), 1)
        for gallery, queries in galleries:
            for p in queries:
                self.assertTrue(
                    any(
                        sum(a != b for a, b in zip(p, q, strict=True)) == 2
                        for q in gallery
                    )
                    or p not in gallery
                )
                if p in gallery:
                    self.assertEqual(sum(q[:4] == p[:4] for q in gallery), 2)
                    self.assertEqual(sum(q[4:] == p[4:] for q in gallery), 2)
                else:
                    self.assertIn(
                        4,
                        [
                            sum(a == b for a, b in zip(p[:4], q[:4], strict=True))
                            for q in gallery
                        ]
                        + [
                            sum(a == b for a, b in zip(p[4:], q[4:], strict=True))
                            for q in gallery
                        ],
                    )

    def test_stripped_reader_and_exact_replay(self) -> None:
        records = observed(ROOT)
        weights = json.loads((ROOT / "weights.json").read_text())
        for record in records[:2]:
            self.assertEqual(fit(**inputs(record)), weights[record["mount"]])
        committed = [
            json.loads(r) for r in (ROOT / "decisions.jsonl").read_text().splitlines()
        ]
        for record, plan in zip(records[2:], committed, strict=True):
            for task, saved in zip(
                prepared(record, weights), plan["queries"], strict=True
            ):
                self.assertEqual(set(task), {"query", "images", "model", "other"})
                self.assertEqual(len(task["images"]), 4)
                self.assertEqual(
                    decide(**task), dict(**saved, estimates=plan["estimates"])
                )

    def test_changing_metadata_and_lights_cannot_change_choices(self) -> None:
        row = observed(ROOT)[2]
        weights = json.loads((ROOT / "weights.json").read_text())
        original = prepared(row, weights)
        for series in row["events"].values():
            for event in series:
                event.update(session="foo", event="bar", capture=0, life="common")
                for sample in event["samples"].values():
                    sample["capture_time"] = 0
                if "illuminance" in event["samples"]:
                    event["samples"]["illuminance"]["value"] = [50]
        self.assertEqual(prepared(row, weights), original)
        self.assertEqual(
            run_reader(original), run_reader(list(reversed(original)))[::-1]
        )

    def test_indistinguishable_copies(self) -> None:
        model = json.loads((ROOT / "weights.json").read_text())
        row = observed(ROOT)[2]
        truth = scene_batch("a", 0)["truth"]
        i = next(j for j, m in enumerate(truth) if m is not None)
        task = prepared(row, model)[i]
        j = truth[i]
        task["images"][(j + 1) % 4] = task["images"][j]
        result = decide(**task)["decisions"]["paired"]
        self.assertEqual(set(result["compatible"]), {j, (j + 1) % 4})
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["pick"])

    def test_wrong_light_attachment_or_missing_evidence(self) -> None:
        target = dict(event="correct", lux=25)
        self.assertFalse(credit(dict(event="different", lux=25), target))
        self.assertFalse(credit(dict(event="correct", lux=90), target))
        self.assertFalse(credit(None, target))
        self.assertEqual(compare(None, np.zeros((4, 8)))["status"], "unavailable")
        self.assertEqual(compare([1] * 8, None)["status"], "unavailable")

    def test_preserve_failures(self) -> None:
        cases, summary = grade(ROOT)
        self.assertEqual(
            cases,
            [json.loads(r) for r in (ROOT / "grades.jsonl").read_text().splitlines()],
        )
        self.assertEqual(summary, json.loads((ROOT / "summary.json").read_text()))
        for arms in summary.values():
            self.assertEqual(arms["paired"]["matched"], 64)
            self.assertEqual(arms["paired"]["rejected_absent"], 32)
            self.assertEqual(arms["scrambled"]["matched"], 0)
            self.assertEqual(arms["swapped"]["wrong_link"], 2)
            for view in ("left", "right"):
                self.assertEqual(arms[view]["ambiguous_present"], 64)
                self.assertEqual(arms[view]["wrong_link"], 0)

    def test_orientation_control(self) -> None:
        self.assertEqual(report(ROOT), (HERE / "orientation.csv").read_text())
        with (HERE / "orientation.csv").open() as f:
            rows = list(csv.DictReader(f))
        for setup in ("a", "b"):
            cases = [r for r in rows if r["setup"] == setup]
            self.assertCountEqual(
                [r["decision"] for r in cases],
                ["hit"] * 62 + ["correct_absence"] * 32 + ["ambiguous"] * 2,
            )
            self.assertEqual(
                [
                    (r["gallery"], r["query"])
                    for r in cases
                    if r["decision"] == "ambiguous"
                ],
                [("6", "0"), ("6", "2")],
            )
