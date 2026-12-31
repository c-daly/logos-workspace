"""Regressions for evidence boundaries, commitments and paired comparisons."""

from __future__ import annotations

import json
from pathlib import Path
import unittest
import torch

from scenes import BASE, N, POINTS, layout
from temporal import symbols, Temporal
from evaluate import choices, forecasts
from score import grade, measure, rows
from recalled import SUBSET, decide, memories
from variants import Filtered

ROOT = Path(__file__).parent / "run-01"


class Structure(unittest.TestCase):
    def test_two_questions_share_history_and_focal_reading(self) -> None:
        for seed in range(BASE, BASE + N):
            original = layout("common", seed)
            for count in POINTS:
                scene = layout(f"local_{count}", seed)
                slot = 1 + scene["slot"]
                a, b = scene["probes"]
                self.assertNotEqual(a[0], b[0])
                self.assertEqual(a[slot], b[slot])
                self.assertNotEqual(a[3], b[3])
                self.assertEqual(b, original["probes"][1])
                different = [
                    i
                    for i, (x, y) in enumerate(
                        zip(original["history"], scene["history"], strict=True)
                    )
                    if x != y
                ]
                relevant = [i for i, x in enumerate(scene["history"]) if x[0] == a[0]]
                self.assertEqual(different, relevant[len(relevant) - count :])
                self.assertEqual(len(relevant), 24)

    def test_continuous_replay(self) -> None:
        for seed in range(BASE, BASE + N):
            scene = layout("chain", seed)
            history = scene["history"]
            self.assertEqual(
                [r[-1] for r in history],
                [r[0] for r in history[1:]] + [scene["probes"][0][0]],
            )

    def test_comparisons_and_control_filter(self) -> None:
        history = torch.tensor([[[1, 0, 1], [0, 0, 0], [1, 1, 1]]])
        seq = symbols(history, torch.tensor([1]), 2)
        self.assertEqual(seq[0, 0, 1].tolist(), [7, 2, 5])
        with self.assertRaises(AssertionError):
            Filtered("old").transform(history, torch.tensor([1]))

    def test_no_grade_with_an_unselected_report(self) -> None:
        h, c, o, f, t = [
            rows(ROOT, key)["local_8/0"]
            for key in ("past", "choices", "offers", "forecasts", "truth")
        ]
        f["arms"]["temporal-811"]["signal"][0] ^= 1
        with self.assertRaises(AssertionError):
            grade(h, c, o, f, t)

    def test_same_evidence_renamed(self) -> None:
        h = torch.tensor([r[:2] + r[3:] for r in layout("four", BASE)["history"]])[None]
        r = h.clone()
        r[:, :, 1] = (r[:, :, 1] + 1) % 4
        r[:, :, 2] = (r[:, :, 2] + 2) % 4
        reader = Temporal.load(ROOT / "temporal-811.json")
        left = reader.encode(h, torch.tensor([0]), 4)
        right = reader.encode(r, torch.tensor([0]), 4)
        torch.testing.assert_close(reader.value(left), reader.value(right))
        torch.testing.assert_close(
            reader.predict(left, torch.tensor([2])).roll(2, 1),
            reader.predict(right, torch.tensor([3])),
        )


class Saved(unittest.TestCase):
    def test_grades(self) -> None:
        for key, report in zip(("scores", "differences"), measure(ROOT), strict=True):
            self.assertEqual((ROOT / (key + ".csv")).read_text(), report)

    def test_replay(self) -> None:
        torch.set_num_threads(2)
        d = {
            name: rows(ROOT, name)
            for name in ("past", "choices", "offers", "forecasts")
        }
        for label, past in d["past"].items():
            plan = choices(past, ROOT)
            self.assertEqual(plan, d["choices"][label])
            self.assertEqual(
                forecasts(past, plan, d["offers"][label], ROOT), d["forecasts"][label]
            )

    def test_native_replay(self) -> None:
        d = {
            name: rows(ROOT, name)
            for name in ("past", "offers", "choices", "forecasts")
        }
        cases = [
            json.loads(line)
            for line in (ROOT / "native.jsonl").read_text().splitlines()
        ]
        self.assertEqual([c["group"] for c in cases], list(SUBSET))
        for case in cases:
            recovered = memories(case["events"])
            self.assertEqual(len(recovered), 48)
            for label, models in case["results"].items():
                past = d["past"][label]
                self.assertEqual(past["history"][0], recovered)
                self.assertEqual(set(models), {"temporal-811", "temporal-812"})
                for name, saved in models.items():
                    model = Temporal.load(ROOT / (name + ".json"))
                    self.assertEqual(
                        decide(
                            model,
                            recovered,
                            past["start"][0],
                            past["size"],
                            d["offers"][label]["offers"][0],
                        ),
                        saved,
                    )
                    self.assertEqual(
                        saved["pick"], d["choices"][label]["arms"][name]["pick"][0]
                    )
                    self.assertEqual(
                        saved["forecast"],
                        d["forecasts"][label]["arms"][name]["forecast"][0],
                    )
            broken = case["events"]
            next(e for e in broken if e["seq"] == 6)["links"] = next(
                e for e in broken if e["seq"] == 3
            )["links"]
            with self.assertRaises(AssertionError):
                memories(broken)
