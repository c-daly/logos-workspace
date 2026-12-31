"""Regressions for hidden information, paired controls, and stored weights."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest
import torch
from torch.nn.functional import one_hot

from audit import compare, grade, records
from learner import TransitionReader, patterns
from native import memories
from policies import histories
from trial import readers
from worlds import generate

BASE = Path(__file__).parent


class Representation(unittest.TestCase):
    def test_histogram_matches_direct_comparison(self) -> None:
        x = torch.tensor([[[1, 0, 0], [1, 1, 1], [1, 0, 2], [0, 2, 0], [1, 0, 0]]])
        start = torch.tensor([1])
        counts = patterns(x, start, 3).expm1()
        for r in range(3):
            for state in range(3):
                index = (
                    4 * x[0, :, 0].eq(1) + 2 * x[0, :, 1].eq(r) + x[0, :, 2].eq(state)
                )
                torch.testing.assert_close(
                    counts[0, r, state], one_hot(index, 8).sum(0).float()
                )

    def test_role_permutation_is_a_supplied_advantage(self) -> None:
        # Even untrained weights have this symmetry. A binary complement
        # alone cannot establish that training learned the symmetry.
        x = torch.tensor([generate(4, i)["conditional"][0:-1] for i in range(10)])
        h = histories(x)[:, 0]
        start = torch.arange(10) % 4
        mapping = torch.tensor([1, 3, 0, 2])
        edited = h.clone()
        edited[:, :, 1] = mapping[h[:, :, 1]]
        plain = TransitionReader.load(BASE / "run-01/cold-371.json")
        old = plain.encode(h, start, 4)
        changed = plain.encode(edited, start, 4)
        torch.testing.assert_close(plain.value(old), plain.value(changed))
        torch.testing.assert_close(
            plain.predict(old, start), plain.predict(changed, mapping[start])
        )

    def test_no_past_no_preferred_symbol(self) -> None:
        model = TransitionReader.load(BASE / "run-01/model-371.json")
        h = torch.empty(7, 0, 3, dtype=torch.long)
        y = torch.arange(7) % 4
        z = model.encode(h, y, 4)
        probabilities = model.predict(z, y).softmax(-1)
        torch.testing.assert_close(probabilities, torch.full_like(probabilities, 0.25))

    def test_same_present_different_past(self) -> None:
        for i in range(100):
            sample = generate(2, i)
            self.assertEqual(sample["aligned"][:-1], sample["stale"][:-1])
            self.assertEqual(sample["contrary"][-1], sample["stale"][-1])
            for a, b in zip(sample["aligned"], sample["contrary"], strict=True):
                slot = 1 + a[-1]
                self.assertEqual(a[slot] + b[slot], 1)
                self.assertEqual(a[:slot] + a[slot + 1 :], b[:slot] + b[slot + 1 :])

    def test_misattached_outcome_is_rejected(self) -> None:
        row = records(BASE / "run-01", "native")["switch"]
        for field, new in (("links", []), ("episode", "other"), ("source", "left")):
            changed = deepcopy(row["events"])
            next(e for e in changed if e["seq"] == 3)[field] = new
            with self.assertRaises(AssertionError):
                memories(changed)
        changed = deepcopy(row["events"])
        a, b = sorted(changed, key=lambda e: e["seq"])[2:6:3]
        a["links"], b["links"] = b["links"], a["links"]
        with self.assertRaises(AssertionError):
            memories(changed)

    def test_grade_rejects_an_unselected_read(self) -> None:
        root = BASE / "run-01"
        plans, attempts, reports, truth = [
            records(root, k)["aligned"]
            for k in ("choices", "predictions", "readings", "truth")
        ]
        attempts["arms"]["first"]["read"][0] ^= 1
        with self.assertRaises(AssertionError):
            compare(plans["arms"], attempts["arms"], truth, reports, 2)


class Recorded(unittest.TestCase):
    def test_all_artifacts(self) -> None:
        for name in ("run-01", "run-02", "run-03"):
            root = BASE / name
            self.assertEqual(grade(root), (root / "summary.csv").read_text())
            if (root / "native.jsonl").exists():
                history = records(root, "history")
                picks = records(root, "choices")
                results = records(root, "predictions")
                for label, sample in records(root, "native").items():
                    self.assertEqual(
                        memories(sample["events"]), history[label]["past"][0]
                    )
                    for key, answer in sample["results"].items():
                        self.assertEqual(
                            answer["pick"], picks[label]["arms"][key]["pick"][0]
                        )
                        for field in ("read", "forecast"):
                            self.assertEqual(
                                answer[field], results[label]["arms"][key][field][0]
                            )

    @torch.no_grad()
    def test_replay_every_checkpoint(self) -> None:
        torch.set_num_threads(2)
        for name in ("run-01", "run-02", "run-03"):
            root = BASE / name
            policies = readers(root)
            choices = records(root, "choices")
            readings = records(root, "readings")
            predictions = records(root, "predictions")
            for label, row in records(root, "history").items():
                pair = histories(torch.tensor(row["past"]))
                start = torch.tensor(row["start"])
                indices = torch.arange(len(start))
                k = row["size"]
                self.assertEqual(set(policies), set(choices[label]["arms"]))
                for key, policy in policies.items():
                    with self.subTest(run=name, case=label, arm=key):
                        chosen, value = policy.choose(pair, start, k)
                        stored = choices[label]["arms"][key]
                        self.assertEqual(chosen.tolist(), stored["pick"])
                        torch.testing.assert_close(
                            value, torch.tensor(stored["values"])
                        )
                        reports = torch.tensor(readings[label]["reports"])[
                            indices, chosen
                        ]
                        answer = policy.predict(
                            pair[indices, chosen], start, reports, k
                        )
                        self.assertEqual(
                            answer.tolist(), predictions[label]["arms"][key]["forecast"]
                        )

    def test_exact_training_prefix(self) -> None:
        for file in (BASE / "run-02").glob("curve-*.jsonl"):
            self.assertTrue(
                (BASE / "run-03" / file.name).read_bytes().startswith(file.read_bytes())
            )


if __name__ == "__main__":
    unittest.main()
