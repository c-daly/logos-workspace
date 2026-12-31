"""Protocol boundaries and counterexamples against the retained histories."""

from copy import deepcopy
from pathlib import Path
import unittest

from task import BODIES, CONTEXTS, choose, requests
from verify import grade, index, lines, load, verify

HERE = Path(__file__).resolve().parent
SHORT = HERE / "run-01"
LONG = HERE / "run-02"


class Attention(unittest.TestCase):
    def test_all_saved_results(self) -> None:
        for folder in (SHORT, LONG):
            results, report = verify(folder)
            self.assertEqual(len(results), 48)
            self.assertEqual(results, lines(folder / "grades.jsonl"))
            self.assertEqual(report, load(folder / "summary.json"))
            for arm in ("trained", "both"):
                self.assertEqual(report["timing"][arm]["lost"], 0)

    def test_matching_exposure_before_extension(self) -> None:
        self.assertEqual(
            load(SHORT / "practice.json"), load(LONG / "practice.json")[:16]
        )
        for arm in ("trained", "reversed"):
            short = load(SHORT / (arm + ".json"))
            long = load(LONG / (arm + ".json"))
            for left, right in zip(short["steps"], long["steps"][:16], strict=True):
                for key in ("cue", "i", "used", "reply", "feedback"):
                    self.assertEqual(left[key], right[key])
            self.assertEqual(short["restored"]["weights"], long["rounds"][4]["weights"])

    def test_critic_can_correct_before_action_value_recovers(self) -> None:
        rounds = load(LONG / "trained.json")["rounds"]
        self.assertEqual(rounds[1]["advice"], {"00": -10, "01": 1, "10": 1, "11": -10})
        self.assertEqual([r["weights"]["10"] for r in rounds], [0, *range(-10, 2)])
        offer = list(zip(BODIES, ("10", "00"), strict=True))
        self.assertEqual(choose(rounds[11]["weights"], offer), [])
        self.assertEqual(choose(rounds[12]["weights"], offer), [BODIES[0]])

    def test_unseen_transition_has_no_positive_credit(self) -> None:
        scores = load(SHORT / "frozen.json")
        for code in ("01", "10"):
            self.assertEqual(scores["omit_" + code][code], 0)
        self.assertEqual(scores["current"], dict.fromkeys(CONTEXTS, 0))

    def test_identical_previews_can_require_opposite_reads(self) -> None:
        plans = lines(LONG / "choices.jsonl")
        histories = lines(LONG / "observations.jsonl")
        for i in range(0, len(plans), 3):
            self.assertEqual(plans[i], plans[i + 1])
            self.assertEqual(plans[i], plans[i + 2])
            base, left, right = [requests(h["feeds"]) for h in histories[i : i + 3]]
            conflicts = 0
            for normal, a, b in zip(base, left, right, strict=True):
                self.assertFalse(a.keys() & b.keys())
                self.assertEqual(normal, a | b)
                conflicts += int(bool(a and b))
            self.assertGreater(conflicts, 0)

    def test_wrong_provenance_cannot_answer(self) -> None:
        record = lines(LONG / "observations.jsonl")[0]
        choices = lines(LONG / "choices.jsonl")[0]["decisions"]
        for key, value in (
            ("event", "foreign"),
            ("session", "foreign"),
            ("tick", -1),
            ("body", "foreign"),
            ("bearing", 90),
            ("distance", 9999),
        ):
            altered = deepcopy(record)
            altered["trained"]["events"][0][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                index(altered, choices, "trained")
        evidence = index(record, choices, "trained")
        questions = requests(record["feeds"])
        before = grade(questions, choices, "trained", evidence)["metrics"]["answered"]
        self.assertGreater(before, 0)
        for item in evidence.values():
            item["distance"] += 1
        self.assertEqual(
            grade(questions, choices, "trained", evidence)["metrics"]["answered"], 0
        )
        self.assertEqual(
            grade(questions, choices, "trained", {})["metrics"]["answered"], 0
        )

    def test_primary_comparison_keeps_the_short_run_failure(self) -> None:
        short = load(SHORT / "summary.json")["worlds"]["ordinary"]
        long = load(LONG / "summary.json")["worlds"]["ordinary"]
        self.assertLess(short["trained"]["answered"], short["skala"]["answered"])
        self.assertLess(long["round_4"]["answered"], long["skala"]["answered"])
        self.assertEqual(long["trained"]["answered"], long["trained"]["ceiling"])
        self.assertEqual(long["trained"]["sole_ok"], long["trained"]["sole"])
        self.assertEqual(long["reversed"]["answered"], 0)
        for alternative in ("lookup", "transition", "critic_1", "critic_4"):
            for key in ("answered", "wasted", "sole_ok", "reads"):
                self.assertEqual(long["trained"][key], long[alternative][key])
