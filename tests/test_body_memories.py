"""Check reconstructed values and attribution independently of the reader."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qualify_body_memories as check

EVIDENCE = Path(__file__).resolve().parents[1] / "experiments/body-memories-20261231"


class BodyMemoryChecks(unittest.TestCase):
    def setUp(self) -> None:
        runs = sorted(EVIDENCE.glob("*/verification.json"))
        self.assertTrue(runs, "missing completed body qualification")
        self.folder = runs[-1].parent

    def test_stationary_and_restored(self) -> None:
        with patch.object(check, "report") as report:
            check.verify(self.folder)
            self.assertEqual(report.call_args.args, ("verified",))

    def test_same_event_ids_cannot_hide_a_changed_measurement(self) -> None:
        # Alter one retained value after restart. Names, event IDs, shapes and
        # status are intact. A reader that checks only IDs would still pass.
        read_text = Path.read_text

        def change(path: Path) -> str:
            text = read_text(path)
            if path.name != "restored.jsonl":
                return text
            rows = [json.loads(line) for line in text.splitlines()]
            restored = next(r for r in rows if r["stage"] == "all")
            sources = restored["sources"]
            pixel = sources[check.MIRA]["events"][0]["content"]["samples"][
                "camera_rgb"
            ]["value"][0][0]
            pixel[0] ^= 1
            return "\n".join(json.dumps(r) for r in rows)

        with patch.object(Path, "read_text", change), self.assertRaises(AssertionError):
            check.verify(self.folder)

    def test_no_match_cannot_cover_an_offline_source(self) -> None:
        read_text = Path.read_text

        def change(path: Path) -> str:
            text = read_text(path)
            if path.name != "restored.jsonl":
                return text
            rows = [json.loads(line) for line in text.splitlines()]
            partial = next(r for r in rows if r["stage"] == "partial")
            partial["sources"][check.MIRA]["status"] = "no_match"
            return "\n".join(json.dumps(r) for r in rows)

        with patch.object(Path, "read_text", change), self.assertRaises(AssertionError):
            check.verify(self.folder)
