"""Check reconstructed values and attribution independently of the reader."""

from collections.abc import Callable
import json
from pathlib import Path
import sys
from typing import Any
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qualify_body_memories as check

EVIDENCE = Path(__file__).resolve().parents[1] / "experiments/body-memories-20261231"


class BodyMemoryChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = sorted(path.parent for path in EVIDENCE.glob("*/verification.json"))
        self.assertTrue(self.runs, "missing completed body qualification")
        self.folder = self.runs[-1]

    def test_stationary_and_restored(self) -> None:
        for run in self.runs:
            with self.subTest(run=run.name), patch.object(check, "report") as report:
                check.verify(run)
                self.assertEqual(report.call_args.args, ("verified",))

    def _reject_mutation(
        self, mutate: Callable[[dict[str, Any]], None], *, restored_only: bool = False
    ) -> None:
        """Modify copies of the records, preserving the original run artifacts."""
        read_text = Path.read_text

        def change(path: Path) -> str:
            text = read_text(path)
            if path.suffix != ".jsonl" or (restored_only and path.stem != "restored"):
                return text
            rows = [json.loads(line) for line in text.splitlines()]
            for row in rows:
                mutate(row)
            return "\n".join(json.dumps(r) for r in rows)

        with patch.object(Path, "read_text", change), patch.object(check, "report"):
            with self.assertRaises(AssertionError):
                check.verify(self.folder)

    def test_consistently_wrong_sensor_metadata_cannot_pass(self) -> None:
        # Change the admission and every recall together. Only the original
        # capture still contains the correct sensor description and timestamp.
        for field, wrong in (
            ("dtype", "float32"),
            ("shape", [32, 24, 3]),
            ("units", "BGR8"),
            ("capture_time", -1),
            ("rate_hz", 20),
            ("source_shape", [1, 1, 3]),
            ("representation", "full_frame"),
        ):
            with self.subTest(field=field):

                def change(row: dict[str, Any]) -> None:
                    events = (
                        row.get("sources", {}).get(check.MIRA, {}).get("events", [])
                    )
                    if row["stage"] == "admitted":
                        events = [row["event"]]
                    for event in events:
                        if event["content"]["body_id"] == check.MIRA:
                            event["content"]["samples"]["camera_rgb"][field] = wrong

                self._reject_mutation(change)

    def test_sensor_specific_timestamp_overrides_frame_timestamp(self) -> None:
        def change(row: dict[str, Any]) -> None:
            if row["stage"] == "capture" and row["manifest"]["body_id"] == check.MIRA:
                raw = row["raw"]
                raw["sensor_times"] = {"camera_rgb": raw["capture_time"] - 0.1}

        self._reject_mutation(change)

    def test_reconnect_requires_a_supported_result(self) -> None:
        def change(row: dict[str, Any]) -> None:
            if row["stage"] == "reconnected":
                row["sources"][check.SKALA]["status"] = "failed"

        self._reject_mutation(change)

    def test_reconnect_requires_only_the_requested_source(self) -> None:
        def change(row: dict[str, Any]) -> None:
            if row["stage"] == "reconnected":
                row["sources"][check.EMPTY] = {"status": "no_match", "events": []}

        self._reject_mutation(change)

    def test_same_event_ids_cannot_hide_a_changed_measurement(self) -> None:
        # Alter one retained value after restart. Names, event IDs, shapes and
        # status are intact. A reader that checks only IDs would still pass.
        def change(row: dict[str, Any]) -> None:
            if row["stage"] == "all":
                event = row["sources"][check.MIRA]["events"][0]
                pixel = event["content"]["samples"]["camera_rgb"]["value"][0][0]
                pixel[0] ^= 1

        self._reject_mutation(change, restored_only=True)

    def test_no_match_cannot_cover_an_offline_source(self) -> None:
        def change(row: dict[str, Any]) -> None:
            if row["stage"] == "partial":
                row["sources"][check.MIRA]["status"] = "no_match"

        self._reject_mutation(change, restored_only=True)
