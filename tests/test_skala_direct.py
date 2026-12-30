"""Replay the measured controls runs without Docker or a body connection."""

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_skala_direct as direct

EVIDENCE = Path(__file__).resolve().parents[1] / "experiments/skala-direct-controls-20261230"


class DirectChecks(unittest.TestCase):
    def test_open_floor_and_exact_recovery(self) -> None:
        for run in ("open", "review", "brake"):
            with self.subTest(run=run):
                result = direct.check(EVIDENCE / run)
                self.assertEqual(result["restored"], 6)
                self.assertGreater(result["minimum_rolling_speed_m_s"], 0.01)
                self.assertGreaterEqual(result["stationary_brake_samples"], 2)

    def test_tracks_can_turn_while_the_body_is_stuck(self) -> None:
        # This trial passed an earlier check of overall displacement and yaw.
        # It reported 0.065 m/s on the tracks right before braking at the wall.
        with self.assertRaisesRegex(RuntimeError, "chassis stopped before braking"):
            direct.check(EVIDENCE / "doorway")

    def test_reported_brake_cannot_wait_for_camera_recenter(self) -> None:
        # Keep the entire Sophia trace intact, including measured zero speed.
        # Simulate a chassis that keeps rolling until the next head command.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "late-stop"
            shutil.copytree(EVIDENCE / "open", folder)
            path = folder / "trajectory.jsonl"
            samples = [json.loads(line) for line in path.read_text().splitlines()]
            start = next(s["time"] for s in samples if s["last_sequence"] == 5)
            end = next(s["time"] for s in samples if s["last_sequence"] == 6)
            for s in samples:
                if s["last_sequence"] >= 5:
                    s["observer_pose"]["x"] += 0.065 * (min(s["time"], end) - start)
            path.write_text("".join(json.dumps(s) + "\n" for s in samples))
            with self.assertRaisesRegex(RuntimeError, "world motion after brake"):
                direct.check(folder)

    def test_recovery_must_match_feedback_as_well_as_event_ids(self) -> None:
        folder = EVIDENCE / "open"
        original = direct.records(folder, "sophia")
        recovered = direct.records(folder, "restore")
        first = next(r for r in recovered if r["kind"] == "restored_interval")
        first["value"]["feedback"]["observation"]["body_velocity"] = [0, 0]
        with patch.object(direct, "records", side_effect=[original, recovered]):
            with self.assertRaisesRegex(RuntimeError, "changed or missing retained result"):
                direct.check(folder)

    def test_must_observe_rest_before_recenter(self) -> None:
        path = EVIDENCE / "open/trajectory.jsonl"
        samples = [json.loads(line) for line in path.read_text().splitlines()]
        last_brake = max(s["time"] for s in samples if s["last_sequence"] == 5)
        with self.assertRaisesRegex(RuntimeError, "insufficient world samples"):
            direct.path_summary(samples, last_brake)

    def test_target_alone_cannot_prove_camera_movement(self) -> None:
        folder = EVIDENCE / "open"
        original = direct.records(folder, "sophia")
        later = [r["value"] for r in original if r["kind"] == "next_observation"]
        later[2]["observation"]["camera_position"] = [0, 0]
        with patch.object(
            direct, "records", side_effect=[original, direct.records(folder, "restore")]
        ):
            with self.assertRaisesRegex(RuntimeError, "camera did not move"):
                direct.check(folder)


if __name__ == "__main__":
    unittest.main()
