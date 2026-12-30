"""Replay the two measured controls runs without Docker or a body connection."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_skala_direct as direct

EVIDENCE = Path(__file__).resolve().parents[1] / "experiments/skala-direct-controls-20261230"


class DirectChecks(unittest.TestCase):
    def test_open_floor_and_exact_recovery(self) -> None:
        for run in ("open", "review"):
            with self.subTest(run=run):
                result = direct.check(EVIDENCE / run)
                self.assertEqual(result["restored"], 6)
                self.assertGreater(result["minimum_rolling_speed_m_s"], 0.01)

    def test_tracks_can_turn_while_the_body_is_stuck(self) -> None:
        # This trial passed an earlier check of overall displacement and yaw.
        # It reported 0.065 m/s on the tracks right before braking at the wall.
        with self.assertRaisesRegex(RuntimeError, "chassis stopped before braking"):
            direct.check(EVIDENCE / "doorway")

    def test_recovery_must_match_feedback_as_well_as_event_ids(self) -> None:
        folder = EVIDENCE / "open"
        original = direct.records(folder, "sophia")
        recovered = direct.records(folder, "restore")
        first = next(r for r in recovered if r["kind"] == "restored_interval")
        first["value"]["feedback"]["observation"]["body_velocity"] = [0, 0]
        with patch.object(direct, "records", side_effect=[original, recovered]):
            with self.assertRaisesRegex(RuntimeError, "changed or missing retained result"):
                direct.check(folder)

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
