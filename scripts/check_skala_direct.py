"""Observe the private simulator, then check motion and Sophia's recovered records."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any
from urllib.request import urlopen

Record = dict[str, Any]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def observe() -> None:
    """Run only in the simulator. Sample Gazebo world pose independently of odometry."""
    started = False
    while True:
        with urlopen("http://127.0.0.1:18768/api/gym/state", timeout=3) as response:
            state = json.load(response)
        started |= state["running"]
        if started:
            print(
                json.dumps(
                    {key: state[key] for key in ("time", "mode", "last_sequence", "observer_pose")},
                    allow_nan=False,
                ),
                flush=True,
            )
            if state["mode"] == "stopped":
                return
        # Sample near the pose publication rate during braking. The interval
        # between a stationary reading and the next camera command can be short.
        time.sleep(0.04 if state["last_sequence"] == 5 else 0.08)


def path_summary(samples: list[Record], brake_time: float) -> Record:
    require(bool(samples) and samples[-1]["mode"] == "stopped", "missing final stop")
    require(samples[-1]["last_sequence"] == 6, "missing final command")
    for a, b in zip(samples, samples[1:]):
        require(0 <= b["time"] - a["time"] < 0.5, "gap or rewind in world trajectory")
        require(a["last_sequence"] <= b["last_sequence"], "sequence rewound")
    # Track odometry can look perfect while the chassis is against a wall.
    # Check overlapping windows through the last rolling sample before braking.
    moving = [s for s in samples if 1 <= s["last_sequence"] <= 4]
    speeds = []
    for a, b in zip(moving, moving[3:]):
        if a["time"] - moving[0]["time"] < 0.2:  # initial acceleration
            continue
        dt = b["time"] - a["time"]
        require(0 < dt <= 0.6, "missing world feedback during motion")
        p, q = a["observer_pose"], b["observer_pose"]
        speed = math.hypot(q["x"] - p["x"], q["y"] - p["y"]) / dt
        require(speed > 0.01, f"chassis stopped before braking at {b['time']:.3f}s")
        speeds.append(speed)
    require(bool(speeds), "not enough samples to verify sustained travel")
    # The brake command can have a real deceleration interval. Once the next
    # body observation reports rest, verify travel has ceased independently
    # before the next command and across the camera handoff.
    stationary = [s for s in samples if s["last_sequence"] >= 5 and s["time"] >= brake_time]
    brake = [s for s in stationary if s["last_sequence"] == 5]
    require(
        len(brake) >= 2 and brake[-1]["time"] > brake[0]["time"],
        "insufficient world samples between observed brake and recenter",
    )
    for a, b in zip(stationary, stationary[1:]):
        dt = b["time"] - a["time"]
        p, q = a["observer_pose"], b["observer_pose"]
        require(
            math.hypot(q["x"] - p["x"], q["y"] - p["y"]) <= 0.005 * dt + 1e-6
            and abs(math.remainder(q["heading"] - p["heading"], math.tau)) <= 0.01 * dt + 1e-6,
            f"world motion after brake at {b['time']:.3f}s",
        )
    segments = []
    for index in range(7):
        poses = [s["observer_pose"] for s in samples if s["last_sequence"] == index]
        require(len(poses) >= 2 and all(poses), f"insufficient world samples at {index}")
        first, last = poses[0], poses[-1]
        travel = math.hypot(last["x"] - first["x"], last["y"] - first["y"])
        yaw = math.remainder(last["heading"] - first["heading"], math.tau)
        if 1 <= index <= 4:
            require(travel > 0.005, f"no appreciable movement during step {index}")
        if index in (0, 6):
            require(travel < 0.005 and abs(yaw) < 0.01, "unexpected motion at rest")
        if index in (1, 4):
            require((1 if index == 1 else -1) * yaw > 0.01, "incorrect world turn")
        if index in (2, 3):
            require(abs(yaw) < 0.05, "world heading changed during straight travel")
        segments.append(
            {"step": index, "samples": len(poses), "displacement_m": travel, "yaw_rad": yaw}
        )
    return {
        "world_segments": segments,
        "minimum_rolling_speed_m_s": min(speeds),
        "stationary_brake_samples": len(brake),
    }


def records(directory: Path, name: str) -> list[Record]:
    return [
        json.loads(line)
        for line in (directory / (name + ".jsonl")).read_text().splitlines()
        if line.startswith('{"kind":')
    ]


def check(directory: Path) -> Record:
    isolation = json.loads((directory / "operator-isolation.json").read_text())
    require(
        isolation["operator_loopback_ready"] and not isolation["operator_on_body_network"],
        "operator isolation failed",
    )
    original = records(directory, "sophia")
    restored = records(directory, "restore")

    def values(rows: list[Record], kind: str) -> list[Any]:
        return [r["value"] for r in rows if r["kind"] == kind]

    (first,) = values(original, "interface")
    (second,) = values(restored, "interface")
    require(first["entity_id"] != second["entity_id"], "reused body session")
    require(
        values(original, "closed") == values(restored, "closed")
        and len(values(original, "closed")) == 1,
        "life mismatch or missing close",
    )
    for name, count in (("sophia", 6), ("restore", 0)):
        stop = json.loads((directory / (name + "-stop.json")).read_text())
        require(
            stop["ready"]
            and stop["mode"] == "stopped"
            and not stop["running"]
            and stop["last_sequence"] == count,
            f"{name} sent extra commands or did not stop",
        )
    actions = values(original, "interval")
    follow_up = values(original, "next_observation")
    require(len(actions) == len(follow_up) == 6, "incomplete setpoint sequence")
    require(len({a["event_id"] for a in actions}) == 6, "repeated event")
    require(values(restored, "restored_interval") == actions, "changed or missing retained result")
    require(not values(restored, "interval"), "movement on recovery")

    (initial,) = values(original, "initial_observation")
    last_time = initial["capture_time"]
    targets = initial["observation"]
    require(
        targets["track_target"] == [0, 0] and max(map(abs, targets["body_velocity"])) < 0.01,
        "did not start at rest",
    )
    expected = [
        {"left_track", "right_track"},
        {"right_track"},
        {"camera_pan", "camera_tilt"},
        {"left_track"},
        {"left_track", "right_track"},
        {"camera_pan", "camera_tilt"},
    ]
    steps = []
    for i, (action, later, axes) in enumerate(zip(actions, follow_up, expected), 1):
        command, feedback = action["command"], action["feedback"]
        require(
            action["status"] == "observed" and action["effect"] is None,
            f"step {i} lacks a live observation",
        )
        require(set(command) == axes, f"unexpected update at step {i}")
        before = feedback["before"]
        for capture in (before, feedback, later):
            require(last_time < capture["capture_time"] <= capture["body_time"], "stale capture")
            last_time = capture["capture_time"]
            require(
                set(capture["observation"])
                == {
                    "range_scan",
                    "body_velocity",
                    "camera_position",
                    "track_target",
                    "camera_target",
                },
                "sensor mismatch",
            )
        sample = later["observation"]
        for field, keys in (
            ("track_target", ("left_track", "right_track")),
            ("camera_target", ("camera_pan", "camera_tilt")),
        ):
            previous = targets[field]
            require(before["observation"][field] == previous, f"lost held target before {i}")
            next_pair = [command[k][0] if k in command else x for k, x in zip(keys, previous)]
            require(
                feedback["observation"][field] == sample[field] == next_pair,
                f"incorrect partial update at step {i}",
            )
        targets = sample
        speed, yaw = sample["body_velocity"]
        if 2 <= i <= 5:
            require(before["observation"]["body_velocity"][0] > 0.01, f"braked before step {i}")
        if i <= 4:
            require(speed > 0.01 and feedback["settled"] is False, f"missing drive at step {i}")
        else:
            require(
                abs(speed) < 0.005 and abs(yaw) < 0.01 and sample["track_target"] == [0, 0],
                "did not brake",
            )
        if i in (1, 4):
            require((1 if i == 1 else -1) * yaw > 0.04, "incorrect measured turn")
        if i in (2, 3):
            require(abs(yaw) < 0.02, "did not straighten")
        pan, tilt = sample["camera_position"]
        if i == 3:
            origin = before["observation"]["camera_position"]
            require(max(map(abs, origin)) < 0.02, "camera was already aimed")
        if 3 <= i <= 5:
            require(
                pan > 0.1
                and tilt < -0.05
                and math.dist(sample["camera_target"], sample["camera_position"]) < 0.02,
                "camera did not move or hold",
            )
        if i == 6:
            require(abs(pan) < 0.02 and abs(tilt) < 0.02, "camera did not recenter")
        steps.append(
            {
                "step": i,
                "command": command,
                "before": before["observation"]["body_velocity"],
                "immediate": feedback["observation"]["body_velocity"],
                "later": [speed, yaw],
                "camera_rad": [pan, tilt],
            }
        )
    trajectory = [json.loads(s) for s in (directory / "trajectory.jsonl").read_text().splitlines()]
    return {
        "restored": len(actions),
        "steps": steps,
        **path_summary(trajectory, follow_up[4]["body_time"]),
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--observe"]:
        observe()
    else:
        print(json.dumps(check(Path(sys.argv[1])), indent=2, allow_nan=False))
