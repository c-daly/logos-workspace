"""Operate only the private Gazebo fixture created by qualify-skala-body-loop.sh."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import math
import re
import subprocess
import sys
import time
from typing import Any

Record = dict[str, Any]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def record(phase: str, state: Record, **values: Any) -> None:
    fields = ("time", "scan_time", "running", "mode", "last_sequence", "observer_pose")
    print(json.dumps({"phase": phase, **{k: state[k] for k in fields}, **values}))


def distance(first: Record, second: Record) -> float:
    a, b = first["observer_pose"], second["observer_pose"]
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def stopped(state: Record) -> bool:
    return state["mode"] == "stopped" and not state["running"]


class Operator:
    """Use the simulator's loopback gym API and its private Gazebo partition."""

    def __init__(self, simulator: str) -> None:
        self.simulator = simulator

    def gym(self, route: str = "state", data: Record | None = None) -> Record:
        args = ["docker", "exec", "-i", self.simulator, "curl", "-fsS", "--max-time", "12"]
        if data is not None:
            args.extend(["-H", "Content-Type: application/json", "--data-binary", "@-"])
        args.append("http://127.0.0.1:18768/api/gym/" + route)
        # Pass the temporary operator lease via stdin, never via argv or the evidence.
        raw = subprocess.check_output(
            args, input=json.dumps(data) if data is not None else "", text=True, timeout=15
        )
        return json.loads(raw)

    def wait(self, predicate: Callable[[Record], bool]) -> Record:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = self.gym()
            if predicate(state):
                return state
            time.sleep(0.1)
        record("timeout", state)
        raise TimeoutError("simulator did not reach the required state")

    def world(self, request: str) -> None:
        result = subprocess.check_output(
            [
                "docker",
                "exec",
                self.simulator,
                "/ros_entrypoint.sh",
                "env",
                "GZ_PARTITION=skala_waypoint_gym",
                "GZ_IP=127.0.0.1",
                "gz",
                "service",
                "-s",
                "/world/skala_lab/control",
                "--reqtype",
                "gz.msgs.WorldControl",
                "--reptype",
                "gz.msgs.Boolean",
                "--timeout",
                "3500",
                "--req",
                request,
            ],
            text=True,
            timeout=8,
        )
        require("data: true" in result, "Gazebo did not acknowledge " + request)

    def reset_pose(self) -> float:
        before = self.gym()
        lease = {"session": self.gym("start", {})["session"]}
        try:
            reset = self.gym("configure", dict(lease, reset=True))
        finally:
            self.gym("stop", lease)
        ready = self.wait(lambda s: stopped(s) and s["ready"])
        record("pose_reset", ready, reset_time=reset["time"])
        pose = ready["observer_pose"]
        require(distance(before, ready) > 0.01, "pose reset produced no displacement")
        require(reset["time"] >= before["time"], "pose reset rewound the clock")
        require(math.hypot(pose["x"], pose["y"]) < 0.035, "pose reset failed")
        return reset["time"]


@contextmanager
def probe(name: str) -> Iterator[subprocess.Popen[str]]:
    with subprocess.Popen(
        ["docker", "start", "-ai", name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            yield process
            trailing, _ = process.communicate(timeout=30)
            require(process.returncode == 0, "body probe failed")
            require('{"phase":' not in trailing, "unexpected extra body probe output")
        finally:
            if process.poll() is None:
                process.kill()  # The runner removes the private containers on exit.


def receive(process: subprocess.Popen[str], phase: str) -> Record:
    assert process.stdout is not None
    for line in process.stdout:
        if line.startswith('{"phase":'):
            print(line, end="")
            value = json.loads(line)
            require(value["phase"] == phase, "unexpected body probe phase")
            return value
        print(line, end="", file=sys.stderr)
    raise RuntimeError("body probe ended before " + phase)


def proceed(process: subprocess.Popen[str]) -> None:
    assert process.stdin is not None
    process.stdin.write("\n")
    process.stdin.flush()


def disturb(
    operator: Operator, agent: subprocess.Popen[str], idle: Record, fault: str
) -> tuple[Record, Record]:
    """Trigger the selected interruption only after independent evidence of motion."""
    moving = operator.wait(lambda s: s["running"] and distance(idle, s) > 0.008)
    require(moving["last_sequence"] == 1, "pulse finished before intervention")
    if fault == "disconnect":
        record("before_disconnect", moving, displacement_m=distance(idle, moving))
        proceed(agent)
        receive(agent, "socket_closed")
        return moving, receive(agent, "interrupted")
    try:
        operator.world("pause: true")
        frozen = operator.gym()
        record("paused", frozen, displacement_m=distance(idle, frozen))
        require(frozen["running"] and frozen["last_sequence"] == 1, "pause too late")
        lost = receive(agent, "interrupted")
        held = operator.wait(stopped)
        record("stopped_while_paused", held)
        require(abs(held["time"] - frozen["time"]) < 0.2, "clock did not pause")
        return frozen, lost
    finally:
        operator.world("pause: false")


def interrupt(operator: Operator, name: str, fault: str) -> tuple[Record, Record, Record]:
    start = operator.gym()
    require(start["backend"] == "gazebo" and stopped(start), "expected idle Gazebo")
    record("start", start, epoch=0, fault=fault)
    with probe(name) as agent:
        initial = receive(agent, "initial")
        require(initial["prediction"] == {"events": [], "effect": None}, "life is not fresh")
        control = receive(agent, "control")
        feedback = control["feedback"]
        require(
            initial["capture_time"] < feedback["before"]["capture_time"] < feedback["capture_time"],
            "control pulse lacks fresh observations",
        )
        baseline = operator.gym()
        idle = operator.wait(lambda s: s["time"] >= baseline["time"] + 0.8)
        full = distance(start, idle)
        record("idle", idle, displacement_m=distance(baseline, idle), control_m=full)
        require(idle["running"] and idle["last_sequence"] == 1, "control pulse missing")
        require(distance(baseline, idle) < 0.002, "body was already moving")
        proceed(agent)
        boundary, lost = disturb(operator, agent, idle, fault)
        require(lost["event_id"] != control["event_id"], "action results share an event ID")
        require(lost["command"] == control["command"], "pulse changed")
        require("reject" not in lost["reason"].lower(), "motion reported as rejected")
    resumed = operator.wait(lambda s: stopped(s) and s["ready"])
    later = operator.wait(lambda s: stopped(s) and s["time"] > resumed["time"] + 1)
    travel = distance(idle, later)
    record("rest", later, from_boundary_m=distance(boundary, later), travel_m=travel)
    require(later["last_sequence"] == 1, "interrupted pulse completed or was replayed")
    require(
        0.008 < travel < full - 0.008,
        "interrupted travel indistinguishable from idle or full pulse",
    )
    return initial, control, lost


def check(prefix: str, fault: str) -> None:
    require(bool(re.fullmatch(r"logos-body-[A-Za-z0-9]{8}", prefix)), "invalid fixture")
    require(fault in {"pause", "disconnect"}, "unknown intervention")
    operator = Operator(prefix + "-sim")
    initial, control, lost = interrupt(operator, prefix + "-interrupt", fault)
    reset_time = operator.reset_pose()
    with probe(prefix + "-recover") as agent:
        restored = receive(agent, "restored")
        require(restored["capture_time"] > reset_time, "pre-reset observation")
        require(
            restored["outcomes"]
            == {control["event_id"]: "observed", lost["event_id"]: "uncertain"},
            "recovered results differ from the two original events",
        )
        require(
            restored["prediction"]
            == {"events": [control["event_id"]], "effect": control["effect"]},
            "prediction must use only the measured effect",
        )
        # An expired lease or a completed pulse must not count as successful
        # invalidation by the clock reset, which precedes a new lease.
        live = operator.gym()
        require(live["running"] and live["last_sequence"] == 0, "expected observation-only lease")
        operator.world("reset: {all: true}")
        back = operator.wait(lambda s: s["time"] < restored["capture_time"] - 2)
        record("clock_reset", back, epoch=1)
        require(back["last_sequence"] == 0, "command issued before clock reset")
        proceed(agent)
        receive(agent, "invalidated")
        operator.wait(lambda s: stopped(s) and s["ready"])
        proceed(agent)
        fresh = receive(agent, "fresh")
        require(
            back["time"] < fresh["capture_time"] < restored["capture_time"], "wrong clock epoch"
        )
        require(len({r["session"] for r in (initial, restored, fresh)}) == 3, "session reused")
    final = operator.wait(lambda s: stopped(s) and s["ready"])
    record("final", final, epoch=1)
    require(final["last_sequence"] == 0, "command issued during recovery")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2])
