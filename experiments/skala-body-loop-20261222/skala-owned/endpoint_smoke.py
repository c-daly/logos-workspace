"""Run inside an isolated Skala simulator container for interface smoke checks."""

import argparse
import json
import socket
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def gym(path, data=None):
    request = Request(
        "http://127.0.0.1:18768/api/gym/" + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=6) as response:
        return json.load(response)


def wait_stopped():
    deadline = time.monotonic() + 75
    while time.monotonic() < deadline:
        try:
            state = gym("state")
            if state["ready"] and not state["running"] and state["mode"] == "stopped":
                return state
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("operator gym did not become ready and stopped")


def browser_move():
    token = gym("start", {})["session"]
    try:
        result = gym(
            "action",
            {"session": token, "sequence": 1, "left": 0.05, "right": 0.05, "duration": 0.3},
        )
        assert result["last_sequence"] == 1 and result["settled"]
        return {
            "sequence": result["last_sequence"],
            "settled": result["settled"],
            "elapsed": result["command_elapsed"],
        }
    finally:
        gym("stop", {"session": token})


def legacy():
    wait_stopped()
    try:
        socket.create_connection(("127.0.0.1", 18821), timeout=0.5).close()
    except OSError:
        pass
    else:
        raise RuntimeError("optional body endpoint unexpectedly enabled")
    return {
        "mode": "legacy",
        "browser_action": browser_move(),
        "body_endpoint_enabled": False,
        "stop": wait_stopped()["mode"],
    }


def body(hold_seconds):
    wait_stopped()
    with socket.create_connection(("127.0.0.1", 18821), timeout=5) as conn:
        with conn.makefile("rb") as reader:
            manifest = json.loads(reader.readline())
            assert manifest["exchange"] == "bounded-v1"
            sequence = 0

            def exchange(kind, **command):
                nonlocal sequence
                sequence += 1
                request = {
                    "entity_id": manifest["entity_id"],
                    "type": kind,
                    "request_id": sequence,
                    **command,
                }
                conn.sendall((json.dumps(request) + "\n").encode())
                result = json.loads(reader.readline())
                assert result["request_id"] == sequence
                assert result["entity_id"] == manifest["entity_id"]
                assert result["status"] == "ok"
                return result

            observation = exchange("observe")
            start = time.monotonic()
            count = 1
            while time.monotonic() - start < hold_seconds:
                time.sleep(0.8)
                next_observation = exchange("observe")
                assert next_observation["capture_time"] > observation["capture_time"]
                observation = next_observation
                count += 1
            observed_seconds = time.monotonic() - start
            assert len(observation["observation"]["range_scan"]) == 36
            try:
                gym("start", {})
            except HTTPError as error:
                assert error.code == 409
            else:
                raise RuntimeError("operator acquired a second lease")

            feedback = exchange("cmd", track_pulse=[0.05, 0.05, 0.3])
            assert feedback["settled"]
            assert observation["capture_time"] < feedback["before"]["capture_time"]
            assert feedback["before"]["capture_time"] < feedback["capture_time"]
            assert set(feedback["observation"]) == {"range_scan"}
            assert "pose" not in feedback

    assert wait_stopped()["last_sequence"] == 1
    return {
        "mode": "open-body",
        "observation_count": count,
        "observed_seconds": observed_seconds,
        "scan_bins": len(observation["observation"]["range_scan"]),
        "body_action": {
            "elapsed": feedback["command_elapsed"],
            "settled": feedback["settled"],
            "before": feedback["before"]["capture_time"],
            "after": feedback["capture_time"],
        },
        "operator_conflict_rejected": True,
        "browser_action_after_release": browser_move(),
        "stop": wait_stopped()["mode"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["legacy", "body"])
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    args = parser.parse_args()
    print(json.dumps(legacy() if args.mode == "legacy" else body(args.hold_seconds)))
