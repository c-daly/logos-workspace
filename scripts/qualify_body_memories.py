"""Stationary integration check. Only the offline verifier reads run artifacts."""

from __future__ import annotations

import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sys
from threading import Lock
from time import monotonic, sleep
from typing import Any

SKALA = "Skala"
MIRA = "mira-sim-stationary"
EMPTY = "empty-control"
OUTPUT_LOCK = Lock()


def report(stage: str, **data: Any) -> None:
    with OUTPUT_LOCK:
        print(json.dumps({"stage": stage, **data}, allow_nan=False), flush=True)


class Recorder:
    """Copy Talos measurements to stdout before returning them unchanged."""

    def __init__(self, source: Any) -> None:
        self.source = source

    def describe(self) -> dict[str, Any]:
        return self.source.describe()

    def observe(self) -> dict[str, Any]:
        raw = self.source.observe()
        report("capture", manifest=self.describe(), raw=raw)
        return raw


def connect(host: str, port: int) -> Any:
    from talos.embodiment.bounded_session import BoundedBodySession, BodyUnavailable

    deadline = monotonic() + 10
    while True:
        try:
            return BoundedBodySession(host, port, timeout=10)
        except BodyUnavailable as error:
            if error.status != "busy" or monotonic() >= deadline:
                raise
            sleep(0.1)


def admit(memories: Any, name: str, body: Any) -> None:
    with memories.session(name, Recorder(body)) as intake:
        receipt = intake.observe()
        event = memories.coordinator(name).readback(receipt).experience
        report(
            "admitted",
            receipt=receipt.model_dump(mode="json"),
            event=json.loads(event.wire_text()),
        )


async def query(memories: Any, stage: str, **kwargs: Any) -> None:
    # A single native operation. No separate source reads or event IDs supplied.
    started = monotonic()
    results = await memories.recall(**kwargs)
    report(
        stage,
        seconds=monotonic() - started,
        sources={
            name: {
                "status": result.status,
                "error": result.error,
                "events": [
                    json.loads(item.experience.wire_text()) for item in result.evidence
                ],
            }
            for name, result in results.items()
        },
    )


async def exercise(live: bool) -> None:
    from importlib.metadata import version
    from neo4j import GraphDatabase
    from sophia.cognition.body_memories import BodyMemories

    report("environment", core=version("cliste-core"), codecs=version("cliste-codecs"))
    names = [SKALA, MIRA, EMPTY] if live else [EMPTY, MIRA, SKALA]
    with GraphDatabase.driver(
        "bolt://memory:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"])
    ) as driver:
        memories = await BodyMemories.start(driver, "neo4j", names)
        try:
            if live:
                with closing(connect("skala", 18821)) as ground, closing(
                    connect("mira", 19444)
                ) as bench:
                    # Issue each observation immediately. The other provider's lease
                    # must not sit idle while Sophia records the first measurement.
                    async with asyncio.TaskGroup() as captures:
                        captures.create_task(
                            asyncio.to_thread(admit, memories, SKALA, ground)
                        )
                        captures.create_task(
                            asyncio.to_thread(admit, memories, MIRA, bench)
                        )
                with closing(connect("skala", 18821)) as fresh:
                    with memories.session(SKALA, fresh):
                        report(
                            "reconnect",
                            body_id=fresh.describe()["body_id"],
                            session=fresh.describe()["entity_id"],
                        )
                        await query(memories, "reconnected", body_ids=[SKALA])
            await query(memories, "all")
            await query(memories, "camera", sensor="camera_rgb", body_ids=[SKALA, MIRA])
            await query(memories, "absent", sensor="lidar")
            await memories.close_body(MIRA)
            await query(memories, "partial")
        finally:
            await memories.close()


def verify(out: Path) -> None:
    def records(phase: str) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in (out / f"{phase}.jsonl").read_text().splitlines()
        ]

    def unique(rows: list[dict[str, Any]], stage: str) -> dict[str, Any]:
        (row,) = [item for item in rows if item["stage"] == stage]
        return row

    live = records("live")
    restored = records("restored")
    captures = {r["manifest"]["body_id"]: r for r in live if r["stage"] == "capture"}
    assert set(captures) == {SKALA, MIRA}
    expected = {}
    for row in live:
        if row["stage"] != "admitted":
            continue
        event = row["event"]
        name = event["content"]["body_id"]
        assert name not in expected
        expected[name] = event
        raw = captures[name]["raw"]
        manifest = captures[name]["manifest"]
        assert event["life_id"] == "body:" + name == row["receipt"]["life_id"]
        assert event["event_id"] == row["receipt"]["event_id"]
        assert event["conversation_id"] == manifest["entity_id"] == raw["entity_id"]
        assert event["content"]["capture_time"] == raw["capture_time"]
        samples = event["content"]["samples"]
        assert {key: s["value"] for key, s in samples.items()} == raw["observation"]
        for sensor in manifest["sensors"]:
            key = sensor["name"]
            sample = samples[key]
            for field in ("dtype", "shape", "units", "frame", "rate_hz"):
                assert sample[field] == sensor[field], (name, key, field)
            for field in ("modality", "representation", "source_shape"):
                assert sample.get(field) == sensor.get(field), (name, key, field)
            captured = raw.get("sensor_times", {}).get(key, raw["capture_time"])
            assert sample["capture_time"] == captured, (name, key, "capture_time")
            status = raw.get("sensor_status", {}).get(key, "present")
            assert sample["status"] == status == "present", (name, key, "status")
    assert set(expected) == {SKALA, MIRA}
    assert expected[SKALA]["event_id"] != expected[MIRA]["event_id"]
    assert "range_scan" in expected[SKALA]["content"]["samples"]
    assert set(expected[MIRA]["content"]["samples"]) == {
        "camera_rgb",
        "linear_acceleration",
        "angular_velocity",
        "orientation_xyzw",
        "sample_times",
    }
    assert captures[MIRA]["manifest"]["actuators"] == []
    assert "lidar" in expected[MIRA]["content"]["unavailable_capabilities"]
    reconnect = unique(live, "reconnect")
    assert reconnect["body_id"] == SKALA
    assert reconnect["session"] != expected[SKALA]["conversation_id"]
    assert not any(r["stage"] in ("capture", "admitted") for r in restored)
    queries = {
        "all": {SKALA: "supported", MIRA: "supported", EMPTY: "no_match"},
        "camera": {SKALA: "no_match", MIRA: "supported"},
        "absent": {SKALA: "no_match", MIRA: "no_match", EMPTY: "no_match"},
        "partial": {SKALA: "supported", MIRA: "unavailable", EMPTY: "no_match"},
    }
    for phase in [live, restored]:
        versions = unique(phase, "environment")
        assert versions["core"] == versions["codecs"] == "0.3.1"
        checks = queries.copy()
        if phase is live:
            checks["reconnected"] = {SKALA: "supported"}
        for stage, statuses in checks.items():
            results = unique(phase, stage)["sources"]
            assert {n: r["status"] for n, r in results.items()} == statuses, stage
            for name, status in statuses.items():
                assert results[name]["events"] == (
                    [expected[name]] if status == "supported" else []
                ), (stage, name)
    state = json.loads((out / "skala-stop.json").read_text())
    assert state["mode"] == "stopped" and state["last_sequence"] == 0
    report(
        "verified",
        exact_recalled_events={n: e["event_id"] for n, e in expected.items()},
        skala_sessions=[expected[SKALA]["conversation_id"], reconnect["session"]],
        fresh_process=True,
        skala_command_count=state["last_sequence"],
        controls=[
            "empty",
            "absent",
            "camera_only",
            "closed_source",
            "reverse_open_order",
        ],
    )


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        if not __debug__:
            raise RuntimeError("verification requires assertions")
        verify(Path(sys.argv[2]))
    elif sys.argv[1] in {"live", "restored"}:
        asyncio.run(exercise(sys.argv[1] == "live"))
    else:
        raise SystemExit("expected live, restored, or verify OUTPUT_DIR")
