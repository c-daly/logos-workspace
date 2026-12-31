"""Measure the merged intake and recall path. Supply only journal storage and sensors."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import torch
from sophia.cognition.body_memories import BodyMemories
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import Experience
from sophia.cognition.experience_service import ExperienceService
from tests.unit.cognition.test_continuing_memory import JournalDouble

from stream import BODIES, TICKS, Buffer, Reading, Swap, captures, schedule

Row = dict[str, Any]


def ms(start: int) -> float:
    return round((perf_counter_ns() - start) / 1e6, 4)


class Probe:
    """Stationary synthetic source with a single outgoing frame and no actions."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.session = uuid4().hex
        self.pending: Row | None = None

    def describe(self) -> Row:
        return dict(
            body_id=self.name,
            entity_id=self.session,
            clock="simulation",
            world_frame="local",
            actuators=[],
            sensors=[
                dict(
                    name=name,
                    dtype="uint16",
                    units=units,
                    frame="probe",
                    shape=[1],
                    rate_hz=1,
                )
                for name, units in (("bearing", "deg"), ("range", "mm"))
            ],
        )

    def offer(self, reading: Reading, now: int) -> None:
        assert self.pending is None
        self.pending = dict(
            body_id=self.name,
            entity_id=self.session,
            capture_time=reading.tick,
            body_time=now,
            observation={"bearing": [reading.bearing], "range": [reading.distance]},
        )

    def observe(self) -> Row:
        assert self.pending is not None
        frame, self.pending = self.pending, None
        return frame


def unpack(event: Experience) -> Row:
    """Extract actual decoded fields without access to the supplied measurements."""
    data = event.content
    assert isinstance(data, dict)
    samples: Any = data["samples"]
    angle, distance = samples["bearing"], samples["range"]
    assert angle["units"] == "deg" and distance["units"] == "mm"
    for sample in (angle, distance):
        assert sample["frame"] == "probe" and sample["status"] == "present"
        assert sample["capture_time"] == data["capture_time"]
    return dict(
        body=data["body_id"],
        life=event.life_id,
        session=event.conversation_id,
        tick=data["capture_time"],
        bearing=angle["value"][0],
        distance=distance["value"][0],
        frame=distance["frame"],
        event=event.event_id,
    )


def answer(source: str, evidence: list[Row]) -> list[str]:
    message = dict(source=source, evidence=evidence, ticks=[*TICKS, 114])
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).with_name("reader.py"))],
        input=json.dumps(message),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


async def exercise(seed: int, swap: Swap, side: int, policy: str) -> Row:
    journals: dict[str, JournalDouble] = {}

    async def start(
        driver: Any, database: str, life_id: str, **kw: Any
    ) -> ExperienceService:
        journal = journals[life_id] = JournalDouble(life_id)
        return ExperienceService(ContinuingMemory(journal, life_id, **kw))

    peripheral, focus = BODIES[side], BODIES[1 - side]
    sources = {name: Probe(name) for name in BODIES}
    feeds = {
        peripheral: captures(seed, side, swap),
        focus: captures(seed, 1 - side, None),
    }
    with patch.object(ExperienceService, "start", start):
        memories = await BodyMemories.start(None, "fixture", list(BODIES))
    row: Row = dict(
        seed=seed,
        swap=swap,
        peripheral=peripheral,
        policy=policy,
        sessions={n: s.session for n, s in sources.items()},
        foreground=[],
        kept=[],
        focus_ms=[],
        tick_ms=[],
        select_ms=[],
        calibration={},
    )
    try:
        with ExitStack() as stack:
            sessions = {
                n: stack.enter_context(memories.session(n, s))
                for n, s in sources.items()
            }

            def admit(name: str, reading: Reading, now: int, read: bool) -> Row | None:
                sources[name].offer(reading, now)
                receipt = sessions[name].observe()
                if name == peripheral:
                    row["kept"].append([reading.tick, receipt.event_id])
                if read:
                    return unpack(
                        memories.coordinator(name).readback(receipt).experience
                    )
                return None

            for name in BODIES:
                row["calibration"][name] = [
                    admit(name, next(feeds[name]), t, True) for t in (100, 101)
                ]
            refs = {r["bearing"]: r["distance"] for r in row["calibration"][peripheral]}
            row["initial"] = {
                a: "near" if d < sum(refs.values()) / 2 else "far"
                for a, d in refs.items()
            }
            buffer = None if policy == "all" else Buffer(policy, refs)
            for tick in TICKS:
                foreground = next(feeds[focus])
                other = next(feeds[peripheral])
                begin = perf_counter_ns()
                if buffer is None:
                    admit(peripheral, other, tick, False)
                else:
                    buffer.push(other)
                row["select_ms"].append(ms(begin))
                start_focus = perf_counter_ns()
                row["foreground"].append(admit(focus, foreground, tick, True))
                row["focus_ms"].append(ms(start_focus))
                row["tick_ms"].append(ms(begin))
            start_flush = perf_counter_ns()
            if buffer is not None:
                for reading in buffer.drain():
                    admit(peripheral, reading, TICKS[-1], False)
            row["flush_ms"] = ms(start_flush)
        start_recall = perf_counter_ns()
        found = await memories.recall([peripheral], sensor="range")
        row["recall_ms"] = ms(start_recall)
        assert list(found) == [peripheral]
        result = found[peripheral]
        row["status"] = result.status
        row["evidence"] = [unpack(item.experience) for item in result.evidence]
        row["decisions"] = answer(peripheral, row["evidence"])
        row["absent"] = (await memories.recall([peripheral], sensor="temperature"))[
            peripheral
        ].status
        await memories.close_body(peripheral)
        row["closed"] = (await memories.recall([peripheral], sensor="range"))[
            peripheral
        ].status
        journal = journals["body:" + peripheral]
        row["journal_bytes"] = sum(
            len(e.payload) + len(e.receipt or b"") for e in journal.entries
        )
        row["checkpoint_bytes"] = (
            len(journal.snapshot.payload) if journal.snapshot else 0
        )
    finally:
        await memories.close()
    return row


async def main(output: Path, reserve: bool) -> None:
    output.mkdir()
    metadata = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        core=version("cliste-core"),
        codecs=version("cliste-codecs"),
        platform=platform.machine(),
    )
    assert metadata["core"] == metadata["codecs"] == "0.3.1"
    assert metadata["threads"] == 2
    (output / "versions.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output / "cases.jsonl").open("x") as log:
        for i, case in enumerate(schedule(reserve), 1):
            begin = perf_counter_ns()
            try:
                record = await exercise(*case)
            except Exception as error:
                log.write(
                    json.dumps(dict(case=case, failure=type(error).__name__)) + "\n"
                )
                raise
            log.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            log.flush()
            print(i, case, ms(begin), "ms", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reserve", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.output, args.reserve))
