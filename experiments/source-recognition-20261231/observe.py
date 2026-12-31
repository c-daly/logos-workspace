"""Pass independent sensor samples through separate Sophia body memories."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import numpy
import torch
from sophia.cognition.body_memories import BodyMemories
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_service import ExperienceService
from tests.unit.cognition.test_continuing_memory import JournalDouble
from reliefs import BODIES, SETUPS, Row, scene_batch


class Source:
    def __init__(self, body: str, frames: list[Row]) -> None:
        self.name = body
        self.session = uuid4().hex
        self.frames = frames
        self.n = 0

    def describe(self) -> Row:
        specs = (
            [("range_strip", "uint16", "mm", [8])]
            if self.name == BODIES[0]
            else [
                ("silhouette", "uint8", "occupancy", [18, 16]),
                ("illuminance", "uint16", "lux", [1]),
            ]
        )
        return dict(
            body_id=self.name,
            entity_id=self.session,
            actuators=[],
            clock="simulation",
            world_frame="local",
            sensors=[
                dict(
                    name=name,
                    units=unit,
                    dtype=dtype,
                    shape=shape,
                    frame="sensor",
                    rate_hz=1,
                )
                for name, dtype, unit, shape in specs
            ],
        )

    def observe(self) -> Row:
        when = (100 if self.name == BODIES[0] else 700) + self.n
        value = self.frames[self.n]
        self.n += 1
        return dict(
            body_id=self.name,
            entity_id=self.session,
            capture_time=when,
            body_time=when,
            observation=value,
        )


async def replay(batch: Row) -> Row:
    stores: dict[str, JournalDouble] = {}

    async def open_memory(
        driver: object, database: str, life_id: str, **kw: Any
    ) -> ExperienceService:
        if life_id not in stores:
            stores[life_id] = JournalDouble(life_id)
        return ExperienceService(ContinuingMemory(stores[life_id], life_id, **kw))

    sources = {name: Source(name, batch["frames"][name]) for name in BODIES}
    receipts: dict[str, list[str]] = {name: [] for name in BODIES}
    with patch.object(ExperienceService, "start", open_memory):
        owner = await BodyMemories.start(None, "fixture", BODIES)
        try:
            for name, source in sources.items():
                with owner.session(name, source) as capture:
                    for _ in source.frames:
                        receipts[name].append(capture.observe().event_id)
        finally:
            await owner.close()
        reader = await BodyMemories.start(None, "fixture", BODIES)
    try:
        # One query with no identity or sensor hint. Use only recovered material.
        recalled = await reader.recall()
        events: dict[str, list[Row]] = {}
        for name, source in sources.items():
            found = recalled[name]
            assert found.status == "supported"
            ordered = sorted(found.evidence, key=lambda v: v.receipt.sequence)
            assert len(ordered) == len(source.frames)
            events[name] = []
            for i, item in enumerate(ordered):
                event = item.experience
                assert (
                    event.event_id == receipts[name][i]
                    and event.life_id == "body:" + name
                )
                assert event.conversation_id == source.session
                payload = json.loads(event.content_json)
                assert payload["body_id"] == name
                assert all(
                    s["status"] == "present" for s in payload["samples"].values()
                )
                observed = {k: s["value"] for k, s in payload["samples"].items()}
                assert observed == source.frames[i]
                events[name].append(
                    dict(
                        event=event.event_id,
                        session=event.conversation_id,
                        life=event.life_id,
                        capture=payload["capture_time"],
                        samples=payload["samples"],
                    )
                )
        first = events[BODIES[0]][0]["samples"]["range_strip"]["value"]
        exact = await reader.recall(sensor="range_strip", value=first)
        assert (
            exact[BODIES[0]].status == "supported"
            and exact[BODIES[1]].status == "no_match"
        )
        return dict(
            mount=batch["mount"],
            batch=batch["batch"],
            events=events,
            generic={n: v.status for n, v in recalled.items()},
            exact={n: v.status for n, v in exact.items()},
        )
    finally:
        await reader.close()


async def main(root: Path) -> None:
    root.mkdir()
    torch.set_num_threads(2)
    meta = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=numpy.__version__,
        core=version("cliste-core"),
        codecs=version("cliste-codecs"),
        threads=torch.get_num_threads(),
    )
    (root / "versions.json").write_text(json.dumps(meta) + "\n")
    assert meta["core"] == meta["codecs"] == "0.3.1"
    begin = perf_counter()
    with (root / "observations.jsonl").open("x") as out:
        for i in range(-1, 16):
            for setup in SETUPS:
                result = await replay(scene_batch(setup, i))
                print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
                print(i, setup, round(perf_counter() - begin, 2), flush=True)
    (root / "recorded.sha256").write_text(
        sha256((root / "observations.jsonl").read_bytes()).hexdigest() + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    asyncio.run(main(parser.parse_args().output))
