"""Replay run-02 for latency only. All timers are inclusive elapsed milliseconds."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
import os
import sys
from threading import local
from time import perf_counter_ns
from typing import Any, TypedDict
from unittest.mock import patch

from cliste.codecs.text import SequenceCodebook
from cliste.core import Memory
from neo4j import GraphDatabase
import torch
from sophia.cognition import body_memories as bodies, experience
from sophia.cognition.continuing_memory import ContinuingMemory

SKALA, MIRA, EMPTY = "Skala", "mira-sim-stationary", "empty-control"
VARIANT, PHASE = sys.argv[1:]
worker = local()


def elapsed(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def report(stage: str, **data: object) -> None:
    print(
        json.dumps(dict(variant=VARIANT, phase=PHASE, stage=stage, **data)), flush=True
    )


def timed(stack: ExitStack, obj: object, method: str, key: str) -> None:
    original = getattr(obj, method)

    @wraps(original)
    def measure(*args: Any, **kwargs: Any) -> Any:
        stats = getattr(worker, "stats", None)
        if stats is None:
            return original(*args, **kwargs)
        start = perf_counter_ns()
        result = original(*args, **kwargs)
        stats[key] += elapsed(start)
        if key in ("read_utf8", "_read_retained_text"):
            stats["rows"] += len(args[0])
            stats["width"] = args[0].shape[1]
            stats["bytes"] += len(result.encode("utf-8"))
        elif key == "batch_decode":
            stats["batch_calls"] += 1
            stats["batch_rows"] += len(args[0])
            stats["max_batch"] = max(stats["max_batch"], len(args[0]))
        elif key in ("row_decode", "row_encode"):
            stats[key + "_calls"] += 1
        return result

    stack.enter_context(patch.object(obj, method, measure))


def instrument(stack: ExitStack, branches: dict[str, Counter[str]]) -> None:
    original = bodies._read

    def read(name: str, *args: Any) -> bodies.BodyRecall:
        worker.stats = branches[name] = Counter()
        start = perf_counter_ns()
        try:
            return original(name, *args)
        finally:
            worker.stats["branch"] = elapsed(start)
            del worker.stats

    stack.enter_context(patch.object(bodies, "_read", read))
    if hasattr(experience, "_read_retained_text"):
        timed(stack, experience, "_read_retained_text", "_read_retained_text")
    if hasattr(experience, "_decode_byte_batch"):
        timed(stack, experience, "_decode_byte_batch", "batch_decode")
    for obj, method, key in [
        (ContinuingMemory, "recall", "retrieval"),
        (ContinuingMemory, "_renew_lease", "lease"),
        (Memory, "recall", "search"),
        (Memory, "parts", "parts"),
        (experience.ExperienceDecoder, "decode", "decode"),
        (experience, "read_utf8", "read_utf8"),
        (SequenceCodebook, "decode", "row_decode"),
        (SequenceCodebook, "encode", "row_encode"),
    ]:
        timed(stack, obj, method, key)


class Capture(TypedDict):
    manifest: dict[str, Any]
    raw: dict[str, Any]


class Replay:
    def __init__(self, row: Capture) -> None:
        self.row = row

    def describe(self) -> dict[str, Any]:
        return self.row["manifest"]

    def observe(self) -> dict[str, Any]:
        return self.row["raw"]


def _samples(event: experience.Experience) -> dict[str, dict[str, Any]]:
    assert isinstance(event.content, dict)
    samples = event.content["samples"]
    assert isinstance(samples, dict)
    readings = {}
    for name, sample in samples.items():
        assert isinstance(sample, dict)
        readings[name] = sample
    return readings


def admit(
    memories: bodies.BodyMemories,
    name: str,
    record: Capture,
    payloads: dict[str, bytes],
) -> tuple[experience.AdmissionReceipt, experience.Experience]:
    with memories.session(
        name, Replay(record), read_payload=payloads.__getitem__
    ) as session:
        receipt = session.observe()
        event = memories.coordinator(name).readback(receipt).experience
        if name == MIRA and payloads:
            assert session.payload(_samples(event)["camera_rgb"]) == payloads["sample"]
        return receipt, event


async def query(
    memories: bodies.BodyMemories,
    expected: dict[str, dict[str, Any]],
    stage: str,
    sensor: str | None = None,
    profile: bool = True,
) -> None:
    names = [SKALA, MIRA] if sensor == "camera_rgb" else None
    branches: dict[str, Counter[str]] = {}
    with ExitStack() as stack:
        if profile:
            instrument(stack, branches)
        start = perf_counter_ns()
        results = await memories.recall(body_ids=names, sensor=sensor)
        wall = elapsed(start)
    assert set(results) == set(names or [SKALA, MIRA, EMPTY])
    for name, result in results.items():
        hit = name in expected and (sensor is None or sensor in expected[name])
        assert result.status == ("supported" if hit else "no_match"), result
        assert len(result.evidence) == int(hit)
        if hit:
            samples = _samples(result.evidence[0].experience)
            assert {k: s["value"] for k, s in samples.items()} == expected[name]
    report(stage, wall=wall, branches=branches)


async def main() -> None:
    with open("/capture.jsonl") as stream:
        rows = list(map(json.loads, stream))
    records = {r["manifest"]["body_id"]: r for r in rows if r["stage"] == "capture"}
    expected = {k: r["raw"]["observation"] for k, r in records.items()}
    payloads = {}
    if VARIANT == "reference":
        camera = expected[MIRA]["camera_rgb"]
        pixels = bytes(c for row in camera for pixel in row for c in pixel)
        payloads["sample"] = pixels
        expected[MIRA]["camera_rgb"] = dict(
            payload_ref="sample",
            size_bytes=len(pixels),
            sha256=hashlib.sha256(pixels).hexdigest(),
        )
    names = [SKALA, MIRA, EMPTY]
    if PHASE == "restored":
        names.reverse()
    with GraphDatabase.driver(
        "bolt://memory:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"])
    ) as driver:
        driver.verify_connectivity()
        start = perf_counter_ns()
        memories = await bodies.BodyMemories.start(driver, "neo4j", names)
        try:
            report(
                "open",
                wall=elapsed(start),
                threads=torch.get_num_threads(),
                torch=torch.__version__,
            )
            if PHASE == "live":
                inputs = [SKALA, MIRA]
                admitted = await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            admit, memories, name, records[name], payloads
                        )
                        for name in inputs
                    )
                )
                for name, (receipt, event) in zip(inputs, admitted):
                    if VARIANT != "reference" or name == SKALA:
                        (old,) = [
                            r["receipt"]
                            for r in rows
                            if r["stage"] == "admitted"
                            and r["receipt"]["life_id"] == receipt.life_id
                        ]
                        assert (
                            receipt.material_members_digest
                            == old["material_members_digest"]
                        )
                        assert receipt.cue_members_digest == old["cue_members_digest"]
                    report(
                        "admitted",
                        name=name,
                        material=receipt.material_members_digest,
                        cues=receipt.cue_members_digest,
                        size=len(event.split_material()[0].encode()),
                    )
            if VARIANT == "paired":
                # Time native queries first. Count row operations separately.
                await query(memories, expected, "all", profile=False)
                await query(memories, expected, "camera", "camera_rgb", profile=False)
                await query(memories, expected, "absent", "lidar", profile=False)
                await query(memories, expected, "repeat", profile=False)
                await query(memories, expected, "counted")
                return
            await query(memories, expected, "all")
            await query(memories, expected, "camera", "camera_rgb")
            await query(memories, expected, "absent", "lidar")
            await query(memories, expected, "imu", "linear_acceleration")
            await query(memories, expected, "repeat")
            await query(memories, expected, "untimed_stages", profile=False)
        finally:
            await memories.close()


asyncio.run(main())
