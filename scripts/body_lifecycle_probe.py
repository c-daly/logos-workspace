"""Agent side of the disposable Skala interruption check.

Run by qualify-skala-body-loop.sh in two processes. Each barrier accepts
only a newline. World state, operator commands and credentials stay outside.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
import re
import sys
from typing import Any

from neo4j import GraphDatabase
from sophia.cognition.body_experience import BodyEffectLoop, action_cue
from sophia.cognition.experience_service import ExperienceService
from talos.embodiment.bounded_session import BodyUnavailable, BoundedBodySession


def report(phase: str, **values: Any) -> None:
    print(json.dumps({"phase": phase, **values}, allow_nan=False), flush=True)


def barrier() -> None:
    if sys.stdin.readline() != "\n":
        raise RuntimeError("operator synchronization lost")


def scan(body: BoundedBodySession, phase: str, **values: Any) -> None:
    sample = body.observe()
    if set(sample["observation"]) != {"range_scan"}:
        raise RuntimeError("unexpected body observation")
    manifest = body.describe()
    report(phase, session=manifest["entity_id"], clock=manifest["clock"], **sample, **values)


def require_closed(body: BoundedBodySession) -> None:
    try:
        body.observe()
    except BodyUnavailable as exc:
        if exc.status != "unavailable":
            raise
        return
    raise RuntimeError("expired session still returned a scan")


def interrupt(
    args: argparse.Namespace,
    loop: BodyEffectLoop,
    body: BoundedBodySession,
    command: dict[str, Any],
) -> None:
    try:
        with closing(BoundedBodySession(args.host, 18821)):
            raise RuntimeError("second connection acquired the body")
    except BodyUnavailable as exc:
        if exc.status != "busy":
            raise
    scan(body, "initial", competing_session="busy", prediction=loop.predict(command))
    control = loop.execute(command, decision={"exploration": True})
    report("control", **control)
    if control["status"] != "observed":
        raise RuntimeError("uninterrupted pulse was not observed")
    barrier()
    if args.fault == "disconnect":
        # Keep the normal Sophia call alive to record the loss of its Talos socket.
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(loop.execute, command, decision={"exploration": True})
            barrier()
            if pending.done():
                raise RuntimeError("pulse ended before disconnection")
            body.close()
            report("socket_closed")
            result = pending.result()
    else:
        result = loop.execute(command, decision={"exploration": True})
    report("interrupted", **result)
    if loop.active or result["status"] != "uncertain" or result["effect"] is not None:
        raise RuntimeError("interruption did not invalidate the action")
    require_closed(body)


def recover(loop: BodyEffectLoop, body: BoundedBodySession, command: dict[str, Any]) -> None:
    outcomes = {}
    for item in loop.memory.recall(action_cue(loop.interface, command)):
        event = item.experience
        if event.role == "body_action_result":
            content = event.content
            if not isinstance(content, dict) or content.get("command") != command:
                raise RuntimeError("unexpected action in recovered results")
            outcomes[event.event_id] = content["status"]
    scan(body, "restored", outcomes=outcomes, prediction=loop.predict(command))
    barrier()
    require_closed(body)
    report("invalidated")
    barrier()


async def run(args: argparse.Namespace) -> None:
    if not re.fullmatch(r"logos-body-[A-Za-z0-9]{8}-sim", args.host):
        raise ValueError("expected the disposable simulation host")
    speed = 0.065 if args.direction == "forward" else -0.065
    command = {"track_pulse": [speed, speed, 2.0]}
    with GraphDatabase.driver(
        args.neo4j_uri, auth=("neo4j", os.environ["NEO4J_PASSWORD"])
    ) as driver:
        memory = await ExperienceService.start(driver, "neo4j", args.life_id)
        try:
            with closing(BoundedBodySession(args.host, 18821)) as body:
                loop = BodyEffectLoop(memory.coordinator, body)
                if args.phase == "interrupt":
                    interrupt(args, loop, body, command)
                    return
                recover(loop, body, command)
            with closing(BoundedBodySession(args.host, 18821)) as fresh:
                scan(fresh, "fresh")
        finally:
            await memory.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--neo4j-uri", required=True)
    parser.add_argument("--life-id", required=True)
    parser.add_argument("--phase", required=True, choices=("interrupt", "recover"))
    parser.add_argument("--fault", required=True, choices=("pause", "disconnect"))
    parser.add_argument("--direction", required=True, choices=("forward", "reverse"))
    asyncio.run(run(parser.parse_args()))
