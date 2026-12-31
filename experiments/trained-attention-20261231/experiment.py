"""Train with native feedback, freeze the policy, then expose test measurements."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, asynccontextmanager
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns
from typing import Any, AsyncIterator
from unittest.mock import patch

import torch
from sophia.cognition.body_memories import BodyMemories
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_service import ExperienceService
from sophia.cognition.goal_evaluation import JudgmentHistory
from tests.unit.cognition.test_continuing_memory import JournalDouble

from run import Probe, ms, unpack
from stream import Reading
from task import BODIES, CONTEXTS, Row, layouts, menus, policies, practice_set

WANTED = {"request_answered": True}
CHOICE = {"operation": "read_range"}
SEED = 91


def state(code: str) -> Row:
    return {"previous_band": code[0], "current_band": code[1]}


def save(path: Path, obj: Any) -> None:
    with path.open("x") as out:
        print(json.dumps(obj, separators=(",", ":"), allow_nan=False), file=out)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@asynccontextmanager
async def bodies(names: list[str]) -> AsyncIterator[BodyMemories]:
    async def start(
        driver: Any, database: str, life_id: str, **kw: Any
    ) -> ExperienceService:
        return ExperienceService(
            ContinuingMemory(JournalDouble(life_id), life_id, **kw)
        )

    with patch.object(ExperienceService, "start", start):
        memory = await BodyMemories.start(None, "fixture", names)
    try:
        yield memory
    finally:
        await memory.close()


def values(history: JudgmentHistory) -> Row:
    scores = {}
    times = {}
    for code in CONTEXTS:
        begin = perf_counter_ns()
        scores[code] = history.action_value(state(code), WANTED, CHOICE)
        times[code] = ms(begin)
    return dict(weights=scores, ms=times)


async def train_arm(arm: str, examples: list[Row], scramble: list[bool]) -> Row:
    journal = JournalDouble("attention")
    owner = ExperienceService(ContinuingMemory(journal, "attention"))
    teacher = JudgmentHistory(owner.coordinator, seed=SEED)
    log: Row = dict(steps=[], rounds=[values(teacher)])
    try:
        async with bodies([BODIES[0]]) as memory:
            body = Probe(BODIES[0])
            with memory.session(body.name, body) as capture:
                for i, row in enumerate(examples):
                    code = row["cue"]
                    if arm != "omit_" + code:
                        decision = teacher.judge(state(code), WANTED, CHOICE)
                        # Reveal the selected fine reading only after the commitment.
                        body.offer(
                            Reading(row["tick"], row["bearing"], row["distance"]),
                            row["tick"],
                        )
                        receipt = capture.observe()
                        actual = unpack(
                            memory.coordinator(body.name).readback(receipt).experience
                        )
                        assert (
                            actual["session"] == body.session
                            and actual["event"] == receipt.event_id
                        )
                        assert (
                            actual["tick"],
                            actual["bearing"],
                            actual["distance"],
                        ) == (row["tick"], row["bearing"], row["distance"])
                        asked = abs(row["distance"] - row["before"]) >= 300
                        used = asked and actual["distance"] == row["distance"]
                        taught = (
                            not used
                            if arm == "reversed"
                            else scramble[i] if arm == "shuffled" else used
                        )
                        teacher.review(
                            decision,
                            {"request_answered": taught},
                            execution_id=f"attempt-{i}",
                        )
                        log["steps"].append(
                            dict(
                                i=i,
                                cue=code,
                                reply=decision.reply,
                                used=used,
                                feedback=taught,
                                selected=actual,
                            )
                        )
                    if (i + 1) % 4 == 0:
                        log["rounds"].append(values(teacher))
                        if arm == "trained" and len(examples) > 16 and i in (3, 15):
                            log["rounds"][-1]["advice"] = {
                                cue: teacher.judge(state(cue), WANTED, CHOICE).reply
                                for cue in CONTEXTS
                            }
    finally:
        await owner.close()
    reopened = ExperienceService(ContinuingMemory(journal, "attention"))
    try:
        frozen = JudgmentHistory(reopened.coordinator, seed=SEED, frozen=True)
        log["restored"] = values(frozen)
        assert log["restored"]["weights"] == log["rounds"][-1]["weights"]
    finally:
        await reopened.close()
    return log


async def train(folder: Path, reserve: bool) -> None:
    rows = practice_set(12 if reserve else 4)
    scramble = [abs(r["distance"] - r["before"]) >= 300 for r in rows]
    Random(71888).shuffle(scramble)
    save(folder / "practice.json", rows)
    weights = {}
    arms = (
        ("trained", "reversed")
        if reserve
        else ("trained", "reversed", "shuffled", "omit_01", "omit_10")
    )
    for arm in arms:
        result = await train_arm(arm, rows, scramble)
        save(folder / (arm + ".json"), result)
        weights[arm] = result["restored"]["weights"]
        if arm == "trained":
            for i, r in enumerate(result["rounds"][:-1]):
                weights["cold" if i == 0 else "round_" + str(i)] = r["weights"]
                if "advice" in r:
                    weights["critic_" + str(i)] = r["advice"]
            for width, label in [(2, "lookup"), (1, "current")]:
                weights[label] = {
                    code: sum(
                        1 if s["used"] else -1
                        for s in result["steps"]
                        if s["cue"][-width:] == code[-width:]
                    )
                    for code in CONTEXTS
                }
        print("trained", arm, flush=True)
    save(folder / "frozen.json", weights)


def commit_choices(folder: Path, reserve: bool) -> None:
    scores = json.loads((folder / "frozen.json").read_text())
    with (folder / "choices.jsonl").open("x") as out:
        for case in layouts(reserve):
            candidates = menus(case)
            decisions = [policies(scores, menu, i) for i, menu in enumerate(candidates)]
            print(
                json.dumps(
                    dict(menus=candidates, decisions=decisions), separators=(",", ":")
                ),
                file=out,
            )
    save(
        folder / "commitments.json",
        {f: digest(folder / f) for f in ("choices.jsonl", "frozen.json")},
    )


async def execute(feeds: Row, decisions: list[Row], arm: str) -> Row:
    sources = {n: Probe(n) for n in BODIES}
    log: Row = dict(
        sessions={n: s.session for n, s in sources.items()}, writes=[], admit_ms=[]
    )
    async with bodies(list(BODIES)) as memory:
        with ExitStack() as stack:
            intake = {
                n: stack.enter_context(memory.session(n, s)) for n, s in sources.items()
            }
            for i, choice in enumerate(decisions):
                chosen = choice[arm]
                assert len(chosen) <= (2 if arm == "both" else 1)
                for name in chosen:
                    row = feeds[name][i + 2]
                    sources[name].offer(
                        Reading(row["tick"], row["bearing"], row["distance"]),
                        row["tick"],
                    )
                    begin = perf_counter_ns()
                    receipt = intake[name].observe()
                    log["admit_ms"].append(ms(begin))
                    log["writes"].append([name, row["tick"], receipt.event_id])
        begin = perf_counter_ns()
        result = await memory.recall(sensor="range")
        log["recall_ms"] = ms(begin)
        log["status"] = {name: r.status for name, r in result.items()}
        log["events"] = [
            unpack(item.experience) for r in result.values() for item in r.evidence
        ]
    return log


async def main(folder: Path, reserve: bool) -> None:
    folder.mkdir()
    meta = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        core=version("cliste-core"),
        codecs=version("cliste-codecs"),
    )
    assert meta["core"] == meta["codecs"] == "0.3.1" and meta["threads"] == 2
    save(folder / "versions.json", meta)
    await train(folder, reserve)
    commit_choices(folder, reserve)
    committed = (folder / "choices.jsonl").read_text().splitlines()
    with (folder / "observations.jsonl").open("x") as log:
        for i, (case, line) in enumerate(zip(layouts(reserve), committed, strict=True)):
            decision = json.loads(line)["decisions"]
            order = ["trained", "both"] if i % 2 else ["both", "trained"]
            record = {arm: await execute(case["feeds"], decision, arm) for arm in order}
            print(
                json.dumps(dict(**case, **record), separators=(",", ":")),
                file=log,
                flush=True,
            )
            print("recorded", i + 1, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reserve", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.output, args.reserve))
