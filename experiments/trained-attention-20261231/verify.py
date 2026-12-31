"""Check commitments, provenance, grade actual requests, and replay simple controls."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import median
from typing import Any

from task import BODIES, WORLDS, Row, layouts, menus, policies, practice_set, requests


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def lines(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def index(record: Row, choices: list[Row], arm: str) -> dict[tuple[str, int], Row]:
    run = record[arm]
    writes = {(name, tick): event for name, tick, event in run["writes"]}
    expected = {(name, 102 + i) for i, step in enumerate(choices) for name in step[arm]}
    assert len(writes) == len(run["writes"]) == len(set(writes.values()))
    assert set(writes) == expected
    events = {(r["body"], r["tick"]): r for r in run["events"]}
    assert len(events) == len(run["events"])
    assert events.keys() <= writes.keys()
    for key, item in events.items():
        name, tick = key
        assert item["event"] == writes[key]
        assert (
            item["life"] == "body:" + name and item["session"] == run["sessions"][name]
        )
        assert item["frame"] == "probe"
        actual = record["feeds"][name][tick - 100]
        assert all(item[k] == actual[k] for k in ("bearing", "distance", "tick"))
    return events


def grade(
    questions: list[dict[str, int]],
    choices: list[Row],
    arm: str,
    evidence: dict[tuple[str, int], Row],
) -> Row:
    """No credit for selecting a source without the correct attached measurement."""
    metrics: Counter[str] = Counter()
    last = None
    previous_sole = None
    previous_ok = False
    ticks = []
    for tick, (ask, step) in enumerate(zip(questions, choices, strict=True), 102):
        chosen = step[arm]
        assert len(chosen) <= (2 if arm == "both" else 1)
        used = [
            body
            for body in chosen
            if body in ask
            and (body, tick) in evidence
            and evidence[body, tick]["distance"] == ask[body]
        ]
        metrics["ticks"] += 1
        metrics["asked"] += len(ask)
        metrics["ceiling"] += int(bool(ask))
        metrics["reads"] += len(chosen)
        metrics["answered"] += len(used)
        metrics["missed"] += len(ask) - len(used)
        metrics["wasted"] += len(chosen) - len(used)
        metrics["skips"] += int(not chosen)
        metrics["bad_skip"] += int(not chosen and bool(ask))
        metrics["neither"] += int(not ask)
        metrics["correct_skip"] += int(not chosen and not ask)
        metrics["conflicts"] += int(len(ask) == 2)
        metrics["sole"] += int(len(ask) == 1)
        metrics["sole_ok"] += int(len(ask) == 1 and bool(used))
        if len(ask) == 1:
            need = next(iter(ask))
            if previous_sole is not None and previous_sole != need:
                metrics["switch_needed"] += 1
                metrics["switch_ok"] += int(previous_ok and bool(used))
            previous_sole, previous_ok = need, bool(used)
        if len(chosen) == 1:
            metrics["switches"] += int(last is not None and last != chosen[0])
            last = chosen[0]
        ticks.append(used)
    return dict(metrics=dict(metrics), used=ticks)


def timing(samples: list[float]) -> Row:
    return dict(
        n=len(samples),
        median_ms=median(samples),
        p95_ms=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    )


def verify(folder: Path) -> tuple[list[Row], Row]:
    hashes = load(folder / "commitments.json")
    assert set(hashes) == {"choices.jsonl", "frozen.json"}
    for file, expected in hashes.items():
        assert hashlib.sha256((folder / file).read_bytes()).hexdigest() == expected
    values = load(folder / "frozen.json")
    train = load(folder / "practice.json")
    assert len(train) in (16, 48)
    reserve = len(train) == 48
    assert train == practice_set(12 if reserve else 4)
    scramble = [abs(r["distance"] - r["before"]) >= 300 for r in train]
    Random(71888).shuffle(scramble)
    practice_ranges = {r[k] for r in train for k in ("distance", "before")}
    arms = ["trained", "reversed"]
    if not reserve:
        arms.extend(["shuffled", "omit_10", "omit_01"])
    for arm in arms:
        path = folder / (arm + ".json")
        log = load(path)
        assert [s["i"] for s in log["steps"]] == [
            i for i, row in enumerate(train) if arm != "omit_" + row["cue"]
        ]
        assert log["rounds"][-1]["weights"] == log["restored"]["weights"] == values[arm]
        weights = {k: 0 for k in values[arm]}
        for step in log["steps"]:
            sample = train[step["i"]]
            assert sample["cue"] == step["cue"]
            assert step["selected"]["body"] == BODIES[0]
            assert step["reply"] in (1, -10)
            assert all(
                sample[k] == step["selected"][k]
                for k in ("distance", "tick", "bearing")
            )
            assert step["used"] == (abs(sample["distance"] - sample["before"]) >= 300)
            if arm in ("trained", "omit_10", "omit_01"):
                assert step["used"] == step["feedback"]
            if arm == "reversed":
                assert step["used"] != step["feedback"]
            if arm == "shuffled":
                assert step["feedback"] == scramble[step["i"]]
            code = step["cue"]
            weights[code] = weights[code] + 1 if step["reply"] == 1 else -10
        assert weights == values[arm]
    rows = lines(folder / "observations.jsonl")
    committed = lines(folder / "choices.jsonl")
    summary: Row = {w: {} for w in WORLDS}
    previous: dict[tuple[int, bool], Row] = {}
    results = []
    for case, record, plan in zip(layouts(reserve), rows, committed, strict=True):
        assert all(record[k] == v for k, v in case.items())
        options = menus(case)
        assert json.loads(json.dumps(options)) == plan["menus"]
        assert all(
            len(offer) == 2 and set(n for n, _ in offer) == set(BODIES)
            for offer in options
        )
        choices = plan["decisions"]
        assert choices == [policies(values, m, i) for i, m in enumerate(options)]
        for series in case["feeds"].values():
            assert not practice_ranges.intersection(r["distance"] for r in series)
            latest: dict[int, int] = {}
            for reading in series:
                a = reading["bearing"]
                assert reading["before"] == latest.get(a)
                latest[a] = reading["distance"]
        key = (case["seed"], case["exchange"])
        assert previous.setdefault(key, plan) == plan
        questions = requests(case["feeds"])
        all_events = index(record, choices, "both")
        chosen_events = index(record, choices, "trained")
        assert len(all_events) == 24
        detail = {}
        world = case["world"]
        for policy in choices[0]:
            found = chosen_events if policy == "trained" else all_events
            row = grade(questions, choices, policy, found)
            metrics = row["metrics"]
            detail[policy] = row
            group = summary[world].setdefault(policy, Counter())
            group.update(metrics)
        detail["trained"]["missing_native"] = len(record["trained"]["writes"]) - len(
            chosen_events
        )
        assert grade(questions, choices, "trained", {})["metrics"]["answered"] == 0
        results.append(
            dict(
                seed=case["seed"],
                exchange=case["exchange"],
                world=world,
                requests=questions,
                results=detail,
            )
        )
    timings = {}
    for arm in ("trained", "both"):
        times = [v for row in rows for v in row[arm]["admit_ms"]]
        timings[arm] = dict(
            recall=timing([row[arm]["recall_ms"] for row in rows]),
            admission=timing(times) if times else None,
            lost=sum(len(row[arm]["writes"]) - len(row[arm]["events"]) for row in rows),
        )
    return results, dict(worlds=summary, timing=timings)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    grades, report = verify(root)
    for name, data in (("grades.jsonl", grades), ("summary.json", [report])):
        target = root / name
        if target.exists():
            assert lines(target) == data
        else:
            with target.open("x") as out:
                for item in data:
                    print(json.dumps(item, separators=(",", ":")), file=out)
    for policy, stats in report["worlds"]["ordinary"].items():
        print(
            policy,
            stats["answered"],
            "/",
            stats["asked"],
            "from",
            stats["reads"],
            "reads",
        )
