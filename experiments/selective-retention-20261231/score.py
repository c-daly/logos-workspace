"""Grade recorded answers after the fact. No native dependencies or result lookup."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from reader import decide
from stream import BODIES, POLICIES, RESERVE, SIZE, TICKS, Reading, captures, schedule

Row = dict[str, Any]


def check(
    actual: Row, expected: Reading, body: str, session: str, event_id: str | None = None
) -> None:
    """An intact ID cannot stand in for the value attached to that exact occasion."""
    assert actual["session"] == session
    assert actual["body"] == body and actual["life"] == "body:" + body
    assert actual["frame"] == "probe"
    assert [actual[k] for k in ("tick", "bearing", "distance")] == expected.values()
    if event_id is not None:
        assert actual["event"] == event_id


def grade(row: Row) -> Row:
    seed, source, swap = row["seed"], row["peripheral"], row["swap"]
    side = BODIES.index(source)
    other = BODIES[1 - side]
    inputs = list(captures(seed, side, swap))
    focus = list(captures(seed, 1 - side, None))
    control = list(captures(seed, side, None))
    # Grade the planned intervention, independently of the reader's midpoint.
    pairs = [] if swap is None else swap if isinstance(swap, list) else [swap]
    changed = {102 + 2 * p + offset for p in pairs for offset in (0, 1)}
    assert {r.tick for r, c in zip(inputs, control, strict=True) if r != c} == changed
    assert [r.bearing for r in inputs] == [r.bearing for r in control]
    assert sorted(r.distance for r in inputs) == sorted(r.distance for r in control)
    session = row["sessions"][source]
    assert session != row["sessions"][other]
    for stream, name in ((inputs, source), (focus, other)):
        for item, original in zip(row["calibration"][name], stream[:2], strict=True):
            check(item, original, name, row["sessions"][name])
    for item, original in zip(row["foreground"], focus[2:], strict=True):
        check(item, original, other, row["sessions"][other])
    for anchor in inputs[:2]:
        assert row["initial"][str(anchor.bearing)] == (
            "near" if anchor.distance < 500 else "far"
        )

    kept = dict(row["kept"])
    limit = 12 if row["policy"] == "all" else SIZE
    assert len(row["kept"]) == len(kept) == 2 + limit
    assert len(set(kept.values())) == len(kept)
    assert list(kept) == sorted(kept) and {100, 101} <= set(kept)
    assert row["absent"] == "no_match" and row["closed"] == "unavailable"
    evidence = row["evidence"]
    seen = {item["tick"]: item for item in evidence}
    assert len(seen) == len(evidence)
    assert seen.keys() <= kept.keys()
    for tick, item in seen.items():
        check(item, inputs[tick - 100], source, session, kept[tick])

    probes = [*TICKS, 114]
    answers = row["decisions"]
    assert len(answers) == len(probes) and answers[-1] == "unknown"
    blank = ["unknown"] * len(probes)
    assert answers == decide(source, evidence[::-1], probes)
    assert decide(source, [], probes) == blank
    assert decide(source, [e for e in evidence if e["tick"] >= 102], probes) == blank
    distractors = row["calibration"][other] + row["foreground"]
    assert decide(source, distractors, probes) == blank
    assert decide(source, distractors + evidence, probes) == answers

    revised, maintained, abstained, wrong = set(), set(), set(), set()
    for t, reply in zip(TICKS, answers[:-1], strict=True):
        if reply == "unknown":
            abstained.add(t)
        elif t not in seen or reply != ("revise" if t in changed else "maintain"):
            wrong.add(t)
        elif t in changed:
            revised.add(t)
        else:
            maintained.add(t)

    # Intervene on the two ranges without touching their order, times or IDs.
    # The correct answer should switch while ID-only answers would stay put.
    flipped = 0
    if changed and changed <= seen.keys():
        replaced = [
            dict(e, distance=control[e["tick"] - 100].distance) for e in evidence
        ]
        for t in changed:
            assert seen[t]["distance"] != control[t - 100].distance
            assert (
                next(e for e in replaced if e["tick"] == t)["event"] == seen[t]["event"]
            )
        alt = decide(source, replaced, probes)
        flipped = sum(
            answers[t - 102] == "revise" and alt[t - 102] == "maintain" for t in changed
        )
        assert all(answers[t - 102] == alt[t - 102] for t in TICKS if t not in changed)

    follow = {}
    for t in sorted(changed):
        after = next(
            (x for x in inputs if x.tick > t and x.bearing == inputs[t - 100].bearing),
            None,
        )
        if after:
            assert after.tick not in changed
            follow[t] = after.tick
    return dict(
        seed=seed,
        policy=row["policy"],
        body=source,
        changed=sorted(changed),
        admitted=sorted(set(kept) & set(TICKS)),
        missing_native=sorted(kept.keys() - seen.keys()),
        native=row["status"],
        recovered=len(evidence),
        revised=sorted(revised),
        maintained=sorted(maintained),
        abstained=sorted(abstained),
        wrong=sorted(wrong),
        follow_up=follow,
        resolved=sum(t in revised and u in maintained for t, u in follow.items()),
        flipped=flipped,
    )


def distribution(values: list[float]) -> Row:
    return dict(
        n=len(values),
        median=round(median(values), 4),
        p95=sorted(values)[ceil(0.95 * len(values)) - 1],
    )


def summarize(rows: list[Row], grades: list[Row]) -> Row:
    changed = [g for g in grades if g["changed"]]
    counts = {
        key: sum(len(g[key]) for g in grades)
        for key in (
            "revised",
            "maintained",
            "abstained",
            "wrong",
            "missing_native",
            "follow_up",
        )
    }
    timing = {
        key: distribution([v for r in rows for v in r[key]])
        for key in ("focus_ms", "tick_ms", "select_ms")
    }
    for key in ("flush_ms", "recall_ms", "journal_bytes", "checkpoint_bytes"):
        timing[key] = distribution([r[key] for r in rows])
    timing["delayed_ms"] = distribution([r["flush_ms"] + r["recall_ms"] for r in rows])
    timing["total_ms"] = distribution(
        [sum(r["tick_ms"]) + r["flush_ms"] + r["recall_ms"] for r in rows]
    )
    return dict(
        **counts,
        completed=[g["seed"] for g in changed if g["revised"] == g["changed"]],
        routine_in_changed=sum(len(g["maintained"]) for g in changed),
        resolved=sum(g["resolved"] for g in changed),
        flipped=sum(g["flipped"] for g in changed),
        status=dict(Counter(g["native"] for g in grades)),
        recovered=sum(g["recovered"] for g in grades),
        measures=timing,
    )


def analyze(path: Path) -> tuple[list[Row], Row]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    reserve = rows[0]["seed"] == 64200
    for row, case in zip(rows, schedule(reserve), strict=True):
        assert (
            row["seed"],
            row["swap"],
            BODIES.index(row["peripheral"]),
            row["policy"],
        ) == case
    grades = [grade(row) for row in rows]
    if reserve:
        by_condition: Row = {}
        for count, label in [(0, "routine"), (2, "single"), (4, "double")]:
            by_condition[label] = {}
            for policy in RESERVE:
                selection = [
                    (r, g)
                    for r, g in zip(rows, grades, strict=True)
                    if len(g["changed"]) == count and g["policy"] == policy
                ]
                assert len(selection) == 8
                group_rows, group_grades = zip(*selection, strict=True)
                by_condition[label][policy] = summarize(
                    list(group_rows), list(group_grades)
                )
        return grades, by_condition
    summary = {
        policy: summarize(
            [r for r in rows if r["policy"] == policy],
            [g for g in grades if g["policy"] == policy],
        )
        for policy in POLICIES
    }
    return grades, summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    per_case, results = analyze(args.directory / "cases.jsonl")
    print(json.dumps(results, indent=2))
    if (args.directory / "grades.jsonl").exists():
        assert [
            json.loads(s)
            for s in (args.directory / "grades.jsonl").read_text().splitlines()
        ] == json.loads(json.dumps(per_case))
        assert json.loads((args.directory / "summary.json").read_text()) == results
    else:
        with (args.directory / "grades.jsonl").open("x") as out:
            for record in per_case:
                print(json.dumps(record), file=out)
        with (args.directory / "summary.json").open("x") as out:
            print(json.dumps(results, indent=2), file=out)
