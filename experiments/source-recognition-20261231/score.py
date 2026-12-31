"""Grade sealed numeric predictions using the hidden layouts and linked observations."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

from experiment import digest, dump, observed
from reliefs import BODIES, SETUPS, Row, scene_batch


def audit(batch: Row, data: Row) -> None:
    assert data["generic"] == dict.fromkeys(BODIES, "supported")
    assert data["exact"] == dict(zip(BODIES, ("supported", "no_match"), strict=True))
    assert (data["mount"], data["batch"]) == (batch["mount"], batch["batch"])
    times = []
    for body, base in zip(BODIES, (100, 700), strict=True):
        frames = batch["frames"][body]
        events = data["events"][body]
        assert len(set(e["session"] for e in events)) == 1
        times.append(set(e["capture"] for e in events))
        for i, (source, event) in enumerate(zip(frames, events, strict=True)):
            assert event["life"] == "body:" + body and event["capture"] == base + i
            assert set(source) == set(event["samples"])
            for key, raw in source.items():
                sample = event["samples"][key]
                assert (
                    sample["status"] == "present" and sample["capture_time"] == base + i
                )
                assert sample["value"] == raw
    assert times[0].isdisjoint(times[1])


def answer(pick: int | None, events: list[Row]) -> Row | None:
    if pick is None:
        return None
    event = events[pick]
    return dict(event=event["event"], lux=event["samples"]["illuminance"]["value"][0])


def credit(selected: Row | None, expected: Row | None) -> bool:
    return bool(expected is not None and selected == expected)


def grade(folder: Path) -> tuple[list[Row], Row]:
    seals = json.loads((folder / "committed.json").read_text())
    assert set(seals) == {"observations.jsonl", "weights.json", "decisions.jsonl"}
    for file, h in seals.items():
        assert digest(folder / file) == h
    records = observed(folder)
    assert len(records) == 34
    events = [
        item for row in records for series in row["events"].values() for item in series
    ]
    assert len(events) == len({e["event"] for e in events}) == 512
    assert len({e["session"] for e in events}) == 68
    for setup, training in zip(SETUPS, records[:2], strict=True):
        audit(scene_batch(setup, -1), training)
    decisions = [
        json.loads(line)
        for line in (folder / "decisions.jsonl").read_text().splitlines()
    ]
    totals: Row = {s: {} for s in SETUPS}
    graded = []
    for j, (record, plan) in enumerate(zip(records[2:], decisions, strict=True)):
        setup = SETUPS[j % 2]
        batch = scene_batch(setup, j // 2)
        audit(batch, record)
        assert (plan["mount"], plan["batch"]) == (setup, j // 2)
        gallery = record["events"][BODIES[1]]
        assert sorted(e["samples"]["illuminance"]["value"][0] for e in gallery) == [
            25,
            25,
            90,
            90,
        ]
        for index, (profile, correct, query) in enumerate(
            zip(batch["profiles"], batch["truth"], plan["queries"], strict=True)
        ):
            truth = answer(correct, gallery)
            assert [i for i, p in enumerate(batch["gallery"]) if p == profile] == (
                [] if correct is None else [correct]
            )
            if truth is not None:
                assert not credit(dict(event="other", lux=truth["lux"]), truth)
                assert not credit(
                    dict(event=truth["event"], lux=115 - truth["lux"]), truth
                )
            replies = {}
            for name, decision in query["decisions"].items():
                stats = totals[setup].setdefault(name, Counter())
                pick = decision["pick"]
                state = decision["status"]
                found = answer(pick, gallery)
                hit = credit(found, truth)
                assert (pick is not None) == (state == "match")
                assert hit == (pick is not None and pick == correct)
                stats["present" if truth else "absent"] += 1
                stats["matched"] += hit
                stats["wrong_link"] += pick is not None and not hit
                stats["rejected_absent"] += truth is None and state == "absent"
                stats["ambiguous_present"] += truth is not None and state == "ambiguous"
                stats["ambiguous_absent"] += truth is None and state == "ambiguous"
                stats["missed_present"] += truth is not None and state == "absent"
                stats["unavailable"] += state == "unavailable"
                stats["correct_light_value"] += bool(
                    found and truth and found["lux"] == truth["lux"]
                )
                stats["grounded_light"] += hit
                replies[name] = found
            graded.append(
                dict(
                    mount=setup,
                    batch=j // 2,
                    index=index,
                    profile=list(profile),
                    gallery=[list(p) for p in batch["gallery"]],
                    expected=correct,
                    expected_light=truth,
                    answers=replies,
                )
            )
    return graded, totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    grades, summary = grade(folder)
    for name, data in (("grades.jsonl", grades), ("summary.json", [summary])):
        path = folder / name
        if path.exists():
            assert [json.loads(line) for line in path.read_text().splitlines()] == data
        else:
            with path.open("x") as f:
                for item in data:
                    print(dump(item), file=f)
    print(
        "mount policy matched rejected_absent wrong_link ambiguous_present ambiguous_absent missed_present unavailable correct_light_value"
    )
    for mount, policies in summary.items():
        for key, s in policies.items():
            print(
                mount,
                key,
                *[
                    s[m]
                    for m in (
                        "matched",
                        "rejected_absent",
                        "wrong_link",
                        "ambiguous_present",
                        "ambiguous_absent",
                        "missed_present",
                        "unavailable",
                        "correct_light_value",
                    )
                ],
            )
