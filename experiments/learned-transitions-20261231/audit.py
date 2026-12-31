"""Independent grading of fixed choices and predictions. Standard library only."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from typing import Any

from worlds import FAMILIES, RESERVE, N, cases_for

Row = dict[str, Any]


def load(root: Path, name: str) -> Row:
    return json.loads((root / (name + ".json")).read_text())


def records(root: Path, name: str) -> dict[str, Row]:
    rows = [
        json.loads(row) for row in (root / (name + ".jsonl")).read_text().splitlines()
    ]
    data = {row["kind"]: row for row in rows}
    assert len(data) == len(rows)
    return data


def check_files(root: Path) -> None:
    for info, expected in (
        ("selected", {"frozen.json", "history.jsonl", "choices.jsonl"}),
        ("predicted", {"selected.json", "readings.jsonl", "predictions.jsonl"}),
        ("frozen", None),
    ):
        hashes = load(root, info)
        if expected is None:
            hashes = hashes["weights"]
        else:
            assert set(hashes) == expected
        for file, digest in hashes.items():
            assert sha256((root / file).read_bytes()).hexdigest() == digest


def compare(
    plans: Row, forecasts: Row, truth: Row, reports: Row, size: int
) -> list[Row]:
    """Every hit must use exactly the reading that was committed in advance."""
    summaries = []
    assert plans.keys() == forecasts.keys()
    for name, plan in plans.items():
        n = focal = right = wins = losses = moderate = ties = on_focal = 0
        for scores, pick, read, y, offers, target, slot in zip(
            plan["values"],
            plan["pick"],
            forecasts[name]["read"],
            forecasts[name]["forecast"],
            reports["reports"],
            truth["after"],
            truth["focal"],
            strict=True,
        ):
            assert len(scores) == len(offers) == 2
            assert pick == int(scores[1] > scores[0])
            assert read == offers[pick] and 0 <= y < size
            hit = y == target
            reference = offers[1 - slot] == target
            n += 1
            right += hit
            focal += pick == slot
            on_focal += hit and pick == slot
            wins += hit and not reference
            losses += reference and not hit
            moderate += reference
            ties += scores[0] == scores[1]
        assert n == N and right - moderate == wins - losses
        summaries.append(
            dict(
                condition=truth["kind"],
                policy=name,
                n=n,
                focal=focal,
                correct=right,
                correct_on_focal=on_focal,
                moderate=moderate,
                wins=wins,
                losses=losses,
                ties=ties,
            )
        )
    return summaries


def grade(root: Path) -> str:
    check_files(root)
    manifest = load(root, "frozen")
    extended = manifest["steps"] == 6000
    reserve = manifest["seeds"] == [461, 462]
    families = RESERVE if reserve else FAMILIES
    files = [
        records(root, name)
        for name in ("history", "choices", "readings", "predictions", "truth")
    ]
    for data in files:
        assert list(data) == [kind for names in families.values() for kind in names]
    summary = []
    for k, names in families.items():
        raw = cases_for(k, reserve, extended)
        for name in names:
            history, choices, reports, forecasts, truth = (file[name] for file in files)
            assert (
                history["size"] == k
                and len(history["past"]) == len(history["start"]) == N
            )
            for i, case in enumerate(raw):
                *prior, last = case[name]
                assert history["past"][i] == [e[:4] for e in prior]
                assert [
                    history["start"][i],
                    *reports["reports"][i],
                    truth["after"][i],
                    truth["focal"][i],
                ] == last
            summary.extend(
                compare(choices["arms"], forecasts["arms"], truth, reports, k)
            )
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    return f.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    print(grade(parser.parse_args().root), end="")
