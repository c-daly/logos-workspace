"""Paired scores computed from committed choices and forecasts using the standard library."""

from __future__ import annotations
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from math import sqrt
from pathlib import Path

from scenes import blocks, GROUPS, N, Row


def rows(folder: Path, name: str) -> dict[str, Row]:
    with gzip.open(folder / (name + ".jsonl.gz"), "rt") as stream:
        data = [json.loads(line) for line in stream]
    index = {row["label"]: row for row in data}
    assert len(index) == len(data)
    return index


def grade(
    history: Row, choices: Row, offers: Row, results: Row, target: Row
) -> dict[str, Row]:
    assert (
        history["label"]
        == choices["label"]
        == offers["label"]
        == results["label"]
        == target["label"]
    )
    totals = {}
    slot = target["slot"]
    truth = target["truth"]
    assert len(slot) == len(truth) == N
    assert set(choices["arms"]) == set(results["arms"])
    for name, plan in choices["arms"].items():
        prediction = results["arms"][name]
        hits = []
        acted = []
        for values, index, signal, outcome, offered, wanted, side in zip(
            plan["value"],
            plan["pick"],
            prediction["signal"],
            prediction["forecast"],
            offers["offers"],
            truth,
            slot,
            strict=True,
        ):
            assert len(offered) == len(values) == 2 and index == int(
                values[1] > values[0]
            )
            assert signal == offered[index] and 0 <= outcome < history["size"]
            hits.append(wanted == outcome)
            acted.append(index == side)
        totals[name] = dict(hit=hits, focal=acted)
    totals["alternative"] = dict(
        hit=[
            r[1 - s] == y for r, s, y in zip(offers["offers"], slot, truth, strict=True)
        ],
        focal=[False] * N,
    )
    return totals


def difference(a: list[bool], b: list[bool]) -> Row:
    assert len(a) == len(b) == N
    v = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
    wins = v.count(1)
    losses = v.count(-1)
    mean = (wins - losses) / N
    se = sqrt(((wins + losses) - N * mean**2) / (N * (N - 1)))
    return dict(
        wins=wins,
        losses=losses,
        delta_pp=round(100 * mean, 2),
        low_pp=round(100 * (mean - 1.96 * se), 2),
        high_pp=round(100 * (mean + 1.96 * se), 2),
    )


def as_csv(data: list[Row]) -> str:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return stream.getvalue()


def measure(folder: Path) -> tuple[str, str]:
    for manifest in ("selected", "predicted", "frozen"):
        info = json.loads((folder / (manifest + ".json")).read_text())
        for path, digest in info.get("weights", info).items():
            assert sha256((folder / path).read_bytes()).hexdigest() == digest
    data = {
        stage: rows(folder, stage)
        for stage in ("past", "choices", "offers", "forecasts", "truth")
    }
    for field in ("past", "offers", "truth"):
        assert list(data[field].values()) == list(blocks(field))
    assert all(list(d) == list(data["past"]) for d in data.values())
    graded = {
        label: grade(*(d[label] for d in data.values())) for label in data["past"]
    }
    result = []
    deltas = []
    for group in GROUPS:
        a = graded[group + "/0"]
        b = graded.get(group + "/1")
        for name, p in a.items():
            t = p["hit"]
            picks = p["focal"]
            q = b[name] if b else None
            pair = [x and y for x, y in zip(t, q["hit"], strict=True)] if q else []
            p["both"] = pair
            result.append(
                dict(
                    scene=group,
                    policy=name,
                    cases=N,
                    first_hits=sum(t),
                    second_hits=sum(q["hit"]) if q else "",
                    both=sum(pair) if q else "",
                    first_reads=sum(picks),
                    second_reads=sum(q["focal"]) if q else "",
                    switched=(
                        sum(u != v for u, v in zip(picks, q["focal"], strict=True))
                        if q
                        else ""
                    ),
                    both_best=(
                        sum(u and not v for u, v in zip(picks, q["focal"], strict=True))
                        if group == "crossed" and q
                        else ""
                    ),
                )
            )
        for seed in (811, 812):
            key = f"temporal-{seed}"
            for control, other in a.items():
                if control == key:
                    continue
                for metric in ("hit", "both") if b else ("hit",):
                    deltas.append(
                        dict(
                            scene=group,
                            model=key,
                            comparison=control,
                            metric=metric,
                            **difference(a[key][metric], other[metric]),
                        )
                    )
            if b and group.startswith("local_"):
                deltas.append(
                    dict(
                        scene=group,
                        model=key,
                        comparison="common",
                        metric="unaffected",
                        **difference(b[key]["hit"], graded["common/1"][key]["hit"]),
                    )
                )
    return as_csv(result), as_csv(deltas)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    for name, report in zip(("scores", "differences"), measure(folder), strict=True):
        path = folder / (name + ".csv")
        if path.exists():
            assert path.read_text() == report
        else:
            with path.open("x") as f:
                f.write(report)
