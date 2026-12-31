"""Independent checks using the full native control instead of the generator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

from score import analyze

Row = dict[str, Any]


def measurements(items: list[Row]) -> dict[int, tuple[int, int]]:
    result = {v["tick"]: (v["bearing"], v["distance"]) for v in items}
    assert len(result) == len(items)
    return result


def offline(stream: dict[int, tuple[int, int]], policy: str) -> list[int]:
    """Rank a completed series from scratch, without calling the tested buffer."""
    reference = dict([stream[100], stream[101]])
    split = sum(reference.values()) / 2
    history = reference.copy()
    scores = {}
    for t in range(102, 114):
        a, d = stream[t]
        scores[t] = {
            "recent": 0,
            "jump": abs(d - stream[t - 1][1]),
            "bearing": abs(d - reference[a]),
            "switch": int((d - split) * (reference[a] - split) < 0),
            "transition": int((d - split) * (history[a] - split) < 0),
        }[policy]
        history[a] = d
    order = sorted(scores, key=lambda t: (scores[t], t))
    return sorted(order[-4:])


def verify(path: Path) -> list[Row]:
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    grades, _ = analyze(path)
    snapshots = {}
    for row in raw:
        if row["policy"] == "all":
            values = measurements(row["evidence"])
            assert set(values) == set(range(100, 114))
            snapshots[row["seed"], str(row["swap"])] = values

    results = []
    for row, g in zip(raw, grades, strict=True):
        key = (row["seed"], str(row["swap"]))
        source = snapshots[key]
        normal = snapshots[row["seed"], "None"]
        assert sorted(x[1] for x in source.values()) == sorted(
            x[1] for x in normal.values()
        )
        assert sorted(t for t in source if source[t] != normal[t]) == g["changed"]
        for t, value in measurements(row["evidence"]).items():
            assert value == source[t]
        if row["policy"] != "all":
            assert offline(source, row["policy"]) == g["admitted"]
        changed = g["changed"]
        pairs = [changed[i : i + 2] for i in range(0, len(changed), 2)]
        retained = [int(set(pair) <= set(g["revised"])) for pair in pairs]
        results.append(
            dict(
                run=path.parent.name,
                seed=g["seed"],
                body=g["body"],
                changes=len(pairs),
                policy=g["policy"],
                recovered=len(g["revised"]),
                routine=len(g["maintained"]),
                unknown=len(g["abstained"]),
                wrong=len(g["wrong"]),
                first=retained[0] if retained else "",
                second=retained[1] if len(retained) == 2 else "",
                possible_follow_ups=len(g["follow_up"]),
                resolved=g["resolved"],
                tick_ms=round(sum(row["tick_ms"]) / 12, 3),
                deferred_ms=round(row["flush_ms"] + row["recall_ms"], 3),
                journal_bytes=row["journal_bytes"],
            )
        )
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    records = [r for f in sys.argv[1:] for r in verify(Path(f) / "cases.jsonl")]
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
