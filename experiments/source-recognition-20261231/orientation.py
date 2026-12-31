"""Post-hoc diagnostic. Can known geometry alone fit either mounting?"""

from __future__ import annotations

import csv
from io import StringIO
import json
from pathlib import Path

from experiment import inputs, observed
from reader import MAX_ERROR, columns
from reliefs import SETUPS
from score import grade


def report(root: Path) -> str:
    graded, _ = grade(root)
    training = observed(root)[:2]
    decisions = [
        json.loads(s) for s in (root / "decisions.jsonl").read_text().splitlines()
    ]
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "setup",
            "gallery",
            "query",
            "direct",
            "reflected",
            "union",
            "expected",
            "decision",
        ]
    )
    for i, g in enumerate(graded):
        data = decisions[i // 6]["queries"][i % 6]["decisions"]
        direct = data["direct"]["compatible"]
        reflected = data["reflected"]["compatible"]
        compatible = sorted(set(direct + reflected))
        expected = g["expected"]
        if len(compatible) > 1:
            verdict = "ambiguous"
        elif not compatible:
            verdict = "correct_absence" if expected is None else "miss"
        else:
            verdict = "hit" if expected == compatible[0] else "wrong_link"
        writer.writerow(
            [
                g["mount"],
                g["batch"],
                g["index"],
                direct,
                reflected,
                compatible,
                expected,
                verdict,
            ]
        )
    for s, record in zip(SETUPS, training, strict=True):
        train = inputs(record)
        depths = 360 - 10 * columns(train["images"])
        errors = {
            name: abs(p - train["ranges"]).max(axis=1)
            for name, p in (("direct", depths), ("reflected", depths[:, ::-1]))
        }
        # Select with pair zero only. Count ambiguous training views separately
        # to check how much the result depends on the first profile.
        viable = [name for name, e in errors.items() if e[0] <= MAX_ERROR]
        assert len(viable) == 1
        assert sorted(e[0] for e in errors.values()) == [8, 48]
        assert (
            sum((errors["direct"] <= MAX_ERROR) & (errors["reflected"] <= MAX_ERROR))
            == 4
        )
        for i, g in enumerate(graded):
            if g["mount"] == s:
                picked = decisions[i // 6]["queries"][i % 6]["decisions"][viable[0]]
                assert picked["pick"] == g["expected"] and picked["status"] in (
                    "match",
                    "absent",
                )
    return out.getvalue()


if __name__ == "__main__":
    print(report(Path(__file__).parent / "run-01"), end="")
