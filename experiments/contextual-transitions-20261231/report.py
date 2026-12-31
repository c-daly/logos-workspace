"""A descriptive check for the same reading, plus a local explorable display."""

from __future__ import annotations

from pathlib import Path
import csv
import io
import json
import argparse
from typing import Any

from scenes import POINTS
from score import rows

HERE = Path(__file__).parent
ROOT = HERE / "run-01"
MODELS = (
    "temporal-811",
    "temporal-812",
    "filtered-461",
    "filtered-462",
    "raw-461",
    "raw-462",
    "unordered",
    "discounted",
    "last-8",
    "no_start-812",
    "backwards-812",
)


def compute(root: Path) -> tuple[str, str]:
    d = {
        name: rows(root, name)
        for name in ("past", "choices", "forecasts", "truth", "offers")
    }
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        ["observations", "policy", "both_read_focal", "both_right_using_focal"]
    )
    summary = {
        (r["scene"], r["policy"]): r
        for r in csv.DictReader((root / "scores.csv").read_text().splitlines())
    }
    plot: dict[str, Any] = {}
    for n in POINTS:
        scene = f"local_{n}"
        a, b = (scene + "/0", scene + "/1")
        assert d["past"][a]["history"] == d["past"][b]["history"]
        cases = []
        scores = {}
        for name in d["choices"][a]["arms"]:
            ps = [d["choices"][key]["arms"][name]["pick"] for key in (a, b)]
            ys = [d["forecasts"][key]["arms"][name]["forecast"] for key in (a, b)]
            exposed = correct = 0
            for i, slot in enumerate(d["truth"][a]["slot"]):
                if ps[0][i] != slot or ps[1][i] != slot:
                    continue
                assert (
                    d["offers"][a]["offers"][i][slot]
                    == d["offers"][b]["offers"][i][slot]
                )
                assert d["truth"][a]["truth"][i] != d["truth"][b]["truth"][i]
                exposed += 1
                correct += int(
                    ys[0][i] == d["truth"][a]["truth"][i]
                    and ys[1][i] == d["truth"][b]["truth"][i]
                )
            out.writerow([n, name, exposed, correct])
            if name in MODELS:
                r = summary[scene, name]
                scores[name] = [
                    int(r[f]) for f in ("first_hits", "second_hits", "both")
                ] + [correct, exposed]
        for i in range(16):
            slot = d["truth"][a]["slot"][i]
            pair = []
            for key in (a, b):
                start = d["past"][key]["start"][i]
                past = [
                    int(h[slot + 1] == h[3])
                    for h in d["past"][key]["history"][i]
                    if h[0] == start
                ]
                assert len(past) == 24
                actions = {}
                for name in MODELS:
                    decision = d["choices"][key]["arms"][name]["pick"][i]
                    response = d["forecasts"][key]["arms"][name]
                    actions[name] = [
                        int(decision == slot),
                        response["signal"][i],
                        response["forecast"][i],
                    ]
                pair.append(
                    dict(
                        start=start,
                        past=past,
                        actions=actions,
                        target=d["truth"][key]["truth"][i],
                    )
                )
            cases.append(pair)
        plot[str(n)] = dict(cases=cases, scores=scores)
    data = json.dumps(plot, separators=(",", ":"))
    return stream.getvalue(), (HERE / "template.html.in").read_text().replace(
        "/*DATA*/null", data
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", choices=("csv", "html"))
    mode = parser.parse_args().output
    print(compute(ROOT)[int(mode == "html")], end="")
