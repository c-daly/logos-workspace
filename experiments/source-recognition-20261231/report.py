"""Offline replay of the strip, actual camera occupancy and committed choices."""

import json
from pathlib import Path
from experiment import inputs, observed
from reliefs import Row
from score import grade

HERE = Path(__file__).parent
ROOT = HERE / "run-01"


def render() -> str:
    grades, _ = grade(ROOT)
    plans = [
        json.loads(row) for row in (ROOT / "decisions.jsonl").read_text().splitlines()
    ]
    records = observed(ROOT)[2:]
    data: list[Row] = []
    for i, (record, plan) in enumerate(zip(records, plans, strict=True)):
        inputs_for_gallery = inputs(record)
        samples = []
        for j, query in enumerate(plan["queries"]):
            checked = grades[6 * i + j]
            scores = {}
            for name in (
                "paired",
                "left",
                "right",
                "swapped",
                "scrambled",
                "direct",
                "reflected",
            ):
                step = query["decisions"][name]
                scores[name] = dict(
                    compatible=step["compatible"],
                    error=[round(x, 2) for x in step["error"]],
                )
            scores["either"] = dict(
                compatible=sorted(
                    set(
                        scores["direct"]["compatible"]
                        + scores["reflected"]["compatible"]
                    )
                ),
                error=[
                    min(x, y)
                    for x, y in zip(
                        scores["direct"]["error"],
                        scores["reflected"]["error"],
                        strict=True,
                    )
                ],
            )
            target = checked["expected_light"]
            samples.append(
                dict(
                    readings=inputs_for_gallery["ranges"][j],
                    expected=checked["expected"],
                    light=target["lux"] if target else None,
                    scores=scores,
                )
            )
        data.append(dict(images=inputs_for_gallery["images"], samples=samples))
    return (
        (HERE / "template.html.in")
        .read_text()
        .replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    print(render(), end="")
