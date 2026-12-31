"""Make a self-contained display of the second run without recomputing decisions."""

import json
from pathlib import Path
from task import BODIES
from verify import Row, lines, load

ROOT = Path(__file__).parent / "run-02"
ARMS = ("round_4", "trained", "critic_1", "transition", "skala", "reversed", "both")


def display_data() -> Row:
    worlds = load(ROOT / "summary.json")["worlds"]
    totals = {
        name: {
            policy: [scores[policy][k] for k in ("answered", "asked", "reads")]
            for policy in ARMS
        }
        for name, scores in worlds.items()
    }
    cases = []
    for plan, record in zip(
        lines(ROOT / "choices.jsonl"), lines(ROOT / "grades.jsonl"), strict=True
    ):
        ticks = []
        for i, (menu, decision) in enumerate(
            zip(plan["menus"], plan["decisions"], strict=True)
        ):
            codes = dict(menu)
            ticks.append(
                dict(
                    preview=[codes[name] for name in BODIES],
                    asked=[record["requests"][i].get(name) for name in BODIES],
                    choices=[[BODIES.index(n) for n in decision[a]] for a in ARMS],
                    answers=[len(record["results"][a]["used"][i]) for a in ARMS],
                )
            )
        cases.append(
            dict(
                seed=record["seed"],
                swap=record["exchange"],
                world=record["world"],
                ticks=ticks,
            )
        )
    return dict(totals=totals, cases=cases, arms=ARMS)


if __name__ == "__main__":
    page = Path(__file__).with_name("report.template.html").read_text()
    print(
        page.replace("/*DATA*/null", json.dumps(display_data(), separators=(",", ":"))),
        end="",
    )
