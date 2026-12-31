"""Replay each possible first judgment using the released credit arithmetic."""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path
import sys
from typing import Iterator

import torch
from cliste.core.credit import Grade, Reply, appraise, grade as feedback_grade

from task import CONTEXTS, Row, choose, requests
from verify import grade, index, lines, load


def replay(initial: dict[str, Reply], steps: list[Row]) -> Iterator[dict[str, int]]:
    # Override only the first reply. After one deterministic outcome the
    # critic's balance is nonzero. The evidence key cannot affect its sign.
    evidence = {code: [torch.tensor([float(i)])] for i, code in enumerate(CONTEXTS)}
    histories: dict[str, list[tuple[Reply, Grade | None]]] = {c: [] for c in CONTEXTS}
    reply = initial.copy()
    weights: dict[str, int] = {}
    for i, step in enumerate(steps, 1):
        code = step["cue"]
        histories[code].append(
            (reply[code], feedback_grade(reply[code], step["feedback"]))
        )
        advice = appraise(evidence[code], histories[code], seed=91)
        weights[code] = advice.value
        reply[code] = advice.reply
        if i % 4 == 0:
            yield weights.copy()


def sensitivity(folder: Path) -> None:
    log = load(folder / "trained.json")
    actual = {s["cue"]: s["reply"] for s in log["steps"][:4]}
    cases = []
    for row, plan in zip(
        lines(folder / "observations.jsonl"),
        lines(folder / "choices.jsonl"),
        strict=True,
    ):
        if row["world"] == "ordinary":
            cases.append(
                (
                    plan["menus"],
                    requests(row["feeds"]),
                    index(row, plan["decisions"], "both"),
                )
            )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([*CONTEXTS, "observed", "round", "answered", "reads", "wasted"])
    signs: tuple[Reply, Reply] = (-10, 1)
    for replies in product(signs, repeat=4):
        initial = dict(zip(CONTEXTS, replies, strict=True))
        for n, weights in enumerate(replay(initial, log["steps"]), 1):
            if initial == actual:
                assert weights == log["rounds"][n]["weights"]
            if n not in (1, 4, 11, 12):
                continue
            answered = reads = 0
            for menus, questions, evidence in cases:
                choices = [{"replay": choose(weights, menu)} for menu in menus]
                metrics = grade(questions, choices, "replay", evidence)["metrics"]
                answered += metrics["answered"]
                reads += metrics["reads"]
            writer.writerow(
                [*replies, int(initial == actual), n, answered, reads, reads - answered]
            )


if __name__ == "__main__":
    sensitivity(Path(sys.argv[1]))
