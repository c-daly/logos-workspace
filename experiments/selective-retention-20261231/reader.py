"""External decision rule. Its entire input is the evidence message on stdin."""

from __future__ import annotations

import json
import sys
from typing import Any


def decide(source: str, evidence: list[dict[str, Any]], ticks: list[int]) -> list[str]:
    """Compare each later reading to the midpoint of the two recovered anchors."""
    seen: dict[int, list[dict[str, Any]]] = {}
    for observation in evidence:
        if observation["body"] == source and observation["life"] == "body:" + source:
            seen.setdefault(observation["tick"], []).append(observation)
    unique = {t: group[0] for t, group in seen.items() if len(group) == 1}
    refs = {
        unique[t]["bearing"]: unique[t]["distance"] for t in (100, 101) if t in unique
    }
    if len(refs) != 2 or len(set(refs.values())) != 2:
        return ["unknown"] * len(ticks)
    midpoint = sum(refs.values()) / 2
    answers = []
    for tick in ticks:
        item = unique.get(tick)
        if item is None or item["bearing"] not in refs or item["distance"] == midpoint:
            answers.append("unknown")
            continue
        original = refs[item["bearing"]] < midpoint
        current = item["distance"] < midpoint
        answers.append("maintain" if original == current else "revise")
    return answers


if __name__ == "__main__":
    print(json.dumps(decide(**json.load(sys.stdin))))
