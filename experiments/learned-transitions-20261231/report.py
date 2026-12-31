"""Render the preregistered paired comparisons without any inference at display time."""

from __future__ import annotations

from pathlib import Path
import json
import csv
from typing import Any

ROOT = Path(__file__).resolve().parent


def read(root: Path) -> dict[str, dict[str, list[int]]]:
    data: dict[str, dict[str, list[int]]] = {}
    with (root / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            entry = data.setdefault(row["condition"], {})
            entry[row["policy"]] = [int(row[k]) for k in ("correct", "focal")]
            entry["moderate"] = [int(row["moderate"]), 0]
    return data


def render() -> str:
    data: dict[str, Any] = {}
    for trial in ("02", "03"):
        data[trial] = read(ROOT / f"run-{trial}")
    template = (ROOT / "display.html.in").read_text()
    return template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    print(render(), end="")
