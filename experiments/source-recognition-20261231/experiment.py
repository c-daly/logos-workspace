"""Fit on aligned exposure, freeze calibration, commit choices before scoring."""

from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from reliefs import BODIES, SETUPS, Row


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def dump(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def inputs(record: Row) -> Row:
    events = record["events"]
    return dict(
        ranges=[r["samples"]["range_strip"]["value"] for r in events[BODIES[0]]],
        images=[r["samples"]["silhouette"]["value"] for r in events[BODIES[1]]],
    )


def run_reader(tasks: list[Row]) -> list[Row]:
    # Communicate tensors as numeric arrays. Isolated Python skips project imports.
    program = Path(__file__).with_name("reader.py").resolve()
    with TemporaryDirectory() as cwd:
        p = subprocess.run(
            [sys.executable, "-I", "-B", str(program)],
            cwd=cwd,
            input="".join(dump(t) + "\n" for t in tasks),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
    replies = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(replies) == len(tasks)
    return replies


def observed(folder: Path) -> list[Row]:
    path = folder / "observations.jsonl"
    assert digest(path) == (folder / "recorded.sha256").read_text().strip()
    return [json.loads(line) for line in path.read_text().splitlines()]


def calibrate(folder: Path) -> None:
    path = folder / "observations.jsonl"
    assert digest(path) == (folder / "recorded.sha256").read_text().strip()
    with path.open() as stream:
        first = [json.loads(next(stream)) for _ in SETUPS]
    assert [(r["mount"], r["batch"]) for r in first] == [(s, -1) for s in SETUPS]
    models = run_reader([inputs(r) for r in first])
    with (folder / "weights.json").open("x") as out:
        print(dump(dict(zip(SETUPS, models, strict=True))), file=out)
    with (folder / "frozen.sha256").open("x") as out:
        print(digest(folder / "weights.json"), file=out)


def prepared(data: Row, weights: Row) -> list[Row]:
    samples = inputs(data)
    model = weights[data["mount"]]
    other = weights["a" if data["mount"] == "b" else "b"]
    return [
        dict(query=q, images=samples["images"], model=model, other=other)
        for q in samples["ranges"]
    ]


def select(folder: Path) -> None:
    weights_path = folder / "weights.json"
    assert digest(weights_path) == (folder / "frozen.sha256").read_text().strip()
    weights = json.loads(weights_path.read_text())
    decisions = folder / "decisions.jsonl"
    with decisions.open("x") as out:
        for data in observed(folder)[2:]:
            tasks = prepared(data, weights)
            results = run_reader(tasks)
            assert all(r["estimates"] == results[0]["estimates"] for r in results)
            row = dict(
                mount=data["mount"],
                batch=data["batch"],
                estimates=results[0]["estimates"],
                queries=[
                    {k: v for k, v in r.items() if k != "estimates"} for r in results
                ],
            )
            print(dump(row), file=out)
    with (folder / "committed.json").open("x") as out:
        print(
            dump(
                {
                    f: digest(folder / f)
                    for f in ("observations.jsonl", "weights.json", "decisions.jsonl")
                }
            ),
            file=out,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("phase", choices=("fit", "select"))
    args = parser.parse_args()
    (calibrate if args.phase == "fit" else select)(args.folder)
