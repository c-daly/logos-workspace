"""Commit each choice before disclosing reports and each forecast before grading."""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Iterator

import torch

from policies import histories
from scenes import Row, blocks
from trial import verify_weights
from variants import variants


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read(folder: Path, name: str) -> Iterator[Row]:
    with gzip.open(folder / f"{name}.jsonl.gz", "rt") as stream:
        for line in stream:
            yield json.loads(line)


def write(folder: Path, name: str, rows: Iterable[Row]) -> None:
    with (folder / f"{name}.jsonl.gz").open("xb") as raw:
        with gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3
        ) as stream:
            for row in rows:
                stream.write(
                    (
                        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    ).encode()
                )


def commit(folder: Path, name: str, files: list[str]) -> None:
    with (folder / name).open("x") as out:
        print(json.dumps({f: digest(folder / f) for f in files}, indent=2), file=out)


def check(folder: Path, name: str) -> None:
    for f, h in json.loads((folder / name).read_text()).items():
        assert digest(folder / f) == h


@torch.no_grad()
def choices(data: Row, folder: Path) -> Row:
    k = data["size"]
    pair = histories(torch.tensor(data["history"]))
    start = torch.tensor(data["start"])
    # Eligibility uses only the observed number of rows for each start.
    balanced = bool((pair[:, 0, :, 0].eq(start[:, None]).sum(1) == 24).all())
    result = {}
    for name, arm in variants(folder, k, balanced).items():
        pick, utility = arm.choose(pair, start, k)
        result[name] = dict(pick=pick.tolist(), value=utility.tolist())
    return dict(label=data["label"], arms=result)


@torch.no_grad()
def forecasts(data: Row, decisions: Row, offers: Row, folder: Path) -> Row:
    assert data["label"] == decisions["label"] == offers["label"]
    k = data["size"]
    pair = histories(torch.tensor(data["history"]))
    start = torch.tensor(data["start"])
    index = torch.arange(len(start))
    balanced = bool((pair[:, 0, :, 0].eq(start[:, None]).sum(1) == 24).all())
    result = {}
    for name, arm in variants(folder, k, balanced).items():
        pick = torch.tensor(decisions["arms"][name]["pick"])
        signal = torch.tensor(offers["offers"])[index, pick]
        y = arm.predict(pair[index, pick], start, signal, k)
        result[name] = dict(signal=signal.tolist(), forecast=y.tolist())
    return dict(label=data["label"], arms=result)


def run(folder: Path, phase: str) -> None:
    verify_weights(folder)
    if phase == "choose":
        assert (
            not (folder / "offers.jsonl.gz").exists()
            and not (folder / "truth.jsonl.gz").exists()
        )
        write(folder, "past", blocks("past"))
        write(
            folder, "choices", (choices(data, folder) for data in read(folder, "past"))
        )
        commit(
            folder,
            "selected.json",
            ["frozen.json", "past.jsonl.gz", "choices.jsonl.gz"],
        )
    elif phase == "forecast":
        check(folder, "selected.json")
        assert not (folder / "truth.jsonl.gz").exists()
        write(folder, "offers", blocks("offers"))
        inputs = zip(
            *(read(folder, n) for n in ("past", "choices", "offers")), strict=True
        )
        write(folder, "forecasts", (forecasts(p, c, o, folder) for p, c, o in inputs))
        commit(
            folder,
            "predicted.json",
            ["selected.json", "offers.jsonl.gz", "forecasts.jsonl.gz"],
        )
    elif phase == "reveal":
        check(folder, "selected.json")
        check(folder, "predicted.json")
        write(folder, "truth", blocks("truth"))
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("phase", choices=("choose", "forecast", "reveal"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.folder, args.phase)
