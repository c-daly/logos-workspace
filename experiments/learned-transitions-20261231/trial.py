"""Sequential evaluation. Verify each commitment before exposing the next field."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import torch

from learner import TransitionReader
from policies import Policy, histories

Row = dict[str, Any]


def lines(path: Path) -> list[Row]:
    return [json.loads(r) for r in path.read_text().splitlines()]


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def verify_weights(root: Path) -> list[int]:
    manifest = json.loads((root / "frozen.json").read_text())
    for name, expected in manifest["weights"].items():
        assert digest(root / name) == expected
    return list(manifest["seeds"])


def readers(root: Path) -> dict[str, Policy]:
    policies = {
        name: Policy(name) for name in ("first", "literal", "table", "pooled", "recent")
    }
    seeds = verify_weights(root)
    if seeds == [461, 462]:
        from ordered import OrderedReader

        original = Path(__file__).parent / "run-01"
        verify_weights(original)
        policies["model-371"] = Policy(
            "model", TransitionReader.load(original / "model-371.json")
        )
        policies["extremes"] = Policy("extremes")
        if json.loads((root / "frozen.json").read_text())["steps"] == 6000:
            short = Path(__file__).parent / "run-02"
            verify_weights(short)
            for seed in seeds:
                for family in ("stable", "changing"):
                    previous = OrderedReader.load(short / f"{family}-{seed}.json")
                    policies[f"short-{family}-{seed}"] = Policy(family, previous)
        for seed in seeds:
            for flavor in ("stable", "changing", "cold"):
                ordered = OrderedReader.load(root / f"{flavor}-{seed}.json")
                policies[f"{flavor}-{seed}"] = Policy(flavor, ordered)
                if flavor != "cold":
                    for variant in ("no_start", "backwards", "scramble"):
                        policies[f"{variant}-{flavor}-{seed}"] = Policy(
                            variant, ordered
                        )
        return policies
    for seed in seeds:
        for phase in ("model", "cold"):
            reader = TransitionReader.load(root / f"{phase}-{seed}.json")
            policies[f"{phase}-{seed}"] = Policy(phase, reader)
            if phase == "model":
                for name in ("blank", "scramble", "no_start"):
                    policies[f"{name}-{seed}"] = Policy(name, reader)
    return policies


def seal(root: Path, stage: str, *files: str) -> None:
    with (root / (stage + ".json")).open("x") as out:
        print(json.dumps({f: digest(root / f) for f in files}, indent=2), file=out)


def check(root: Path, stage: str) -> None:
    for name, value in json.loads((root / (stage + ".json")).read_text()).items():
        assert digest(root / name) == value


@torch.no_grad()
def choose(root: Path) -> None:
    assert not any((root / name).exists() for name in ("readings.jsonl", "truth.jsonl"))
    models = readers(root)
    with (root / "choices.jsonl").open("x") as out:
        for row in lines(root / "history.jsonl"):
            pair = histories(torch.tensor(row["past"]))
            current = torch.tensor(row["start"])
            picks = {}
            for name, policy in models.items():
                chosen, values = policy.choose(pair, current, row["size"])
                picks[name] = dict(pick=chosen.tolist(), values=values.tolist())
            print(
                json.dumps(
                    dict(kind=row["kind"], arms=picks),
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                file=out,
            )
    seal(root, "selected", "history.jsonl", "frozen.json", "choices.jsonl")


@torch.no_grad()
def predict(root: Path) -> None:
    check(root, "selected")
    assert not (root / "truth.jsonl").exists()
    models = readers(root)
    with (root / "predictions.jsonl").open("x") as out:
        for row, plan, now in zip(
            *(lines(root / (f + ".jsonl")) for f in ("history", "choices", "readings")),
            strict=True,
        ):
            assert row["kind"] == plan["kind"] == now["kind"]
            pair = histories(torch.tensor(row["past"]))
            current = torch.tensor(row["start"])
            offers = torch.tensor(now["reports"])
            ids = torch.arange(len(current))
            answers = {}
            for name, policy in models.items():
                picks = torch.tensor(plan["arms"][name]["pick"])
                selected = offers[ids, picks]
                prediction = policy.predict(
                    pair[ids, picks], current, selected, row["size"]
                )
                answers[name] = dict(
                    read=selected.tolist(), forecast=prediction.tolist()
                )
            print(
                json.dumps(dict(kind=row["kind"], arms=answers), separators=(",", ":")),
                file=out,
            )
    seal(root, "predicted", "selected.json", "readings.jsonl", "predictions.jsonl")


def run(root: Path, stage: str) -> None:
    from worlds import publish

    reserve = verify_weights(root) == [461, 462]
    extended = json.loads((root / "frozen.json").read_text())["steps"] == 6000
    if stage == "select":
        publish(root, "history", reserve, extended)
        choose(root)
    elif stage == "predict":
        check(root, "selected")
        publish(root, "readings", reserve, extended)
        predict(root)
    else:
        check(root, "selected")
        check(root, "predicted")
        publish(root, "truth", reserve, extended)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("select", "predict", "reveal"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.stage)
