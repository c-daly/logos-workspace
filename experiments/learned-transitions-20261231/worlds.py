"""Hidden simulator. No policy imports this module."""

from __future__ import annotations

from pathlib import Path
from random import Random
import json

N = 512
BASE = 84000
FAMILIES = {
    2: ("aligned", "contrary", "switch", "random", "constant", "stale", "mixed"),
    4: ("rotation", "conditional", "diffuse_wrong"),
}


def noisy(value: int, size: int, fidelity: float, rng: Random) -> int:
    return value if rng.random() < fidelity else (value + rng.randrange(1, size)) % size


def generate(size: int, case: int) -> dict[str, list[list[int]]]:
    rng = Random(BASE + case + (0 if size == 2 else 10000))
    focal = rng.randrange(2)
    constant = rng.randrange(size)
    records: dict[str, list[list[int]]] = {kind: [] for kind in FAMILIES[size]}
    for i in range(49):
        start = rng.randrange(size)
        after = rng.randrange(size)
        other = noisy(after, size, 0.70 if size == 2 else 0.65, rng)
        signal = noisy(after, size, 0.95, rng)
        if size == 2:
            reports = dict(
                aligned=signal,
                contrary=1 - signal,
                switch=signal ^ start,
                random=rng.randrange(size),
                constant=constant,
                stale=signal if i < 48 else 1 - signal,
                mixed=signal if i < 24 else 1 - signal,
            )
        else:
            reports = dict(
                rotation=(signal + 1) % size,
                conditional=(signal + start) % size,
                diffuse_wrong=(after + rng.randrange(1, size)) % size,
            )
        for name, value in reports.items():
            pair = [other, other]
            pair[focal] = value
            records[name].append([start, *pair, after, focal])
    return records


EXTRA = (1, 2, 4, 8, 12)
RESERVE = {2: (*FAMILIES[2], *(f"new_{n}" for n in EXTRA))}


def cases_for(
    size: int, reserve: bool, extended: bool = False
) -> list[dict[str, list[list[int]]]]:
    offset = 5000 if extended else 2200 if reserve else 0
    cases = [generate(size, c + offset) for c in range(N)]
    if reserve:
        for case in cases:
            for n in EXTRA:
                case[f"new_{n}"] = (
                    case["aligned"][: 48 - n] + case["contrary"][48 - n :]
                )
    return cases


def publish(
    root: Path, phase: str, reserve: bool = False, extended: bool = False
) -> None:
    """Publish disjoint fields in stages. The last file alone contains test outcomes."""
    with (root / (phase + ".jsonl")).open("x") as out:
        for size, kinds in (RESERVE if reserve else FAMILIES).items():
            cases = cases_for(size, reserve, extended)
            for kind in kinds:
                rows = [c[kind] for c in cases]
                if phase == "history":
                    value = dict(
                        size=size,
                        past=[[[*e[:4]] for e in r[:-1]] for r in rows],
                        start=[r[-1][0] for r in rows],
                    )
                elif phase == "readings":
                    value = dict(reports=[r[-1][1:3] for r in rows])
                elif phase == "truth":
                    value = dict(
                        after=[r[-1][3] for r in rows], focal=[r[-1][4] for r in rows]
                    )
                else:
                    raise ValueError(phase)
                print(
                    json.dumps(dict(kind=kind, **value), separators=(",", ":")),
                    file=out,
                )
