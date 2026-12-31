"""Paired, unpublished transition histories. This simulator alone knows the mapping."""

from __future__ import annotations

from random import Random
from typing import Any, Iterator

Row = dict[str, Any]
BASE = 102000
N = 512
POINTS = (0, 1, 2, 4, 8, 12, 24)
GROUPS = (
    "common",
    *(f"local_{n}" for n in POINTS),
    "global_8",
    "crossed",
    "chain",
    "four",
)


def noise(rng: Random, k: int, rate: float) -> int:
    return 0 if rng.random() < rate else rng.randrange(1, k)


def place(slot: int, primary: int, other: int) -> list[int]:
    return [primary, other] if slot == 0 else [other, primary]


def layout(group: str, seed: int) -> Row:
    """Randomize the hidden source, affected context and old orientation per layout."""
    k = 4 if group == "four" else 2
    chain = group == "chain"
    rng = Random(seed + (20000 if k == 4 else 10000 if chain else 0))
    slot = rng.randrange(2)
    old = rng.randrange(k)
    jump = rng.randrange(1, k)
    if chain:
        path = [rng.randrange(k) for _ in range(49)]
        starts = path[:-1]
        ends = path[1:]
        focus = path[-1]
    else:
        starts = list(range(k)) * (48 // k)
        rng.shuffle(starts)
        ends = [rng.randrange(k) for _ in starts]
        focus = rng.randrange(k)
    control = (focus + rng.randrange(1, k)) % k
    change = group not in ("common", "crossed")
    count = (
        int(group.split("_")[1]) if group.startswith("local_") else 8 if change else 0
    )
    remaining = [starts.count(i) for i in range(k)]
    assert remaining[focus] >= count
    history = []
    for x, y in zip(starts, ends, strict=True):
        boundary = remaining[x] <= count and (x == focus or group == "global_8")
        remaining[x] -= 1
        primary = (y + old + int(boundary) * jump + noise(rng, k, 0.95)) % k
        other = (y + noise(rng, k, 0.70 if k == 2 else 0.65)) % k
        if group == "crossed":
            if x == focus:
                other = rng.randrange(k)
            else:
                primary = rng.randrange(k)
                other = (y + 1 - old + noise(rng, k, 0.95)) % k
        history.append([x, *place(slot, primary, other), y])
    # The later observation is specified by an independently sampled latent
    # symbol and the mapping. The same report and error couple the two probes.
    base = rng.randrange(k)
    signal = (base + old + noise(rng, k, 0.95)) % k
    probes = []
    for x in ([focus] if chain else [focus, control]):
        affected = change and (x == focus or group == "global_8")
        target = (base - int(affected) * jump) % k
        alternate = (target + noise(rng, k, 0.70 if k == 2 else 0.65)) % k
        primary = signal
        if group == "crossed":
            if x == focus:
                alternate = rng.randrange(k)
            else:
                primary = rng.randrange(k)
                alternate = (target + 1 - old + noise(rng, k, 0.95)) % k
        probes.append([x, *place(slot, primary, alternate), target])
    return dict(k=k, slot=slot, history=history, probes=probes)


def blocks(phase: str) -> Iterator[Row]:
    """Emit columns separately. Each pair has two independent decisions."""
    for group in GROUPS:
        rows = [layout(group, BASE + i) for i in range(N)]
        for j in range(len(rows[0]["probes"])):
            label = f"{group}/{j}"
            probes = [r["probes"][j] for r in rows]
            if phase == "past":
                yield dict(
                    label=label,
                    size=rows[0]["k"],
                    history=[r["history"] for r in rows],
                    start=[p[0] for p in probes],
                )
            elif phase == "offers":
                yield dict(label=label, offers=[p[1:3] for p in probes])
            elif phase == "truth":
                yield dict(
                    label=label,
                    truth=[p[3] for p in probes],
                    slot=[r["slot"] for r in rows],
                )
            else:
                raise ValueError(phase)
