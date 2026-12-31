"""Deterministic input pairs and bounded, single-pass peripheral filters."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from struct import Struct
from typing import Iterator

POLICIES = ("recent", "jump", "bearing", "switch", "all")
RESERVE = (*POLICIES[:-1], "transition", "all")
Swap = int | list[int] | None
BODIES = ("Skala", "mira-sim-stationary")
SEEDS = range(63100, 63108)
SIZE = 4
# Local clock, bearing (degrees), range (mm), priority. No hidden history.
SLOT = Struct(">HHHH")
TICKS = range(102, 114)


@dataclass(frozen=True)
class Reading:
    tick: int
    bearing: int
    distance: int

    def values(self) -> list[int]:
        return [self.tick, self.bearing, self.distance]


def captures(seed: int, source: int, swap: Swap) -> Iterator[Reading]:
    """Only the generator knows whether and when to transpose the ranges."""
    rng = Random(2 * seed + source)
    angles = [20, 70]
    rng.shuffle(angles)
    anchors = {angles[0]: rng.randint(190, 310), angles[1]: rng.randint(690, 810)}
    for pair in range(-1, 6):
        rng.shuffle(angles)
        distances = [
            anchors[a] + (rng.randint(-55, 55) if pair >= 0 else 0) for a in angles
        ]
        if pair == swap or (isinstance(swap, list) and pair in swap):
            distances.reverse()
        for side, (angle, distance) in enumerate(zip(angles, distances, strict=True)):
            yield Reading(102 + pair * 2 + side, angle, distance)


def schedule(reserve: bool = False) -> Iterator[tuple[int, Swap, int, str]]:
    """Counterbalance the order within each matched pair and rotate policy order."""
    if reserve:
        singles = [3, 0, 4, 1, 5, 2, 1, 3]
        doubles = [[0, 3], [1, 4], [2, 5], [0, 4], [1, 3], [0, 5], [2, 4], [1, 5]]
        for i, single in enumerate(singles):
            variants: list[Swap] = [None, single, doubles[i]]
            for order in range(3):
                offset = (i + 2 * order) % len(RESERVE)
                for policy in RESERVE[offset:] + RESERVE[:offset]:
                    yield 64200 + i, variants[(i + order) % 3], i % 2, policy
        return
    for index, seed in enumerate(SEEDS):
        pair = (0, 1, 2, 3, 4, 5, 2, 4)[index]
        for order in range(2):
            swap = pair if (order + index // 2) % 2 else None
            offset = (2 * index + order) % len(POLICIES)
            for policy in POLICIES[offset:] + POLICIES[:offset]:
                yield seed, swap, index % 2, policy


class Buffer:
    """No clock for future readings, query, label, seed, admission ID or other body."""

    def __init__(self, policy: str, references: dict[int, int]) -> None:
        self.policy = policy
        self.references = dict(references)
        self.previous: int | bytearray = (
            bytearray(2) if policy == "transition" else list(references.values())[-1]
        )
        self.slots: list[bytes] = []

    def push(self, sample: Reading) -> None:
        value = sample.distance
        if self.policy == "recent":
            priority = 0
        elif self.policy == "jump":
            assert isinstance(self.previous, int)
            priority = abs(value - self.previous)
        elif self.policy == "bearing":
            priority = abs(value - self.references[sample.bearing])
        elif self.policy in ("switch", "transition"):
            best = min(self.references, key=lambda a: abs(value - self.references[a]))
            different = int(best != sample.bearing)
            priority = different
            if self.policy == "transition":
                assert isinstance(self.previous, bytearray)
                index = list(self.references).index(sample.bearing)
                priority = int(self.previous[index] != different)
                self.previous[index] = different
        else:
            raise ValueError(self.policy)
        if self.policy != "transition":
            self.previous = value
        item = SLOT.pack(*sample.values(), priority)

        def key(slot: bytes) -> tuple[int, int]:
            tick, _, _, rank = SLOT.unpack(slot)
            return rank, tick

        if len(self.slots) < SIZE:
            self.slots.append(item)
        else:
            weakest = min(range(SIZE), key=lambda i: key(self.slots[i]))
            if key(item) > key(self.slots[weakest]):
                self.slots[weakest] = item

    def drain(self) -> Iterator[Reading]:
        self.slots.sort(reverse=True)
        while self.slots:
            tick, bearing, distance, _ = SLOT.unpack(self.slots.pop())
            yield Reading(tick, bearing, distance)
