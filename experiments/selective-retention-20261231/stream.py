"""Deterministic input pairs and bounded, single-pass peripheral filters."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from struct import Struct
from typing import Iterator

POLICIES = ("recent", "jump", "bearing", "switch", "all")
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


def captures(seed: int, source: int, swap: int | None) -> Iterator[Reading]:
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
        if pair == swap:
            distances.reverse()
        for side, (angle, distance) in enumerate(zip(angles, distances, strict=True)):
            yield Reading(102 + pair * 2 + side, angle, distance)


def schedule() -> Iterator[tuple[int, int | None, int, str]]:
    """Counterbalance the order within each matched pair and rotate policy order."""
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
        self.previous = list(references.values())[-1]
        self.slots: list[bytes] = []

    def push(self, sample: Reading) -> None:
        value = sample.distance
        if self.policy == "recent":
            priority = 0
        elif self.policy == "jump":
            priority = abs(value - self.previous)
        elif self.policy == "bearing":
            priority = abs(value - self.references[sample.bearing])
        elif self.policy == "switch":
            best = min(self.references, key=lambda a: abs(value - self.references[a]))
            priority = int(best != sample.bearing)
        else:
            raise ValueError(self.policy)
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
