"""Paired generated streams, coarse previews and externally budgeted choices."""

from __future__ import annotations

from itertools import product
from random import Random
from typing import Any, Iterator

BODIES = ("Skala", "mira-sim-stationary")
CONTEXTS = ("00", "01", "10", "11")
WORLDS = ("ordinary", "narrow_a", "narrow_b")
Row = dict[str, Any]


def preview(previous: int, current: int) -> str:
    return str(int(previous >= 500)) + str(int(current >= 500))


def practice_set(rounds: int = 4) -> list[Row]:
    """Balanced forced exploration. Each pair is an independent example."""
    rng = Random(71301)
    rows: list[Row] = []
    for round_id in range(rounds):
        for code in rng.sample(CONTEXTS, 4):
            first, second = [
                rng.randint(110, 175) if bit == "0" else rng.randint(820, 884)
                for bit in code
            ]
            rows.append(
                dict(
                    round=round_id,
                    tick=100 + len(rows),
                    bearing=rng.choice([20, 70]),
                    before=first,
                    distance=second,
                    cue=preview(first, second),
                )
            )
    return rows


def signals(seed: int, channel: int, narrow: bool) -> list[Row]:
    """The shape of a stream never depends on the fine ranges or the feedback."""
    pattern = Random(seed * 5 + channel)
    rng = Random(seed * 29 + channel)
    angles = [20, 70]
    pattern.shuffle(angles)
    high = angles[0]
    swaps = ((0, 4), (2, 4)) if seed % 2 else ((1, 5), (3, 5))
    previous: dict[int, int] = {}
    rows: list[Row] = []
    for pair in range(-1, 6):
        pattern.shuffle(angles)
        for i, angle in enumerate(angles):
            upper = (angle == high) != (pair in swaps[channel])
            bounds = ((470, 495), (505, 530)) if narrow else ((220, 310), (670, 790))
            distance = rng.randint(*bounds[int(upper)])
            rows.append(
                dict(
                    tick=102 + pair * 2 + i,
                    bearing=angle,
                    distance=distance,
                    before=previous.get(angle),
                )
            )
            previous[angle] = distance
    return rows


def layouts(reserve: bool = False) -> Iterator[Row]:
    start = 72500 if reserve else 71400
    for seed in range(start, start + 8):
        for exchange, world in product((False, True), WORLDS):
            feeds = [signals(seed, i, world == w) for i, w in enumerate(WORLDS[1:])]
            if exchange:
                feeds.reverse()
            yield dict(
                seed=seed,
                exchange=exchange,
                world=world,
                feeds=dict(zip(BODIES, feeds, strict=True)),
            )


def menus(case: Row) -> list[list[tuple[str, str]]]:
    """Only the body handles and preview codes enter a decision."""
    rng = Random(198 * case["seed"])
    menus = []
    for i in range(2, 14):
        choices = []
        for body in rng.sample(BODIES, 2):
            reading = case["feeds"][body][i]
            choices.append((body, preview(reading["before"], reading["distance"])))
        menus.append(choices)
    return menus


def choose(values: dict[str, int], menu: list[tuple[str, str]]) -> list[str]:
    name, code = max(menu, key=lambda pair: values[pair[1]])
    return [name] if values[code] > 0 else []


def policies(
    values: dict[str, dict[str, int]], menu: list[tuple[str, str]], i: int
) -> Row:
    selected = {name: choose(weights, menu) for name, weights in values.items()}
    selected.update(
        skala=[BODIES[0]],
        mira=[BODIES[1]],
        first=[menu[0][0]],
        second=[menu[-1][0]],
        alternating=[BODIES[i % 2]],
        both=list(BODIES),
        opposite_order=choose(values["trained"], menu[::-1]),
        transition=choose({code: int(code[0] != code[1]) for code in CONTEXTS}, menu),
    )
    return selected


def requests(feeds: Row) -> list[dict[str, int]]:
    """Ground truth from actual ranges. Never called by the selector."""
    return [
        {
            name: row["distance"]
            for name, series in feeds.items()
            if abs((row := series[k])["distance"] - row["before"]) >= 300
        }
        for k in range(2, 14)
    ]
