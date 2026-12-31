"""Generate physical profiles and independent instrument outputs."""

from __future__ import annotations

from itertools import permutations, product
from random import Random
from typing import Any

Row = dict[str, Any]
Profile = tuple[int, ...]
PARTITION = 31301
SETUPS = ("a", "b")
BODIES = ("Skala", "mira-sim-stationary")
LEVELS = (40, 80, 120, 160)


def split(rng: Random) -> tuple[list[Profile], list[tuple[Profile, Profile, Profile]]]:
    pairs = []
    for p in permutations(LEVELS):
        if p.index(40) < p.index(80):
            partner = tuple(120 - x if x <= 80 else x for x in p)
            pairs.append((p, partner))
    rng.shuffle(pairs)
    practice = [v for pair in pairs[:6] for v in pair]
    extras = [v for pair in pairs[10:] for v in pair]
    rng.shuffle(extras)
    groups = []
    for pair, other in zip(pairs[6:10], extras, strict=True):
        a, b = rng.sample(pair, 2)
        groups.append((a, b, other))
    return practice, groups


def profiles() -> tuple[list[Profile], list[tuple[list[Profile], list[Profile]]]]:
    rng = Random(PARTITION)
    left, l_groups = split(rng)
    right, r_groups = split(rng)
    practice = rng.sample([a + b for a, b in product(left, right)], 48)
    galleries = []
    for ls, rs in product(l_groups, r_groups):
        views = [a + b for a, b in product(ls[:2], rs[:2])]
        extra = [ls[2] + rs[0], ls[0] + rs[2]]
        galleries.append((views, views + extra))
    return practice, galleries


def ranges(scene: Profile, rng: Random) -> Row:
    return {"range_strip": [360 - z + rng.randint(-4, 4) for z in scene]}


def image(scene: Profile, rng: Random, reverse: bool, light: int) -> Row:
    edges = [z // 10 + rng.randint(-1, 1) for z in scene for _ in range(2)]
    if reverse:
        edges.reverse()
    pixels = [[int(z >= level) for z in edges] for level in range(18, 0, -1)]
    return {"silhouette": pixels, "illuminance": [light]}


def scene_batch(mount: str, index: int) -> Row:
    """Index −1 is the only paired exposure. All test views are asynchronous."""
    practice, galleries = profiles()
    training = index == -1
    seed = 43000 + index * 100
    if training:
        views = queries = practice
    else:
        views, queries = galleries[index]
    q_rng = Random(seed + 1)
    v_rng = Random(seed + 2)
    light = [25, 90] * (len(views) // 2)
    Random(seed + 3).shuffle(light)
    strips = [ranges(scene, q_rng) for scene in queries]
    pictures = [
        image(scene, v_rng, mount == "b", lux)
        for scene, lux in zip(views, light, strict=True)
    ]
    camera_order = list(range(len(views)))
    range_order = list(range(len(queries)))
    if not training:
        Random(seed + 4).shuffle(range_order)
        Random(seed + 5 + (mount == "b")).shuffle(camera_order)
    return dict(
        mount=mount,
        batch=index,
        frames={
            BODIES[0]: [strips[i] for i in range_order],
            BODIES[1]: [pictures[i] for i in camera_order],
        },
        truth=[
            camera_order.index(i) if i in camera_order else None for i in range_order
        ],
        profiles=[queries[i] for i in range_order],
        gallery=[views[i] for i in camera_order],
    )
