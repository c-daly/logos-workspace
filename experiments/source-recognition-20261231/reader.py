"""The reader receives only numeric samples. No access to scene identities is needed."""

from __future__ import annotations
import json
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

Row = dict[str, Any]
Matrix = NDArray[np.float64]
MAX_ERROR = 18


def columns(images: list[Any]) -> Matrix:
    pixels = np.asarray(images, dtype=np.float64)
    assert pixels.shape[1:] == (18, 16)
    return pixels.sum(axis=1).reshape(-1, 8, 2).mean(axis=2)


def design(x: Matrix) -> Matrix:
    return np.column_stack([x, np.ones(len(x))])


def fit(images: list[Any], ranges: list[Any]) -> Row:
    """Calibration from simultaneous samples only. No sensor geometry in the fit."""
    x = columns(images)
    y = np.asarray(ranges, dtype=np.float64)
    assert y.shape == x.shape == (48, 8)
    result: Row = dict(exemplars=x.tolist(), distances=y.tolist())
    for key, target in (("paired", y), ("scrambled", np.roll(y, 17, axis=0))):
        weights, _, rank, _ = np.linalg.lstsq(design(x), target, rcond=None)
        assert rank == 9
        result[key] = weights.tolist()
    return result


def predict(x: Matrix, model: Row, other: Row) -> dict[str, Matrix]:
    offsets = (x[:, None, :] - np.array(model["exemplars"])[None, :, :]) ** 2
    nearest = offsets.sum(-1).argmin(1)
    return dict(
        paired=design(x) @ model["paired"],
        scrambled=design(x) @ model["scrambled"],
        swapped=design(x) @ other["paired"],
        direct=360 - 10 * x,
        reflected=360 - 10 * x[:, ::-1],
        nearest=np.asarray(model["distances"], dtype=float)[nearest],
    )


def compare(
    ranges: list[int] | None, estimates: Matrix | None, part: slice = slice(None)
) -> Row:
    if ranges is None or estimates is None:
        return dict(status="unavailable", pick=None, compatible=[], error=[])
    observed = np.array(ranges)[part]
    assert np.all(np.isfinite(observed)) and np.all(np.isfinite(estimates))
    error = np.abs(estimates[:, part] - observed).max(1)
    matches = np.flatnonzero(error <= MAX_ERROR).tolist()
    pick = matches[0] if len(matches) == 1 else None
    status = "match" if pick is not None else "ambiguous" if matches else "absent"
    return dict(status=status, pick=pick, compatible=matches, error=error.tolist())


def decide(query: list[int], images: list[Any], model: Row, other: Row) -> Row:
    """One independent decision. No information about other queries in this gallery."""
    x = columns(images)
    assert x.shape == (4, 8) and len(query) == 8
    estimates = predict(x, model, other)
    decisions = {kind: compare(query, y) for kind, y in estimates.items()}
    learned = estimates["paired"]
    decisions.update(
        left=compare(query, learned, slice(0, 4)),
        right=compare(query, learned, slice(4, 8)),
        no_range=compare(None, learned),
        no_camera=compare(query, None),
        first=dict(status="match", pick=0, compatible=[0], error=[]),
    )
    reversed_choice = compare(
        query, predict(columns(images[::-1]), model, other)["paired"]
    )
    assert decisions["paired"]["compatible"] == sorted(
        3 - j for j in reversed_choice["compatible"]
    )
    return dict(
        estimates={k: v.tolist() for k, v in estimates.items()},
        decisions=decisions,
        reversed_order=reversed_choice,
    )


if __name__ == "__main__":
    # The controller supplies no file paths. Each query receives only the
    # frozen weights and numbers for that one episode.
    for line in sys.stdin:
        task = json.loads(line)
        if set(task) == {"images", "ranges"}:
            response = fit(**task)
        else:
            assert set(task) == {"query", "images", "model", "other"}
            response = decide(**task)
        print(json.dumps(response, separators=(",", ":"), allow_nan=False), flush=True)
