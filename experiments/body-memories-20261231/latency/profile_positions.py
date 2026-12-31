"""Time CPU operations inside the released text reader on reconstituted MIRA rows."""

from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
import json
import sys
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

from cliste.codecs.text import SequenceCodebook, read_utf8, utf8_vectors
import torch
from sophia.cognition.experience import Experience, WIDTH
from sophia.cognition.tensors import content_digest


def main() -> None:
    with open("/capture.jsonl") as stream:
        (admitted,) = (
            r
            for r in map(json.loads, stream)
            if r["stage"] == "admitted"
            and r["event"]["content"]["body_id"] == "mira-sim-stationary"
        )
    event = Experience.from_wire_text(json.dumps(admitted["event"]))
    text, _ = event.split_material()
    rows = utf8_vectors(text, dim=WIDTH)
    assert content_digest(rows) == admitted["receipt"]["material_members_digest"]
    for measured in (False, True, True, False):
        spans = []
        elapsed: defaultdict[str, float] = defaultdict(float)
        positions: Counter[tuple[int, ...]] = Counter()

        def timed(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
            @wraps(fn)
            def call(*args: Any, **kwargs: Any) -> Any:
                if label == "positions":
                    positions[tuple(args[1].tolist())] += 1
                spans.append(label)
                start = perf_counter_ns()
                value = fn(*args, **kwargs)
                elapsed["/".join(spans)] += (perf_counter_ns() - start) / 1e6
                spans.pop()
                return value

            return call

        with ExitStack() as stack:
            if measured:
                targets = [
                    (SequenceCodebook, ["decode", "encode", "positions"]),
                    (torch, ["polar", "isfinite"]),
                ]
                if "--scores" in sys.argv:
                    targets.append((torch.Tensor, ["__matmul__", "max"]))
                for obj, methods in targets:
                    for name in methods:
                        stack.enter_context(
                            patch.object(obj, name, timed(getattr(obj, name), name))
                        )
            start = perf_counter_ns()
            recovered = read_utf8(rows)
            wall = (perf_counter_ns() - start) / 1e6
        assert recovered == text
        print(
            json.dumps(
                dict(
                    wall=wall,
                    spans=elapsed,
                    positions={str(k): v for k, v in positions.items()},
                )
            )
        )


if __name__ == "__main__":
    main()
