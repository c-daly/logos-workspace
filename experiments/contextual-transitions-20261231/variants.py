"""Predeclared controls, including unmodified readers from the prior comparison."""

from __future__ import annotations

from pathlib import Path

from torch import Tensor

from learner import TransitionReader
from ordered import OrderedReader
from policies import Policy
from temporal import Temporal
from trial import verify_weights

PREVIOUS = Path(__file__).resolve().parent.parent / "learned-transitions-20261231"


class Filtered(Policy):
    """Adapter for the older reader, only for the exactly balanced histories."""

    def transform(self, x: Tensor, start: Tensor) -> tuple[Tensor, Tensor]:
        keep = x[:, :, 0].eq(start[:, None])
        assert (keep.sum(1) == 24).all()
        return x[keep].view(len(x), 24, 3), start


class Recent(Policy):
    def transform(self, x: Tensor, start: Tensor) -> tuple[Tensor, Tensor]:
        # The parent table includes only rows with this query's starting state.
        same = x[:, :, 0].eq(start[:, None])
        age = same.flip(1).cumsum(1).flip(1)
        recent = x.clone()
        recent[:, :, 0].masked_fill_(age > int(self.kind), -1)
        return recent, start


class Weighted(Policy):
    """Explicit binary reversal from recent agreement in the current context."""

    def agreement(self, x: Tensor, start: Tensor) -> Tensor:
        matches = x[:, :, 0].eq(start[:, None])
        age = matches.flip(1).cumsum(1).flip(1)
        direction = x[:, :, 1].eq(x[:, :, 2]).float() * 2 - 1
        return (direction * matches * (0.75**age)).sum(1)

    def values(self, x: Tensor, start: Tensor, k: int) -> Tensor:
        assert k == 2
        return self.agreement(x, start).abs()

    def predict(self, x: Tensor, start: Tensor, reading: Tensor, k: int) -> Tensor:
        return reading ^ (self.agreement(x, start) < 0)


def variants(folder: Path, k: int, balanced: bool) -> dict[str, Policy]:
    arms = {
        name: Policy(name) for name in ("first", "literal", "table", "recent", "pooled")
    }
    arms.update({f"last-{n}": Recent(str(n)) for n in (4, 8)})
    original = PREVIOUS / "run-01"
    verify_weights(original)
    arms["unordered"] = Policy(
        "model", TransitionReader.load(original / "model-371.json")
    )
    if k == 2:
        old = PREVIOUS / "run-03"
        verify_weights(old)
        arms["extremes"] = Policy("extremes")
        arms["discounted"] = Weighted("weighted")
        for seed in (461, 462):
            prior = OrderedReader.load(old / f"changing-{seed}.json")
            arms[f"raw-{seed}"] = Policy("model", prior)
            if balanced:
                arms[f"filtered-{seed}"] = Filtered("filtered", prior)
    for seed in verify_weights(folder):
        model = Temporal.load(folder / f"temporal-{seed}.json")
        for name in ("temporal", "no_start", "backwards", "scramble"):
            arms[f"{name}-{seed}"] = Policy(name, model)
        arms[f"cold-{seed}"] = Policy(
            "cold", Temporal.load(folder / f"cold-{seed}.json")
        )
    return arms
