"""Decision interfaces isolate the past, one requested reading and the later audit."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor


class Reader(Protocol):
    def encode(self, x: Tensor, start: Tensor, k: int, /) -> Tensor: ...
    def value(self, z: Tensor, /) -> Tensor: ...
    def predict(self, z: Tensor, reading: Tensor, /) -> Tensor: ...


def histories(past: Tensor) -> Tensor:
    """Group the linked transitions by source. Both witnessed the same endpoints."""
    return torch.stack([past[:, :, [0, j, 3]] for j in (1, 2)], 1)


def histogram(x: Tensor, start: Tensor, k: int, pooled: bool = False) -> Tensor:
    past, report, end = x.unbind(-1)
    keep = torch.ones_like(past) if pooled else past.eq(start[:, None]).long()
    n = torch.zeros(len(x), k * k, dtype=torch.long)
    return n.scatter_add_(1, report * k + end, keep).view(-1, k, k)


@dataclass
class Policy:
    kind: str
    model: Reader | None = None

    def transform(self, x: Tensor, start: Tensor) -> tuple[Tensor, Tensor]:
        if self.kind == "blank":
            return x[:, :0], start
        if self.kind == "scramble":
            # Preserve marginals and query, detach past observations from their occasions.
            x = x.clone()
            x[:, :, 2] = x[:, :, 2].roll(13, 1)
        if self.kind == "no_start":
            x = x.clone()
            x[:, :, 0] = 0
            start = torch.zeros_like(start)
        if self.kind == "recent":
            x = x[:, -24:]
        if self.kind == "backwards":
            x = x.flip(1)
        return x, start

    def values(self, x: Tensor, start: Tensor, k: int) -> Tensor:
        x, start = self.transform(x, start)
        if self.model is not None:
            return self.model.value(self.model.encode(x, start, k)).sigmoid()
        if self.kind == "literal":
            return (x[:, :, 1] == x[:, :, 2]).float().mean(-1)
        if self.kind == "extremes":
            assert k == 2
            return ((x[:, :, 1] == x[:, :, 2]).float().mean(-1) - 0.5).abs()
        if self.kind == "first":
            return torch.zeros(len(x))
        n = histogram(x, start, k, self.kind == "pooled")
        return n.amax(-1).sum(-1) / n.sum((1, 2)).clamp_min(1)

    def choose(self, pair: Tensor, start: Tensor, k: int) -> tuple[Tensor, Tensor]:
        ratings = self.values(pair.flatten(0, 1), start.repeat_interleave(2), k).view(
            -1, 2
        )
        return ratings.argmax(1), ratings

    def predict(self, x: Tensor, start: Tensor, reading: Tensor, k: int) -> Tensor:
        """The unselected report never reaches this method."""
        x, start = self.transform(x, start)
        if self.model is not None:
            return self.model.predict(self.model.encode(x, start, k), reading).argmax(
                -1
            )
        if self.kind in ("literal", "first"):
            return reading
        if self.kind == "extremes":
            reverse = (x[:, :, 1] == x[:, :, 2]).float().mean(-1) < 0.5
            return reading ^ reverse
        n = histogram(x, start, k, self.kind == "pooled")
        return n[torch.arange(len(x)), reading].argmax(-1)
