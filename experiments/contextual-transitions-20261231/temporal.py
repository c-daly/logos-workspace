"""A shared temporal reader over categorical role matches."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from learner import pool


def symbols(past: Tensor, start: Tensor, k: int) -> Tensor:
    """One comparison per candidate and past event. No cross-role comparisons."""
    context, report, end = past.unbind(-1)
    alphabet = torch.arange(k, device=past.device)
    hit = context.eq(start[:, None])[:, None, None, :]
    r = report[:, None, None, :].eq(alphabet[None, :, None, None])
    y = end[:, None, None, :].eq(alphabet[None, None, :, None])
    return 4 * hit.long() + 2 * r.long() + y.long()


class Temporal(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pattern = nn.Embedding(8, 8)
        self.sequence = nn.LSTM(8, 16, batch_first=True)
        self.score = nn.Linear(16, 1)
        self.group = nn.Sequential(nn.Linear(32, 16), nn.SiLU())
        self.value_head = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def encode(self, past: Tensor, start: Tensor, k: int) -> Tensor:
        tokens = symbols(past, start, k)
        _, (h, _) = self.sequence(self.pattern(tokens.flatten(0, 2)))
        return h[0].view(len(past), k, k, -1)

    def value(self, z: Tensor) -> Tensor:
        return self.value_head(pool(self.group(pool(z.detach())))).squeeze(-1)

    def predict(self, z: Tensor, report: Tensor) -> Tensor:
        return self.score(z[torch.arange(len(z)), report]).squeeze(-1)

    def save(self, path: Path) -> None:
        with path.open("x") as out:
            json.dump(
                {k: v.tolist() for k, v in self.state_dict().items()},
                out,
                allow_nan=False,
                separators=(",", ":"),
            )
            out.write("\n")

    @classmethod
    def load(cls, path: Path) -> Temporal:
        model = cls()
        model.load_state_dict(
            {k: torch.tensor(v) for k, v in json.loads(path.read_text()).items()}
        )
        return model.eval().requires_grad_(False)
