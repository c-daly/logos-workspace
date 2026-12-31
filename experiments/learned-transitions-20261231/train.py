"""Fit only on simulated prior observations and the state revealed afterward."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import platform
from time import perf_counter

import torch
from torch import Tensor
import torch.nn.functional as F

from learner import TransitionReader

SEEDS = (371, 372, 373)
STEPS = 1800
BATCH = 192


def experience(
    size: int, length: int, batch: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Force one observation per case. Source behavior is private to the simulator."""
    rows = torch.arange(batch)[:, None]
    before = torch.randint(size, (batch, length + 1))
    after = torch.randint(size, (batch, length + 1))
    tables = torch.rand(batch, size, size).argsort(-1)
    local = torch.rand(batch, 1) < 0.5
    preferred = tables[rows, before * local, after]
    fidelity = 1 / size + (1 - 1 / size) * torch.rand(batch, 1)
    noise = torch.randint(1, size, preferred.shape)
    readings = torch.where(
        torch.rand(preferred.shape) < fidelity, preferred, (preferred + noise) % size
    )
    readings = torch.where(
        torch.rand(batch, 1) < 0.08, torch.randint(size, (batch, 1)), readings
    )
    events = torch.stack((before, readings, after), -1)
    return events[:, :-1], before[:, -1], readings[:, -1], after[:, -1]


def train(root: Path, seed: int) -> None:
    begin = perf_counter()
    torch.manual_seed(seed)
    model = TransitionReader()
    model.save(root / f"cold-{seed}.json")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    window = []
    with (root / f"curve-{seed}.jsonl").open("x") as out:
        for step in range(1, STEPS + 1):
            k = 2 + (step % 2)
            history, now, report, after = experience(
                k, (24, 48)[(step // 2) % 2], BATCH
            )
            latent = model.encode(history, now, k)
            value = model.value(latent)
            logits = model.predict(latent, report)
            # Both losses are computed only after the later state is available.
            correct = logits.detach().argmax(-1).eq(after).float()
            forecast_loss = F.cross_entropy(logits, after)
            value_loss = F.binary_cross_entropy_with_logits(value, correct)
            optimizer.zero_grad(set_to_none=True)
            (forecast_loss + value_loss).backward()
            optimizer.step()
            window.append(
                torch.stack(
                    (forecast_loss.detach(), value_loss.detach(), correct.mean())
                )
            )
            if step % 100 == 0:
                ce, bce, acc = torch.stack(window).mean(0).tolist()
                window.clear()
                print(
                    json.dumps(
                        dict(
                            step=step, forecast_loss=ce, attention_loss=bce, correct=acc
                        ),
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )
                if step % 600 == 0:
                    print(seed, step, round(acc, 4), flush=True)
    path = root / f"model-{seed}.json"
    model.save(path)
    restored = TransitionReader.load(path)
    assert all(
        torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items()
    )
    print(seed, "seconds", round(perf_counter() - begin, 2), flush=True)


def main(root: Path) -> None:
    root.mkdir()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        train(root, seed)
    manifest = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        seeds=SEEDS,
        steps=STEPS,
        batch=BATCH,
        weights={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("*.json"))
        },
    )
    (root / "frozen.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
