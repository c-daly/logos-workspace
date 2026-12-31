"""Train from later observations with one forced sample per source."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import torch
from torch import Tensor
import torch.nn.functional as F
from temporal import Temporal

SEEDS = (811, 812)
STEPS = 2400
BATCH = 64


def examples(k: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Noise and changes belong to the simulator only."""
    row = torch.arange(BATCH)[:, None]
    x = torch.randint(k, (BATCH, 49))
    y = torch.randint(k, (BATCH, 49))
    tables = torch.rand(BATCH, k, k).argsort(-1)
    global_map = torch.rand(BATCH, 1) < 0.4
    code = tables[row, x * (~global_map), y]
    boundary = torch.randint(1, 49, (BATCH, 1))
    focus = torch.randint(k, (BATCH, 1))
    mode = torch.rand(BATCH, 1)
    changed = (torch.arange(49) >= boundary) & (
        (mode < 0.2) | ((mode < 0.75) & (x == focus))
    )
    code = (code + changed * torch.randint(1, k, (BATCH, 1))) % k
    quality = 1 / k + (1 - 1 / k) * torch.rand(BATCH, k)
    shared = torch.rand(BATCH, 1) < 0.5
    fidelity = quality[row, x * (~shared)]
    error = torch.rand(BATCH, 49) >= fidelity
    reading = (code + error * torch.randint(1, k, code.shape)) % k
    special = torch.rand(BATCH, 1)
    reading = torch.where(special < 0.08, torch.randint(k, reading.shape), reading)
    reading = torch.where(special > 0.94, torch.randint(k, (BATCH, 1)), reading)
    return torch.stack([x, reading, y], -1)[:, :-1], x[:, -1], reading[:, -1], y[:, -1]


def fit(folder: Path, seed: int) -> None:
    torch.manual_seed(seed)
    model = Temporal()
    model.save(folder / f"cold-{seed}.json")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    window = []
    started = perf_counter()
    with (folder / f"curve-{seed}.jsonl").open("x") as out:
        for step in range(1, STEPS + 1):
            k = 2 + step % 2
            past, start, report, y = examples(k)
            z = model.encode(past, start, k)
            value = model.value(z)
            forecast = model.predict(z, report)
            right = forecast.detach().argmax(1).eq(y).float()
            loss = F.cross_entropy(forecast, y)
            value_loss = F.binary_cross_entropy_with_logits(value, right)
            opt.zero_grad(set_to_none=True)
            (loss + value_loss).backward()
            opt.step()
            window.append(
                torch.stack([loss.detach(), value_loss.detach(), right.mean()])
            )
            if step % 100 == 0:
                ce, bce, accuracy = torch.stack(window).mean(0).tolist()
                print(
                    json.dumps(
                        dict(step=step, loss=ce, value_loss=bce, accuracy=accuracy),
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )
                window.clear()
                if step % 400 == 0:
                    print(
                        seed,
                        step,
                        round(accuracy, 4),
                        round(perf_counter() - started, 2),
                        flush=True,
                    )
    path = folder / f"temporal-{seed}.json"
    model.save(path)
    restored = Temporal.load(path)
    assert all(
        torch.equal(v, restored.state_dict()[key])
        for key, v in model.state_dict().items()
    )


def main(folder: Path) -> None:
    folder.mkdir()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        fit(folder, seed)
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        seeds=SEEDS,
        steps=STEPS,
        batch=BATCH,
        weights={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.glob("*.json"))
        },
    )
    (folder / "frozen.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
