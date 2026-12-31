"""A binary control using raw observations in chronological order."""

from __future__ import annotations
from argparse import ArgumentParser
import json
from pathlib import Path
import platform
from time import perf_counter

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from hashlib import sha256

SEEDS = (461, 462)
BATCH = 128
STEPS = 2000


class OrderedReader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.LSTM(3, 24, batch_first=True)
        self.value_head = nn.Sequential(nn.Linear(25, 24), nn.SiLU(), nn.Linear(24, 1))
        self.outcome = nn.Sequential(nn.Linear(26, 32), nn.SiLU(), nn.Linear(32, 2))

    def encode(self, x: Tensor, start: Tensor, k: int = 2) -> Tensor:
        assert k == 2
        _, (last, _) = self.rnn(x.float())
        return torch.cat([last[0], start[:, None].float()], 1)

    def value(self, z: Tensor) -> Tensor:
        return self.value_head(z.detach()).squeeze(-1)

    def predict(self, z: Tensor, reading: Tensor) -> Tensor:
        return self.outcome(torch.cat([z, reading[:, None].float()], 1))

    def save(self, path: Path) -> None:
        with path.open("x") as out:
            json.dump(
                {k: t.tolist() for k, t in self.state_dict().items()},
                out,
                allow_nan=False,
                separators=(",", ":"),
            )
            out.write("\n")

    @classmethod
    def load(cls, path: Path) -> OrderedReader:
        reader = cls()
        reader.load_state_dict(
            {k: torch.tensor(t) for k, t in json.loads(path.read_text()).items()}
        )
        return reader.eval().requires_grad_(False)


def samples(change: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # The simulator alone knows the mapping, its noise and the change point.
    starts = torch.randint(2, (BATCH, 49))
    outcomes = torch.randint(2, (BATCH, 49))
    mapping = torch.randint(2, (BATCH, 2))
    shared = torch.rand(BATCH, 1) < 0.5
    flip = mapping.gather(1, starts * (~shared))
    change_at = torch.randint(1, 49, (BATCH, 1))
    moving = torch.rand(BATCH, 1) < 0.5
    if change:
        flip = flip ^ (moving & (torch.arange(49) >= change_at))
    bad = torch.rand(BATCH, 49) < 0.5 * torch.rand(BATCH, 1)
    report = outcomes ^ flip ^ bad
    report = torch.where(
        torch.rand(BATCH, 1) < 0.08, torch.randint(2, (BATCH, 1)), report
    )
    sequence = torch.stack([starts, report, outcomes], -1)
    return sequence[:, :-1], starts[:, -1], report[:, -1], outcomes[:, -1]


def train(root: Path, seed: int, change: bool, steps: int = STEPS) -> None:
    torch.manual_seed(seed)
    t = perf_counter()
    name = ("changing" if change else "stable") + f"-{seed}"
    model = OrderedReader()
    cold = root / f"cold-{seed}.json"
    if change:
        state = json.loads(cold.read_text())
        assert all(
            torch.equal(torch.tensor(state[k]), v)
            for k, v in model.state_dict().items()
        )
    else:
        model.save(cold)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    logs = []
    with (root / f"curve-{name}.jsonl").open("x") as f:
        for step in range(1, steps + 1):
            x, start, reading, after = samples(change)
            memory = model.encode(x, start)
            expected = model.value(memory)
            guess = model.predict(memory, reading)
            right = guess.detach().argmax(-1).eq(after).float()
            prediction = F.cross_entropy(guess, after)
            value = F.binary_cross_entropy_with_logits(expected, right)
            optim.zero_grad(set_to_none=True)
            (prediction + value).backward()
            optim.step()
            if step == STEPS and steps > STEPS:
                earlier = Path(__file__).parent / "run-02" / f"{name}.json"
                state = json.loads(earlier.read_text())
                assert all(
                    torch.equal(v, torch.tensor(state[k]))
                    for k, v in model.state_dict().items()
                )
                print(name, "matched previous checkpoint", flush=True)
            logs.append(
                torch.stack([prediction.detach(), value.detach(), right.mean()])
            )
            if step % 100 == 0:
                ce, bce, acc = torch.stack(logs).mean(0).tolist()
                logs.clear()
                print(
                    json.dumps(
                        dict(
                            step=step, forecast_loss=ce, attention_loss=bce, correct=acc
                        ),
                        allow_nan=False,
                    ),
                    file=f,
                    flush=True,
                )
                if step % 500 == 0:
                    print(name, step, round(acc, 3), flush=True)
    path = root / f"{name}.json"
    model.save(path)
    loaded = OrderedReader.load(path)
    assert all(
        torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items()
    )
    print(name, "seconds", round(perf_counter() - t, 2), flush=True)


def main(root: Path, extended: bool = False) -> None:
    root.mkdir()
    steps = 6000 if extended else STEPS
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        for change in (False, True):
            train(root, seed, change, steps)
    manifest = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        seeds=SEEDS,
        steps=steps,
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
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    main(args.output, args.extended)
