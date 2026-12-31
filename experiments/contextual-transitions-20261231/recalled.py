"""Frozen forecasts from linked events in Sophia after reopening the journal."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import torch
from native import through_memory, memories
from policies import histories
from score import rows
from temporal import Temporal
from trial import verify_weights
from scenes import Row

SUBSET = ("local_8", "crossed", "chain", "four")


@torch.no_grad()
def decide(
    model: Temporal, history: list[list[int]], start: int, size: int, offers: list[int]
) -> Row:
    pair = histories(torch.tensor([history]))[0]
    memory = model.encode(pair, torch.tensor([start, start]), size)
    pick = int(model.value(memory).sigmoid().argmax().item())
    reading = offers[pick]
    forecast = int(
        model.predict(memory[pick : pick + 1], torch.tensor([reading])).argmax().item()
    )
    return dict(pick=pick, signal=reading, forecast=forecast)


async def main(folder: Path, output: Path) -> None:
    data = {
        key: rows(folder, key) for key in ("past", "offers", "choices", "forecasts")
    }
    models = {
        f"temporal-{s}": Temporal.load(folder / f"temporal-{s}.json")
        for s in verify_weights(folder)
    }
    with output.open("x") as out:
        for group in SUBSET:
            events = await through_memory(data["past"][group + "/0"]["history"][0])
            history = memories(events)
            result: Row = {}
            for j in range(1 if group == "chain" else 2):
                label = group + f"/{j}"
                record = data["past"][label]
                assert record["history"][0] == history
                result[label] = {}
                for name, model in models.items():
                    answer = decide(
                        model,
                        history,
                        record["start"][0],
                        record["size"],
                        data["offers"][label]["offers"][0],
                    )
                    assert (
                        answer["pick"]
                        == data["choices"][label]["arms"][name]["pick"][0]
                    )
                    for field in ("forecast", "signal"):
                        assert (
                            answer[field]
                            == data["forecasts"][label]["arms"][name][field][0]
                        )
                    result[label][name] = answer
            print(
                json.dumps(
                    dict(group=group, index=0, events=events, results=result),
                    separators=(",", ":"),
                ),
                file=out,
                flush=True,
            )
            print(group, len(events), "matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.folder, args.output))
