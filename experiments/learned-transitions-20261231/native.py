"""Replay prior observations through Sophia and reapply the frozen reader."""

from __future__ import annotations

import asyncio
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import torch
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import Experience, ExperienceKind, WIDTH
from sophia.cognition.experience_content import content_cue
from sophia.cognition.experience_service import ExperienceService
from tests.unit.cognition.test_continuing_memory import JournalDouble

from policies import Policy, histories
from trial import Row, check, lines, readers

SUBSET = ("contrary", "switch", "conditional", "diffuse_wrong")


def memories(events: list[Row]) -> list[list[int]]:
    """Reattach each subsequently observed state to the right two readings."""
    seen: dict[str, Row] = {}
    used: set[str] = set()
    result = []
    for i, e in enumerate(sorted(events, key=lambda x: x["seq"]), 1):
        assert e["seq"] == i and e["id"] not in seen
        seen[e["id"]] = e
        if e["role"] == "reading":
            assert not e["links"]
            continue
        assert e["role"] == "transition" and e["source"] == "world"
        assert len(e["links"]) == 2 and not used.intersection(e["links"])
        assert all(
            v in seen for v in e["links"]
        ), "reading missing or later than outcome"
        a, b = [seen[v] for v in e["links"]]
        assert (a["seq"], b["seq"]) == (i - 2, i - 1)
        assert a["episode"] == b["episode"] == e["episode"]
        assert a["source"] == "left" and b["source"] == "right"
        assert a["role"] == b["role"] == "reading"
        assert a["data"]["start"] == b["data"]["start"]
        used.update(e["links"])
        result.append(
            [
                a["data"]["start"],
                a["data"]["symbol"],
                b["data"]["symbol"],
                e["data"]["state"],
            ]
        )
    assert len(used) == len(result) * 2 and len(events) == len(result) * 3
    return result


async def through_memory(rows: list[list[int]]) -> list[Row]:
    journal = JournalDouble("transition")
    cue = content_cue({"scene": "observation"}, WIDTH)[None]
    owner = ExperienceService(ContinuingMemory(journal, "transition"))
    receipts = {}
    try:
        for before, left, right, after in rows:
            episode = uuid4().hex
            links: list[str] = []
            for name, symbol in (("left", left), ("right", right), ("world", after)):
                observed = name == "world"
                item = Experience(
                    life_id="transition",
                    event_id=uuid4().hex,
                    conversation_id=episode,
                    request_id=episode,
                    kind=ExperienceKind.OBSERVATION,
                    source=name,
                    role="transition" if observed else "reading",
                    occurred_at=datetime.now(timezone.utc),
                    related_event_ids=tuple(links) if observed else (),
                    content_json=json.dumps(
                        {"state": symbol}
                        if observed
                        else {"start": before, "symbol": symbol}
                    ),
                )
                receipt = owner.coordinator.admit(item, cue)
                receipts[receipt.event_id] = (receipt.sequence, item.source_digest())
                links.append(item.event_id)
    finally:
        await owner.close()
    reopened = ExperienceService(ContinuingMemory(journal, "transition"))
    try:
        retained = []
        for answer in reopened.coordinator.recall(cue):
            event = answer.experience
            assert receipts[event.event_id] == (
                answer.receipt.sequence,
                event.source_digest(),
            )
            assert (
                event.life_id == "transition"
                and event.request_id == event.conversation_id
            )
            retained.append(
                dict(
                    seq=answer.receipt.sequence,
                    id=event.event_id,
                    episode=event.request_id,
                    source=event.source,
                    role=event.role,
                    links=list(event.related_event_ids),
                    data=event.content,
                )
            )
        return retained
    finally:
        await reopened.close()


@torch.no_grad()
def decide(
    models: dict[str, Policy],
    observed: list[list[int]],
    current: int,
    k: int,
    offers: list[int],
) -> Row:
    pair = histories(torch.tensor([observed]))
    start = torch.tensor([current])
    choices = {}
    for name, model in models.items():
        if not name.startswith(("model-", "stable-", "changing-")):
            continue
        pick, _ = model.choose(pair, start, k)
        j = int(pick.item())
        answer = model.predict(pair[:, j], start, torch.tensor([offers[j]]), k)
        choices[name] = dict(pick=j, read=offers[j], forecast=int(answer.item()))
    return choices


async def main(root: Path, output: Path) -> None:
    check(root, "selected")
    check(root, "predicted")
    models = readers(root)
    data = {
        key: {x["kind"]: x for x in lines(root / (key + ".jsonl"))}
        for key in ("history", "readings", "choices", "predictions")
    }
    with output.open("x") as out:
        subset = (
            SUBSET
            if "conditional" in data["history"]
            else ("contrary", "switch", "new_4", "mixed")
        )
        for kind in subset:
            case = data["history"][kind]
            retained = await through_memory(case["past"][0])
            ordered = memories(retained)
            assert ordered == case["past"][0]
            result = decide(
                models,
                ordered,
                case["start"][0],
                case["size"],
                data["readings"][kind]["reports"][0],
            )
            for arm, decision in result.items():
                assert decision["pick"] == data["choices"][kind]["arms"][arm]["pick"][0]
                for field in ("read", "forecast"):
                    assert (
                        decision[field]
                        == data["predictions"][kind]["arms"][arm][field][0]
                    )
            print(
                json.dumps(
                    dict(kind=kind, index=0, events=retained, results=result),
                    separators=(",", ":"),
                ),
                file=out,
                flush=True,
            )
            print(kind, len(retained), "matched", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.root, args.output))
