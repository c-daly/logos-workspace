"""Check the four paired replays and report native query medians in milliseconds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

STRICT, SINGLE = "c01c10a", "d420826"
PHASES = ["live", "restored"]
STAGES = ["all", "camera", "absent", "repeat"]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(directory: Path, batch_revision: str | None = None) -> None:
    original, candidate = (
        (SINGLE, batch_revision) if batch_revision else (STRICT, SINGLE)
    )
    order = [original, candidate, candidate, original]
    source = read(Path(__file__).resolve().parents[1] / "run-02" / "live.jsonl")
    receipts = {
        row["event"]["content"]["body_id"]: row["receipt"]
        for row in source
        if row["stage"] == "admitted"
    }
    assert set(receipts) == {"Skala", "mira-sim-stationary"}
    times = defaultdict(list)
    for number, revision in enumerate(order, 1):
        run = directory / f"{number}-{revision}"
        for phase in PHASES:
            rows = read(run / f"paired-{phase}.jsonl")
            assert all(r["variant"] == "paired" and r["phase"] == phase for r in rows)
            assert rows[0]["stage"] == "open" and rows[0]["threads"] == 2
            if phase == "live":
                assert {r["name"] for r in rows[1:3]} == receipts.keys()
                for row in rows[1:3]:
                    ref = receipts[row["name"]]
                    assert row["stage"] == "admitted"
                    assert row["material"] == ref["material_members_digest"]
                    assert row["cues"] == ref["cue_members_digest"]
            queries = rows[3 if phase == "live" else 1 :]
            assert [r["stage"] for r in queries] == [*STAGES, "counted"]
            for r in queries[:-1]:
                assert r["branches"] == {} and r["wall"] > 0
                times[phase, r["stage"], revision].append(r["wall"])
            branches = queries[-1]["branches"]
            for name, count in [("Skala", 32), ("mira-sim-stationary", 346)]:
                branch = branches[name]
                assert branch["rows"] == count
                if revision == batch_revision:
                    assert branch["batch_rows"] == count
                    assert branch["batch_calls"] == (count + 15) // 16
                    assert branch["max_batch"] == 16
                    assert "row_decode_calls" not in branch
                else:
                    assert branch["row_decode_calls"] == count
                    assert "batch_calls" not in branch
                assert branch.get("row_encode_calls", 0) == (
                    count if revision == STRICT else 0
                )
            assert "row_decode_calls" not in branches["empty-control"]
            assert "batch_calls" not in branches["empty-control"]
    for phase in PHASES:
        for stage in STAGES:
            before, after = (times[phase, stage, rev] for rev in (original, candidate))
            # Match the two adjacent pairs (AB and BA), never pool live with restored.
            changes = [a - b for b, a in zip(before, after, strict=True)]
            print(
                phase,
                stage,
                f"{median(before):.1f} -> {median(after):.1f} ms",
                f"({100 * (median(after) / median(before) - 1):+.1f}%)",
                "pair changes in ms",
                *(f"{x:+.1f}" for x in changes),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--batch-revision", help="Batched candidate to compare to d420826"
    )
    args = parser.parse_args()
    main(args.directory, args.batch_revision)
