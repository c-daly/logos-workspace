"""Check the four paired replays and report native query medians in milliseconds."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

BEFORE, AFTER = "c01c10a", "d420826"
ORDER = [BEFORE, AFTER, AFTER, BEFORE]
PHASES = ["live", "restored"]
STAGES = ["all", "camera", "absent", "repeat"]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(directory: Path) -> None:
    source = read(Path(__file__).resolve().parents[1] / "run-02" / "live.jsonl")
    receipts = {
        row["event"]["content"]["body_id"]: row["receipt"]
        for row in source
        if row["stage"] == "admitted"
    }
    assert set(receipts) == {"Skala", "mira-sim-stationary"}
    times = defaultdict(list)
    for number, revision in enumerate(ORDER, 1):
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
                assert branch["row_decode_calls"] == branch["rows"] == count
                assert branch.get("row_encode_calls", 0) == (
                    count if revision == BEFORE else 0
                )
            assert "row_decode_calls" not in branches["empty-control"]
    for phase in PHASES:
        for stage in STAGES:
            before, after = (times[phase, stage, rev] for rev in (BEFORE, AFTER))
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
    main(Path(sys.argv[1]))
