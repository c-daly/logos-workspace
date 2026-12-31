# CPU recall profile, 31 December 2026

The [paired comparison](paired/README.md) repeats the original inline
camera workload on both revisions after the conversation codec change.
The [batching comparison](batch/README.md) then measures the same rows
on the single-pass and batched CPU readers.
The initial profiles below used the original reader.

The [original timers](../../../scripts/qualify_body_memories.py) surround
`BodyMemories.recall` alone. They exclude capture, admission, readback, opening
or restoring the owners, and JSON reporting. The original 6.837 s and 7.723 s
measurements have no internal spans. The following are separate replays.

| First all-source query | Wall ms | MIRA retrieval | Lease within retrieval | Search within retrieval | MIRA read_utf8 | Decode within reader | Re-encode within reader |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Inline](timings/inline-live.jsonl) | 10925 | 455 | 384 | 54 | 10428 | 5485 | 4580 |
| [Inline after restart](timings/inline-restored.jsonl) | 4596 | 143 | 77 | 56 | 4404 | 2726 | 1398 |
| [Reference](timings/reference-live.jsonl) | 478 | 89 | 75 | 7 | 382 | 250 | 101 |
| [Reference after restart](timings/reference-restored.jsonl) | 286 | 51 | 38 | 8 | 222 | 152 | 51 |

Recorded elapsed times are inclusive. Owners run concurrently. MIRA set the
critical path on every inline hit. Its reader accounted for 95.4–97.6% of
the request across eight timed hits, including acceleration-only requests.
Absent LiDAR produced no decode. Of 10,725 bytes in the material after metadata
separation, 9,506 were the JSON value of the 2,304-byte RGB sample. At 31 bytes
per 2,048-wide complex row, this required 346 rows. Each underwent character
recovery and a second encoding for the cosine check.

## Protocol and limitations

The profiler replayed the two [run-02](../run-02/live.jsonl) capture records
on Sophia `c01c10ab9b7c2ae8f294b4deedf93bd7a031c7c8` with identical runtime
source and the original image IDs, locked wheels, Foundry and CPU thread
settings. It verified inline material and cue digests against the originals.
Each variant had a fresh disposable database, concurrent admissions, and a
second client after clean shutdown. Each client queried all owners, camera,
absent LiDAR, acceleration, all again and all without instrumentation.
All returned values and source statuses were checked outside the timer.
This diagnostic has access to the capture file in both processes. The original
qualification provides the independent test of persistence.

The reference control changed only the supplied camera value to a descriptor
validated against the same pixels during admission. This also removes the inline
measurement cue. Recall returned a descriptor, without fetching pixels, and
read 40 rows. The two variants ran in fixed order under varying load. Absolute
differences include load changes and cannot establish a speedup factor.

Two isolated codec runs reconstructed the exact original material rows,
checked their digest, then required exact text recovery on every pass.
Each ran without timing wrappers, twice with wrappers and once more without.
[Position timing](timings/codec.jsonl) and [additional score timing](timings/scores.jsonl)
show 1,038 calls generating four distinct position ranges, taking 45–46% of
reader time. Prototype scoring matrix multiplication took 23–25% in the second
run. These are nested in the row measurements above.

## Reproduction

Use the original [dependencies](../README.md) and the indicated Sophia source.
Set `SOPHIA_SRC` to that worktree's `src` directory. From this directory run

```bash
export CLISTE_DEPS FOUNDRY_SRC SOPHIA_SRC
bash run.sh new-run
bash codec.sh > new-run/codec.jsonl
bash codec.sh --scores > new-run/scores.jsonl
sha256sum -c SHA256SUMS
```

## Offline conversation comparison

[Four separate processes](turns.jsonl) ran the same three messages with
the real Sophia delivery coordinator, encoder, Cliste memory and decoder
and an in-memory journal double. The sequence was before, after, after,
before. Each process started a fresh life. The second message should recall
the first sentence exactly. The first and unrelated third should recall
nothing. Both attempts at each revision produced those answers and identical
material and cue hashes per turn.

| Sophia revision | Write rows | Rows decoded | Rows re-encoded to verify | Turn times in ms, first run | Second run |
| --- | ---: | ---: | ---: | --- | --- |
| Before `c01c10ab9b7c2ae8f294b4deedf93bd7a031c7c8` | 23 | 20 | 20 | 344, 62, 31 | 342, 57, 33 |
| After `d420826cc4673101999e8a1be0f45e7c4d18934d` | 23 | 5 | 0 | 325, 41, 10 | 474, 57, 18 |

The five remaining rows came from the quoted event. The earlier reader
verified every read by encoding its result. Zero counts are omitted from
the JSON. These are repeated fixtures on a shared host during other tests.
They show which work disappeared. They do not establish an end-to-end
speedup or measure continuous sensor workloads.

For this comparison only, use Python 3.12 and the Sophia development
environment with locked Cliste wheels and Foundry as above. Set `BEFORE`
and `AFTER` to clean source roots for the indicated Sophia revisions.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for label in before after after before; do
  code=$BEFORE
  if [ "$label" = after ]; then code=$AFTER; fi
  PYTHONPATH="$code/src:$code/tests/unit/cognition:$FOUNDRY_SRC:$CLISTE_DEPS" \
    python -B profile_turns.py "$label"
done
```
