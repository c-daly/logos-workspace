# Paired camera recall, 31 December 2026

## Results

The first all-source query took 500–777 ms less live and 465–588 ms less
after restart in the two pairs. The savings held in both orders. All 40
requests, including eight instrumented calls, returned the expected source
statuses and values. Each revision admitted the same material and cue hashes.
The table reports medians of the two measurements per revision in milliseconds.

| Request | Live A | Live B | Change | Restored A | Restored B | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All sources | 1902.9 | 1264.7 | −33.5% | 1781.3 | 1254.6 | −29.6% |
| Camera | 2044.8 | 1381.6 | −32.4% | 1836.9 | 1284.3 | −30.1% |
| Absent LiDAR | 61.3 | 63.7 | +3.8% | 55.8 | 64.8 | +16.2% |
| Repeat all sources | 2073.3 | 1322.4 | −36.2% | 1895.5 | 1450.5 | −23.5% |

| Run | Live first call (s) | Restored first call (s) |
| --- | ---: | ---: |
| 1 · A | [1.959](1-c01c10a/paired-live.jsonl) | [1.899](1-c01c10a/paired-restored.jsonl) |
| 2 · B | [1.182](2-d420826/paired-live.jsonl) | [1.311](2-d420826/paired-restored.jsonl) |
| 3 · B | [1.347](3-d420826/paired-live.jsonl) | [1.198](3-d420826/paired-restored.jsonl) |
| 4 · A | [1.847](4-c01c10a/paired-live.jsonl) | [1.664](4-c01c10a/paired-restored.jsonl) |

In every counted call both revisions decoded 346 MIRA rows and 32 Skala
rows. Verification re-encodes fell from 378 to zero. MIRA row decoding
alone took 93.5–95.3% of B's elapsed time. Empty queries showed no consistent
gain. The host was shared and two pairs of one scene give limited evidence
about other loads, image sizes or conversation latency.

## Measurement

Replay the [two original stationary observations](../../run-02/live.jsonl)
through the ordinary Sophia owners on the CPU. Keep all 2,304 camera bytes
inline as numeric JSON. Use four fresh disposable databases in order A, B,
B, A. Pair runs 1 and 2, then 4 and 3. The input is one scene repeated
under different process and load conditions.

| Revision | Sophia commit | Role |
| --- | --- | --- |
| A | `c01c10ab9b7c2ae8f294b4deedf93bd7a031c7c8` | Original reader. Identical `src` tree to `run-02` at `9c37ea5` |
| B | `d420826cc4673101999e8a1be0f45e7c4d18934d` | Single-pass reader with source digest |

For each run, start a live client, admit and read back the original sensor
values, close cleanly after the queries, then repeat the queries in a new
client opening the owners in reverse order. Check both original material
and cue digests at admission. The timers cover each `BodyMemories.recall`
call, with all checks on returned statuses, source names and measurement
values afterward. Startup has a separate clock. Each client has 200 seconds.

The primary measurement is the first query of all three lives per process.
Follow with camera, absent LiDAR and another all-source request. These calls
have no instrumentation inside Sophia. A final all-source call counts row
operations separately. The profiler can read the saved inputs in both
processes. The [fresh simulation](../../run-03/verification.json) independently
checks restart with no access to the observations or simulators.

## Reproduction

Use the [pinned dependencies](../../README.md), including the original image
IDs, and clean Sophia source trees at A and B. Set `BEFORE` and `AFTER` to
their respective roots. From the parent `latency` directory run

```bash
set -eu
export CLISTE_DEPS FOUNDRY_SRC
mkdir new-pair
for run in 1-c01c10a 2-d420826 3-d420826 4-c01c10a; do
  case "$run" in
    *c01c10a) export SOPHIA_SRC="$BEFORE/src" ;;
    *d420826) export SOPHIA_SRC="$AFTER/src" ;;
  esac
  bash run.sh "new-pair/$run" --paired
done
python3 -B summarize_pair.py new-pair
(cd paired && sha256sum -c SHA256SUMS)
```
