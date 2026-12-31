# Batched CPU recall, 31 December 2026

## Results

The first request of all sources was faster in both orders, saving
1.21–1.31 seconds live and 1.37–1.43 seconds after restart. All 40 calls
returned the expected sources and values. The original and revised readers
used identical stored material and cue hashes. These are medians in
milliseconds from two runs per revision of a single stationary scene.

| Request | Live A | Live B | Change | Restored A | Restored B | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All sources | 1519.6 | 259.1 | −82.9% | 1710.1 | 307.4 | −82.0% |
| Camera | 1591.1 | 232.0 | −85.4% | 1634.2 | 267.8 | −83.6% |
| Absent LiDAR | 119.6 | 57.7 | −51.8% | 52.5 | 68.9 | +31.3% |
| Repeat all sources | 1490.8 | 235.9 | −84.2% | 1342.0 | 272.9 | −79.7% |

| Run | Live first call (ms) | Restored first call (ms) |
| --- | ---: | ---: |
| 1 · A | [1461](runs/1-d420826/paired-live.jsonl) | [1656](runs/1-d420826/paired-restored.jsonl) |
| 2 · B | [252](runs/2-07e8202/paired-live.jsonl) | [284](runs/2-07e8202/paired-restored.jsonl) |
| 3 · B | [266](runs/3-07e8202/paired-live.jsonl) | [330](runs/3-07e8202/paired-restored.jsonl) |
| 4 · A | [1578](runs/4-d420826/paired-live.jsonl) | [1764](runs/4-d420826/paired-restored.jsonl) |

Each instrumented B call decoded MIRA's 346 rows in 22 batches and Skala's
32 rows in two. Neither revision re-encoded rows. MIRA batch decoding took
161–253 ms, or 64–74% of elapsed time in those four calls. No-match controls
did no decoding and varied in both directions. The shared host and small
sample limit precision. This comparison covers recall of the sampled image.
It does not measure capture, admission, startup, sustained video or GPU speed.

## What changed

The 32 × 24 RGB sample stays inline. Sophia still writes the same numeric
JSON and uses the same Cliste vectors. NumPy checks sensor types and converts
journal buffers. PyTorch scores the character positions. The original
MIRA material has 346 rows of 2,048 complex64 elements. Only fixed positions
and the byte alphabet are reused.

The single-pass reader scores each row in two blocks of 16 positions. At
this width an encoded row holds up to 31 UTF-8 bytes plus the end symbol.
Sophia can therefore score all 32 positions together. It processes up to
16 rows at once, bounding the largest probe tensor at 8 MiB per active
reader. Each score uses the real part of a complex inner product, obtained
by taking the real dot product of the interleaved real and imaginary
components. This avoids computing the unused imaginary output.

The reduction order can change floating-point scores. Only current CPU
records with a source digest use this path. Each row must terminate and
decode as UTF-8, and the entire reconstructed experience must match the
original digest. Older receipts retain the previous reader. No change to
Cliste, the journal schema or the sensor representation was required.

## Exploratory decoder measurement

The [probe](probe.py) reconstructed the original material, checked the
stored vector digest and required exact recovered text. It ran each option
in forward and reverse order on PyTorch 2.8.0+cpu with two threads.
[Elapsed times](probe.jsonl) include decoding and assembling the text.
The probe informed the choice of block size.

| Method | Rows per block | Forward ms | Reverse ms |
| --- | ---: | ---: | ---: |
| Original reader at `d420826` | 1 | 982.5 | 1194.3 |
| Fixed tables, 32 positions, complex scoring | 1 | 352.3 | 387.3 |
| Same, grouped rows | 8 | 250.9 | 255.1 |
| Real dot product | 8 | 204.9 | 162.8 |
| Real dot product | 16 | 162.4 | 158.1 |

The probe also changes how the winners are collected and omits confidence
output. It cannot attribute the first timing difference to position reuse
alone. This is a decoder measurement on one frame. The full request timings
below include all owners and real storage.

## Full request protocol

Use the [earlier paired protocol](../paired/README.md) with the same saved
inputs, two CPU threads, image IDs, per-client deadline and queries. The
container uses PyTorch 2.8.0+cu128 on CPU. The primary comparison is the first
unwrapped request of all sources. The second process opens the stored life
first, then starts the query timer. The final instrumented call measures
decoded rows separately. Each run has a fresh disposable database.
[Execution order](runs/sequence.txt) was A, B, B, A.

| Revision | Sophia commit |
| --- | --- |
| A, single-pass | `d420826cc4673101999e8a1be0f45e7c4d18934d` |
| B, batched | `07e8202b4d21f24a89f444c92692b471b19e1b99` |

The [fresh simulator run](../../run-04/verification.json) verifies recovery
in a separate process with no access to either simulator or the saved input.
The matched profiler can read the fixture in both phases. Unit checks also
use independently generated RGB data, a one-channel difference, reversed
readback order, repeated rows, Unicode boundaries, missing end symbols
and nonfinite inputs.

## Reproduction

The [original probe and manifest](https://github.com/c-daly/logos-workspace/tree/3aff1ba81f314303379ce51be08e53ad1ab4b51a/experiments/body-memories-20261231/latency/batch)
are preserved with the measured runs. Adding type annotations changed the
probe's checksum. All recorded inputs, outputs and timings are unchanged.

Use the [original dependencies](../../README.md). Set `BEFORE` and `AFTER`
to clean Sophia source roots at A and B. Run in the parent `latency`
directory with Sophia's Python 3.12 development environment.

```bash
set -eu
export CLISTE_DEPS FOUNDRY_SRC
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PYTHONPATH="$BEFORE/src:$CLISTE_DEPS:$FOUNDRY_SRC" python -B batch/probe.py
mkdir new-batch
for run in 1-d420826 2-07e8202 3-07e8202 4-d420826; do
  case "$run" in
    *d420826) export SOPHIA_SRC="$BEFORE/src" ;;
    *07e8202) export SOPHIA_SRC="$AFTER/src" ;;
  esac
  bash run.sh "new-batch/$run" --paired
done
python3 -B summarize_pair.py new-batch --batch-revision 07e8202
(cd batch && sha256sum -c SHA256SUMS)
```
