# Training for useful evidence

[Explore the reversal histories](report.html) · [Initial experiment](protocol.md) ·
[Raw observations](reserve.md) · [Extended practice](extension.md) ·
[Prior attention study](../trained-attention-20261231/README.md)

## What was trained

A source can be useful even when its report almost always disagrees
with the subsequent observation. A good test asks which source the
actor will read **before** it sees either current report, then checks
the next state it predicts with the one it chose. The actor never sees
a reliability score, critique, source name, literal agreement count or
instruction to reverse a signal. It is trained from past triples of
starting state, signal and subsequently observed state.

Each training example forces observation of a fresh synthetic source.
One head predicts the next state after a reading. A second head sees
the history and starting state and estimates the chance that the first
head will predict correctly. Its training target is computed by comparing
that forecast with the later observed state. Only the forecast loss
updates the shared representation. At test time a supplied scheduler
chooses the higher estimated value, breaking ties in presentation order.
Weights are frozen. The source histories change. All 48 historical
readings from **each** source are supplied, including observations of
sources the actor might have declined to sample for itself.

Starts and next states are drawn independently and uniformly. The signal
depends on both via a hidden mapping. The task tests how a learner uses
evidence for an outcome. It does not require learning how actions cause
a sequence of states or predicting from the start alone. In the binary
switch condition, the same reading means opposite things at different
starts. The moderate alternative has 70% agreement in binary cases and
65% with four states. The evaluator alone knows which source is which.

Each condition uses 512 independently seeded histories, with matched
changes to those same cases across conditions. Flipping the polarity,
altering the starting-state dependence or varying how much changed
history is visible does not create new independent cases. Scores below
are counts out of 512. New histories can reuse a familiar mapping or
event. This is transfer to fresh histories, with an extra alphabet-size
test in run 01. No uncontrolled real-world data was used.

## Learning from raw states

For the follow-up, the LSTM takes three ordered bits per prior event,
a current starting bit and, only after the choice, one reading bit.
There are no match counts or symbol symmetries in this architecture.
Both training curricula include sources that can be wrong in a consistent
way. In the changing curriculum, half the examples also invert the
mapping at a randomly chosen point. Each pair shares the same initial
parameters, random draws, model and training budget. No rule rewards
choosing either extreme. See [ordered.py](ordered.py).

After 2,000 steps in [run 02](run-02/summary.csv), three of four
learners beat the moderate alternative on both extremes. Seed 461 with
stable practice failed, getting 239 and 342 versus 363. Both changing
learners beat the moderate alternative after four new readings. They
got 418 and 395 correct. The learned behavior was sensitive to training
length and initialization.

[Run 03](run-03/summary.csv) reproduced the first 2,000 training steps
exactly for all four models and continued to 6,000. All comparisons
below use **the same fresh histories** for both lengths of practice.
The moderate alternative got 383 correct, and the untrained models
got 260 correct in both extreme conditions.

| Practice and seed | 95% at 2,000 | 5% at 2,000 | 95% at 6,000 | 5% at 6,000 | Reads of 5% source at 6,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable 461 | 209 | 329 | 478 | 478 | 512 |
| Stable 462 | 478 | 477 | 478 | 478 | 512 |
| Changing 461 | 458 | 477 | 477 | 478 | 510 |
| Changing 462 | 476 | 475 | 478 | 478 | 512 |

On the 5% condition, every long run won 122 and lost 27 cases against
the moderate source. These are paired gains and losses, not four
independent samples of 512. The trained models learned to use the bad
source. The hand-coded rule that chooses the furthest from 50% and
reverses a below-chance signal also got 478. Training provided an
advantage over that rule when the source changed.

### Recovery after the signal changed

The same binary source went from 95% agreement to 5%. Each row changes
only how many of its 48 prior observations show this new behavior.
Scores are correct forecasts on the 512 run 03 cases after 6,000 steps.

| New observations | Stable 461 | Stable 462 | Changing 461 | Changing 462 | Explicit rule | Recent table |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 35 | 34 | 37 | 36 | 34 | 54 |
| 1 | 36 | 34 | 106 | 88 | 34 | 66 |
| 2 | 37 | 34 | 357 | 389 | 34 | 89 |
| 4 | 43 | 34 | 461 | 464 | 35 | 128 |
| 8 | 61 | 44 | 478 | 478 | 57 | 234 |
| 12 | 133 | 172 | 478 | 478 | 147 | 318 |
| 24 | 389 | 384 | 478 | 478 | 379 | 468 |
| 48 | 478 | 478 | 478 | 478 | 478 | 468 |

At tested counts, the changing models first beat 383 at four and two
observations respectively, and stayed above it. Both stable models
first exceeded 383 at 24. By four observations, the changing models
chose the reversed source 472 and 494 times. Reversing the order of
those same histories reduced their correct forecasts to 40 and 36.
Scrambling the past outcome attachments reduced them to 232 and 277.
Earlier observations alone could not reveal an unannounced future change.

### Where the raw approach failed

When the interpretation depended on the starting state, the extended
models scored 337–376. All four fell below the moderate alternative.
Removing start information gave 342–379 with no consistent loss.
The first architecture and a per-start table each scored 478 on
these same cases. With a random source the raw models scored 337–371
and with a constant source 329–371. Stable practice did better than
changing practice on these controls. The ability to revise an association
can cost accuracy on noise.

This shows a tradeoff between exploiting context and adapting through
time in these particular learners. No single tested learner demonstrated
both capabilities reliably. A next test could give the order-sensitive
learner experience grouped by starting state, while keeping when and how
each source changes hidden. The harder practical question is how to
obtain enough diagnostic observations when attending to one source
means missing another.

## What the first learner supplied by design

Run 01 counted the eight ways a past triple could match a hypothetical
triple in its three respective roles. Shared learned functions forecast
the next state and score the prospective read. This architecture treats
a consistent renaming of any role's symbols identically. Even untrained
weights preserve that symmetry. This is why the paired binary extremes
must be interpreted together. The raw ordered follow-up removes this
assumption.

| Situation | Source choices | Correct forecasts | Per-start table | Moderate alone |
| --- | ---: | ---: | ---: | ---: |
| 95% literal agreement | 512 | 490 | 489 | 361 |
| 5% literal agreement | 512 | 490 | 489 | 361 |
| Meaning switches with binary start | 512 | 490 | 489 | 361 |
| Four symbols, fixed cyclic shift | 512 | 486 | 450 | 334 |
| Four symbols, shift depends on start | 490–502 | 471–478 | 450 | 334 |
| Four symbols, uniformly wrong | 26–40 | 301–307 | 259 | 334 |

Ranges cover all three training seeds. The first two columns refer to
the learned policy. Other columns give correct forecasts. Training used
only two and three symbols. Removing the starting state from the binary
switch case or scrambling the links to subsequent observations reduced
performance. A pooled table reached 490 on both fixed binary extremes
and 486 on the fixed four-way shift. The ambiguous four-way case exposes
a limit. Knowing that a report is wrong still leaves three possible
outcomes. Although the learner usually switched to the moderate source,
it sometimes misinterpreted what it read and lost to taking that source
literally.

Immediately after reversal, all three models got 22 correct. With 24
new and 24 old observations they got 350–359, against 483 from a
table restricted to the last 24. Counts discard order.

## Sophia integration and reproducibility

Training and the large statistical test used generated tensors outside
production Sophia. [native.py](native.py) separately admitted two readings
and one linked later observation per transition through Sophia's
`ExperienceCoordinator`. It closed and reopened the continuing memory
with a test journal, recalled the recorded material and checked event
identity, provenance and attachment before forecasting. A supplied
adapter restored chronology and grouped the readings by source.
On case zero of four conditions each in runs 01 and 03, all 1,152
events and all 32 tested policy decisions and forecasts matched the tensor
replays. This checks use of recalled observations on a small subset.
It does not establish that production Sophia has acquired these weights,
discovers the groupings, samples the necessary evidence or uses this
reader in live decisions. The critic's grades are absent throughout.

Each directory retains the original and trained weights as JSON, learning
curves, histories, choices, current readings, forecasts, subsequently
revealed outcomes and [run 01](run-01/summary.csv), [run 02](run-02/summary.csv)
and [run 03](run-03/summary.csv) paired counts. In the CSV, `focal` is the
number of reads of the source under test, `correct` scores all forecasts,
and `wins` and `losses` are against taking the moderate source
literally. Each condition's arrays share a case index. The evaluator
commits choices by digest before exposing reports and commits forecasts
before exposing outcomes. Source code and generation seeds are public
for audit. This is procedural separation, not a process sandbox.

| Run | Training revision | Selection and forecasting revision | Manifest |
| --- | --- | --- | --- |
| 01 | `3894f1896dc2caf0142891e59bc1868b0f647d37` | `628cfe9de85b2ae5ccb3ff8402e66ad008086bfb` | [Hashes](run-01/SHA256SUMS) |
| 02 | `6bcc4463b1b169cc73db1d989c097b7bb43aa606` | `a3f229fbb639ba1f77a0749c009813185a6c5665` | [Hashes](run-02/SHA256SUMS) |
| 03 | `cdcdb202c057adb4de11824e8ac374f818cd2f03` | `a0629daa146bb9f2272933973c1ebe2365f366d2` | [Hashes](run-03/SHA256SUMS) |

Use Python 3.12.14 with assertions enabled. The audit and display use the
standard library. From this directory run the following checks.

~~~bash
set -eu
for dir in run-01 run-02 run-03; do
  (cd "$dir" && sha256sum -c SHA256SUMS)
  python -B audit.py "$dir" | diff -u "$dir/summary.csv" -
done
python -B report.py | diff -u report.html -
~~~

To replay weights and the memory checks, use PyTorch 2.8.0+cpu and
Sophia's development dependencies. Set `SOPHIA_SRC` to Sophia
`a01857e89324177d04216d3ed3c6ea592e279e72`, `FOUNDRY_SRC` to
`da8e181ed113efe8f1e2bb893eee9608dd278a69` and `CLISTE_DEPS` to the
directory containing Cliste core and codecs 0.3.1. The following commands
generate fresh outputs. Keep the recorded directories for the initial
reader, original checkpoints and control comparisons. Native event IDs
are newly generated on each run.

~~~bash
set -eu
export PYTHONPATH="$PWD:$SOPHIA_SRC/src:$SOPHIA_SRC:$FOUNDRY_SRC:$CLISTE_DEPS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OTEL_SDK_DISABLED=true
python -B -m unittest -v test_reader
python -B train.py first
python -B ordered.py second
python -B ordered.py third --extended
for dir in first second third; do
  for stage in select predict reveal; do
    python -B trial.py "$dir" "$stage"
  done
  python -B audit.py "$dir" > "$dir/summary.csv"
done
python -B native.py first first/native.jsonl
python -B native.py third third/native.jsonl
~~~
