# One reading, two meanings

**A single trained reader adapted to a local reversal while preserving
the meaning of the same signal in another starting state.** After eight
new observations in the affected state it answered both questions
correctly in 459 and 478 of 512 paired histories across two training
runs. The previous unfiltered models got 55–88. Simply filtering the
previous recurrent reader's memories by starting state got 454–467.
The experiment supports using context and order together. The benefit
of the more complex reader over filtering alone is uncertain.

[Interactive replay](report.html) · [Frozen protocol](protocol.md) ·
[Counts](run-01/scores.csv) · [Paired changes](run-01/differences.csv) ·
[Same-reading check](same-reading.csv) · [Previous study](../learned-transitions-20261231/README.md)

## Ask both questions

In each binary layout two sources experienced the same 48 past events.
The starting states occurred 24 times each, in shuffled order. The focal
source followed a mapping with 95% fidelity. It initially reported either
the outcome or its opposite. The alternative agreed with the outcome
70% of the time. Then only one starting state changed the focal signal's
meaning. The study varied the number of past examples of that change
while keeping the other state's history fixed. No boundary was disclosed.

Two separate decisions used the same history, one per starting state.
The focal report was identical for both and the correct answers were
opposites. Each decision committed to a source before revealing any
current reading. Only its chosen reading was available for prediction.
The learner never saw the other decision. Grading used the later state
after both forecasts were committed. In the first layout, seed 811 read
0 twice and correctly predicted 1 from start 0 and 0 from start 1.

| Correct out of 512 after eight changes in the affected state | Changed | Unchanged | Both |
| --- | ---: | ---: | ---: |
| Combined reader 811 | 477 | 475 | 459 |
| Combined reader 812 | 485 | 482 | 478 |
| Earlier recurrent 461 | 306 | 274 | 88 |
| Earlier recurrent 462 | 309 | 246 | 55 |
| Earlier unordered 371 | 99 | 484 | 72 |
| Earlier recurrent 461, filtered by starting state | 466 | 483 | 454 |
| Earlier recurrent 462, filtered by starting state | 474 | 485 | 467 |
| Per-state frequency table, all history | 249 | 485 | 228 |
| Per-state frequency table, last eight | 474 | 469 | 454 |
| Discounted agreement in this state | 464 | 477 | 447 |
| Moderate source taken literally | 353 | 348 | 245 |

Both training seeds passed the predeclared comparison. For the unchanged
question, relative to no change anywhere, seed 811 gained one answer
and lost one. Seed 812 gained two and lost none. This is a comparison
against the corresponding unchanged probe on exactly the same layouts.

As an additional check after scoring, the two readers selected the
focal source on **both** questions in 421 and 479 layouts. They answered
both correctly in 403 and 455 of those respectively. These are selected
subsets. Use the full 512-case denominator for policy comparisons.
Removing starting-state information cut the overall paired count to
170 and 135. Reversing the histories cut it to 21 and 18. Scrambling
the attachment of observations to events gave 130 and 145.

## How quickly did the interpretation change?

| New observations in affected state | Combined 811 | Combined 812 | Filtered 461 | Filtered 462 | Last eight |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 21 | 8 | 9 | 3 | 25 |
| 1 | 173 | 72 | 51 | 23 | 80 |
| 2 | 291 | 317 | 149 | 121 | 170 |
| 4 | 396 | 440 | 380 | 362 | 274 |
| 8 | 459 | 478 | 454 | 467 | 454 |
| 12 | 464 | 479 | 469 | 474 | 454 |
| 24 | 466 | 480 | 482 | 485 | 454 |

Every cell counts pairs with two correct forecasts. With no evidence of
a reversal, the readers usually retained the old interpretation. The
combined readers adapted sooner than the filtered readers in these
cases. With 24 fresh examples both filtered readers scored higher.
The last-eight rule happens to match the declared primary exposure
exactly. The full curve shows the cost of the fixed window.

At eight examples the difference versus filtered seed 462 was −1.56
percentage points for seed 811 (8 gains, 16 losses, approximate 95%
interval −3.43 to +0.31) and +2.15 for seed 812 (16 gains, 5 losses,
+0.40 to +3.89). Intervals use the sample standard error of each
layout's paired difference. They describe variation across these
generated layouts only. Training seeds, paired probes and observation
counts reuse layouts. They do not multiply the independent sample size.
The intervals are descriptive, with no multiple-comparison adjustment.

## Other ways to fail

* In the crossed-source test, one source was informative in each state
  and random in the other. The trained readers selected the useful
  source for **both** states in 491 and 509 layouts. The per-state
  table did it in all 512. Exact paired forecasts were 452 and 460,
  against 463 for the table. Changing sources alone earns no credit.
* With a continuous chain of observations, each later state became the
  next start. The changed-state query scored 479 and 483 out of 512.
  The last-eight table got 479. The chain tests consecutive inputs.
  State values were sampled uniformly, with no causal action model.
* Four symbols were absent from training. A local cyclic remapping
  yielded 386 and 431 correct pairs. The last-eight table got 373.
  This was harder than the binary test and used the same categorical
  comparison mechanism. It does not establish general reasoning about
  arbitrary states.
* With both states reversed after eight new observations each, the
  combined readers got 456 and 466 pairs correct. Removing starting state
  gave 462 and 478. Context can split evidence that would be useful pooled.

## What the learner received

For each hypothetical report and outcome the adapter supplies a sequence
of three comparisons per prior event. Did the respective starting states,
reports and outcomes match within their roles? A shared LSTM reads each
sequence and scores possible outcomes. A second head anticipates the
forecast's chance of success before a reading is revealed. The training
target comes from comparing the forecast to what subsequently occurred.
A supplied scheduler selects the higher value, breaking ties by first
offered. It commits exactly one read. There is no abstention option.

The architecture explicitly supplies role comparisons and order, and
treats consistent renaming of symbols alike. It supplies no source
reliability, change indicator, cross-role agreement, preferred source or
inversion instruction. Training generated fresh forced observations of
one source at a time on two- and three-symbol tasks. Evaluation used
frozen weights. All 48 past samples from **each** source were supplied.
The experiment does not show how Sophia would obtain those samples on
her own or decide to revisit a neglected source.

A separate integration check used the first layout of the local eight,
crossed, chain and four-symbol tests. Sophia's continuing memory admitted
576 linked reading and subsequent-state events using its test journal.
After reopening, an adapter restored chronology and provenance and
supplied the histories to the readers. All 14 choices, readings and
forecasts matched the saved tensor runs. The predictors remain in the
research harness. No production Sophia or Cliste policy changed.

## Reproduce

For run 01 the [plan](protocol.md) was committed at
`52ba1a658d28840467459546ff2076fd7e2b3157`, training at
`7254ef4257e5f7f7e38f2e95368e8f66d6b6182b` and evaluation at
`cd7e3e9cb5efc80833a6c01485439df594afdea8`. The prior sibling study
holds the comparator weights and memory adapter. The
[manifest](run-01/SHA256SUMS) covers weights, training curves, sealed
choices and forecasts, input histories, reports, truth, native replay
and scores. Compressed JSON lines have one record per condition and
probe. Arrays share the layout index. Probe 0 is the changed state in
the local conditions. Probe 1 is unaffected. Seeds start at 102000,
112000 for chains and 122000 for four symbols.

From this directory, standard Python can verify the recorded evidence.

~~~bash
set -eu
(cd run-01 && sha256sum -c SHA256SUMS)
python -B score.py run-01
python -B report.py csv | diff -u same-reading.csv -
python -B report.py html | diff -u report.html -
~~~

Use Python 3.12.14, PyTorch 2.8.0+cpu, Sophia's development dependencies,
`SOPHIA_SRC` at `a01857e89324177d04216d3ed3c6ea592e279e72`,
`FOUNDRY_SRC` at `da8e181ed113efe8f1e2bb893eee9608dd278a69`, and
`CLISTE_DEPS` pointing to the installed Cliste core and codecs 0.3.1.
Keep assertions enabled. Use a new output directory for training.
Fresh native runs assign new occurrence identifiers.

~~~bash
set -eu
export PYTHONPATH="$PWD/../learned-transitions-20261231:$SOPHIA_SRC/src:$SOPHIA_SRC:$FOUNDRY_SRC:$CLISTE_DEPS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OTEL_SDK_DISABLED=true
python -B -m unittest -v test_context
python -B fit.py fresh
for phase in choose forecast reveal; do
  python -B evaluate.py fresh "$phase"
done
python -B score.py fresh
python -B recalled.py fresh fresh/native.jsonl
diff -u run-01/scores.csv fresh/scores.csv
~~~
