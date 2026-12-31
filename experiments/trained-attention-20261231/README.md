# Learning which body to read

**After twelve practice rounds the selector answered 176 of 224 questions
using 176 reads.** Always choosing the same body answered 112 with 192 reads.
One read per tick capped the score at 176. The critic's advice after one
round already reached that cap in replay. The delay was in how the
actor accumulated credit for following the advice.

[Explore the actual choices](report.html) · [Initial protocol](protocol.md) ·
[Additional practice protocol](reserve.md) · [Earlier retention study](../selective-retention-20261231/README.md)

## One goal, two bodies

The goal stayed fixed. At each tick the selector could take a detailed
range reading from either Skala or stationary MIRA, or skip both. Later
an audit requested the exact measurement whenever the range at the same
bearing had changed by at least 300 mm. A response counted only with the
right event, body, session, time, bearing and distance.

A supplied adapter tracked the last side of 500 mm at each bearing for
each stream, even when a detailed read was skipped. It showed each
candidate's previous and current band. Sophia's judgment mechanism saw
only these two bits, a fixed goal and the proposed read. The scheduler
chose the highest positive score, breaking ties by seeded presentation
order. Both sources used the same four scores. The scheduler, preview,
memory for the previous band, query and grading rule were supplied.
Counting reads excludes that work.

Training forced a read of every example on Skala alone, one example of
each preview per round. Sophia's `JudgmentHistory.judge` committed a reply
before receipt of the detailed reading. The fixture checked the native
readback and used `review` to teach whether the reading answered a request.
The final four `action_value` scores survived closing and reopening the
training journal. The runner cached them and committed all selections
before test intake and grading.

The two native arms ran independently through `BodyMemories` and
`recall(sensor="range")` with Sophia's test journal. The other policies
used only their selected subset of the unrestricted arm's returned events.
No later request could be answered from a preview alone. Both native arms
returned every admitted sample in both runs. These are synthetic scalar
streams with a test persistence layer. No deployment, motion, live
sensors, learned perception or autonomous scheduling took place.

## What practice changed

Run 01 failed the planned comparison. The trained selector answered
100/224 on ordinary streams with 100 reads. Either fixed body answered
112 with 192 reads. The selector skipped 76 ticks with at least one
request. It got 64 of 128 sole-source requests. Reversed feedback gave
0 answers from 78 reads and shuffled feedback gave 0 from 0. Omitting
near-to-far practice gave 0 answers and omitting far-to-near gave 100.
The omitted preview scored zero in both cases. Neither direction taught
the other. A direct success table and a hand-written change rule each
answered 176 with 176 reads.

The [second plan](reserve.md) was frozen after that failure. It retained
the first 16 training examples and replies, extending practice to 48
examples. On the **same new ordinary streams** the four-round actor
answered 104 and the twelve-round actor answered 176. They differed by
72 additional useful reads, including 64 on ticks with a single request.
The longer practice beat each fixed body on every one of the 16 paired
histories. It caught both sides of all 16 changes in which body alone
was needed on successive single-request occasions.

| Run 02 selection | Exact answers / 224 | Reads | Unused reads |
| --- | ---: | ---: | ---: |
| No practice, zero scores | 0 | 0 | 0 |
| Actor after 1 round | 85 | 138 | 53 |
| Actor after 2 through 11 rounds, each | 104 | 104 | 0 |
| **Actor after 12 rounds, native** | **176** | **176** | **0** |
| Critic advice after 1 or 4 rounds | 176 | 176 | 0 |
| Direct table from feedback | 176 | 176 | 0 |
| Read on a change of band | 176 | 176 | 0 |
| Only current band, balanced labels | 0 | 0 | 0 |
| Fixed body, alternating, first or second offered | 112 | 192 | 80 |
| Reversed feedback after 12 rounds | 0 | 144 | 144 |
| Both bodies, unrestricted, native | 224 | 384 | 160 |

There were 128 ticks with one request, 48 with two and 16 with none.
The trained selector got all 128 single requests, one of each competing
pair and skipped all 16 quiet ticks. Reversing presentation changed 16
choices while preserving the score. The change rule and the actor also
differed on 16 choices. Equal totals can hide different evidence.

### Why the first error persisted

| Preview | First reply | Next advice after one example | Actor after 4 | After 11 | After 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near → near | −10 | −10 | −10 | −10 | −10 |
| Near → far | +1 | +1 | +4 | +11 | +12 |
| Far → near | −10 | +1 | −7 | 0 | +1 |
| Far → far | +1 | −10 | −10 | −10 | −10 |

Sophia's `goal_evaluation.py` uses Cliste 0.3.1's `appraise` for advice
and `practice` for action value. Feedback corrects the critic. The actor
keeps the original reply. A rejection sets the value to −10 and each
later approval adds one. The strict positive cutoff kept far-to-near
reads out until round twelve. At seed 72500 in the default replay,
tick 105 is an example. Round four skipped Skala's 248 mm reading and
round twelve retained it. Forced exploration provided the additional
examples. A selector with no way to revisit a skipped option might never
recover.

[Initialization replay](sensitivity.csv) enumerates all 16 possible sets
of first replies. It uses the released credit function and the same
deterministic feedback. At rounds four and eleven the possible answer
counts were 0, 104 and 176. At twelve all reached 176. This calculation
checks dependence on the initial replies. Only seed 91 ran through the
native journal. These are neither additional independent trials nor
estimates of how often each initialization occurs.

## What the preview hides

In two matched scenes one stream stayed close to the boundary. A change
of band there was too small to matter. All previews and choices stayed
identical across the three versions of each history. On the 48 original
conflicts, one twin required one body and the other twin required the
other. A fixed selection given the same previews can only satisfy one of
those two requests. Each twin individually permits 112 answers with
knowledge of the true changes.

| Scene, each twin separately | Requests | Trained answers | Reads | Unused reads |
| --- | ---: | ---: | ---: | ---: |
| Run 01, either narrow stream | 112 | 50 | 100 | 50 |
| Run 02, either narrow stream | 112 | 88 | 176 | 88 |

Both runs used eight generated layouts, each with two assignments to
body names and three paired scenes, 12 decisions each. Only two underlying
timing patterns varied by seed parity. Exact distances were disjoint
between practice and testing. All four ordinary preview classes were
familiar and the preview change perfectly predicts the ordinary audit.
This supports learning a small preference table. A simple rule explains
the same performance. The evidence does not establish transfer to a new
type of cue. A next test could vary the reliability of each source over
time, charge for a clarifying read and compare current advice, accumulated
credit and a recent-success table on the same feedback.

## Evidence and reproduction

| Run | Frozen protocol revision | Measured runner revision | Evidence |
| --- | --- | --- | --- |
| 01 | `52a8b5570ad04976d5a04d50d7a073a16105a5ae` | `c259648a4cd566d5ebcfe07d3161f4a21410726a` | [Summary](run-01/summary.json) · [Manifest](run-01/SHA256SUMS) |
| 02 | `efdd6f5fe07163e81c87b11da7d4d753a9dcc87c` | `22a306938f340727e4120734947604a4c3af4364` | [Summary](run-02/summary.json) · [Manifest](run-02/SHA256SUMS) |

Each run retains the examples, commitments, judgment history per arm,
scores, all per-tick choices, event identifiers, retrieved measurements,
per-case grades and times. Median admission per selected sample was
37.8 ms in run 01 and 37.0 ms in run 02. Median native recall per history
was 52.4 and 86.2 ms respectively, versus 164.1 and 157.6 ms for both
bodies. These are CPU fixture times, excluding training, preview work,
startup and audit. They do not measure conversation latency.

From this directory, verify the evidence and rebuild the display with
standard-library Python. Keep assertions enabled.

~~~bash
set -eu
for dir in run-01 run-02; do
  (cd "$dir" && sha256sum -c SHA256SUMS)
  python -B verify.py "$dir"
done
python -B -m unittest -v test_attention
python -B report.py | diff -u report.html -
~~~

For native runs use Python 3.12.14, PyTorch 2.8.0+cpu and Sophia's
development dependencies. Point `SOPHIA_SRC` at Sophia
`a01857e89324177d04216d3ed3c6ea592e279e72`, `FOUNDRY_SRC` at Foundry
v0.7.7 (`da8e181ed113efe8f1e2bb893eee9608dd278a69`) and `CLISTE_DEPS`
at the locked Cliste core and codecs 0.3.1 packages. The runner imports
the sibling study's probes. Use fresh output directories. The combined
runner supports both protocols. Expect new session and event identifiers
and different timings.

~~~bash
set -eu
export PYTHONPATH="$PWD/../selective-retention-20261231:$SOPHIA_SRC/src:$SOPHIA_SRC:$FOUNDRY_SRC:$CLISTE_DEPS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OTEL_SDK_DISABLED=true
python -B sensitivity.py run-02 | diff -u sensitivity.csv -
python -B experiment.py short
python -B verify.py short
python -B experiment.py extended --reserve
python -B verify.py extended
~~~
