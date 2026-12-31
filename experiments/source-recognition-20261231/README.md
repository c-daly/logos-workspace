# One object, two views

[Interactive replay](report.html) · [Frozen protocol](protocol.md) · [Scores](run-01/summary.json) · [Per-query results](run-01/grades.jsonl)

Can an overhead range scan identify the corresponding side view among
four similar profiles, including cases where the profile is absent?

**The experiment demonstrates sensor calibration on synthetic profiles.**
Sophia preserved the two sources. An external reader fit to 48 paired
examples identified all 64 present profiles and correctly rejected all
32 absences per camera orientation. A geometric rule with known scale
and orientation did just as well. Sophia's recall interface supplied
the observations and their provenance. It made no correspondence decision.

## What went through Sophia

[Two synthetic sources](observe.py) used separate body memories, sensor
sessions and clocks. The source names stand in for stationary instruments.
No hardware, motion or live conversation was involved. The harness used
Sophia's `BodyMemories` and `ContinuingMemory` with the in-process test
journal in place of the database. It closed and reopened the memories in
each batch. The checks cover that lifecycle within one process.

- All 512 observations retained their measurements, event IDs, session
  and source across 68 sessions. All 34 generic recalls returned both sources.
- In each batch a lookup for the first exact range sample returned
  `supported` on the range side and `no_match` on the camera side.
  That query filters by sensor and measurement. It cannot evaluate
  whether a silhouette depicts the same profile.

## What the reader had to infer

Every object had eight columns with the same set of heights in each
half. In each [gallery](reliefs.py), swapping just the 40 and 80 mm
columns gave a close lookalike. Each half of a present scan agreed with
two views. Each absent scan still shared one half with a gallery member.
Training and evaluation shared no complete profiles, no left halves
in the left position and no right halves in the right position. A half
could recur on the opposite side.

Training supplied the correspondence by aligning 48 pairs per mounting.
At evaluation, the [controller](experiment.py) chose the calibration for
the installed orientation, shuffled presentation independently of the
scans and sent one scan and all four silhouettes at a time to a separate
Python process. It sent numeric inputs and model parameters only.
No object identifier, session, capture time, light reading, outcome or
other test query entered a decision.

The [reader](reader.py) averaged adjacent pairs of pixel column heights
and fit an affine map to eight distances using NumPy least squares.
Column grouping, paired exposure, the candidate set and the 18 mm maximum
error rule were supplied. More than one compatible view meant ambiguity.
Zero meant no match. Missing sensing had a separate result. The harness
recorded and hashed choices before [scoring](score.py) and retrieving
the selected camera event's light measurement.

## Results per orientation

The two mountings repeat the same 16 galleries with identical noise draws,
a reversed camera axis and a fresh presentation order. Counts below hold
separately for both. Reused halves, queries within a gallery and mirrored
repetitions are dependent.

| Method | Correct links / 64 | Correct absences / 32 | Wrong links / 96 | Ambiguous / 96 |
| --- | ---: | ---: | ---: | ---: |
| Learned from pairs | 64 | 32 | 0 | 0 |
| Geometry with correct orientation | 64 | 32 | 0 | 0 |
| Other mounting's learned calibration | 2 | 32 | 2 | 0 |
| Training pairs offset by 17 | 0 | 32 | 0 | 0 |
| Nearest training exemplar | 0 | 32 | 0 | 0 |
| Always choose first | 16 | 0 | 80 | 0 |
| Left half or right half alone | 0 | 16 | 0 | 80 |

The other calibration missed 60 real matches. Both scrambled pairs and
nearest exemplars rejected everything. Each half alone left 64 present
and 16 absent scans ambiguous. Removing either sensor yielded 96 unavailable
results. Reversing presentation preserved the learned matches.

For all 64 correct learned links, the scorer recovered the light reading
from the right event. Always choosing the first view gave the correct lux
value on 32 present scans by coincidence or correct attribution. Only 16
came from the right event. This checks a consequence of the link. The
scorer supplied the follow-up lookup.

## How much calibration was necessary?

An [exploratory check](orientation.py) after scoring tried both directions
using known geometry. It resolved 62 of 64 present scans and rejected all
32 absences with no wrong links. [Two cases](orientation.csv) admitted both
directions. In the replay, select gallery 7, scan 1 or 3 and compare
**Either orientation** with **Other camera’s calibration**. The replay
numbers galleries and scans from one. The data files start at zero.

The first paired example alone selected the correct orientation with
maximum errors of 8 and 48 mm for the two alternatives. That rule then
tied the full fit. Four of 48 training profiles were compatible with both
directions, so a single arbitrary example need not suffice.

Known scale, aligned columns, small bounded noise and fixed camera position
make this a constrained task. The data support transferring a calibrated
relationship to unseen profiles. They leave open how Sophia would discover
pairings, generalize to unconstrained scenes or distinguish identical copies.

## Reproduce

The [protocol](protocol.md) was frozen at `ab35dbb`. Capture used
`d6e408a`. The [observations](run-01/observations.jsonl) and reader
were recorded at `b69c0ba`. See the [versions](run-01/versions.json)
and [run manifest](run-01/SHA256SUMS). Use Python 3.12 with NumPy 1.26.4
installed in the interpreter environment. The comparison tests replay
every decision and check the original fitted weights. For exact replay
use the same numerical libraries and thread settings.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
(cd run-01 && sha256sum -c SHA256SUMS)
python -B -m unittest -v test_views
python -B score.py run-01
python -B orientation.py | diff -u orientation.csv -
python -B report.py | diff -u report.html -
```

For a fresh capture, use Sophia's test environment at
`a01857e89324177d04216d3ed3c6ea592e279e72` with Foundry at
`da8e181ed113efe8f1e2bb893eee9608dd278a69`. Point `SOPHIA_SRC` and
`FOUNDRY_SRC` to those checkouts and `CLISTE_DEPS` to the directory
containing cliste-core and cliste-codecs 0.3.1. Run from this directory
with a new output folder. Event and session IDs vary between captures.

```sh
export PYTHONPATH="$PWD:$SOPHIA_SRC/src:$SOPHIA_SRC:$FOUNDRY_SRC:$CLISTE_DEPS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OTEL_SDK_DISABLED=true
python -B observe.py fresh
python -B experiment.py fresh fit
python -B experiment.py fresh select
python -B score.py fresh
diff -u run-01/summary.json fresh/summary.json
```
