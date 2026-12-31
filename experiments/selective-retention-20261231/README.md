# What survives when attention is elsewhere?

Part of [LOGOS workspace #16](https://github.com/c-daly/logos-workspace/issues/16).
Two simulated sources each produce twelve readings after calibration. The
foreground source is read immediately. The peripheral source gets four slots.
Later, a request asks for range evidence from the peripheral body. Can it
recover a brief contradiction and then the evidence that conditions returned
to normal?

**Sophia returned all 1,664 admitted peripheral observations across 224
cases, including calibration.** The supplied filter determined which details
survived. Tracking both departures and returns recovered all 14 available
follow-ups after one interruption on fresh layouts. With two interruptions
it discarded the first on every layout.

Open the [interactive comparison](report.html) offline or inspect the
[per-case table](comparison.csv). On layout 64200, select two interruptions
and compare ticks 102–105 with 108–111.

## What decided what

- [The simulation](stream.py) assigns the roles, observation order and storage
  policy. Skala and `mira-sim-stationary` are distinct memory names. Each gets
  a synthetic instrument with two bearings (20° and 70°) and ranges in mm.
  This tests a shared observation interface. Neither ROS nor hardware is involved.
- [The runner](run.py) uses Sophia's real `BodyObservationSession.observe`,
  coordinator, continuing Cliste memory and `BodyMemories.recall`. Only the
  startup factory is substituted to supply Sophia's in-memory journal double.
  The runner holds each session open. The delayed delivery time is the final
  tick, while each sample keeps the original capture time.
- Two initial readings establish the usual near and far returns. The
  external filter receives those decoded anchors. At each later tick it
  sees one peripheral reading. It cannot see the future question or score.
  Each slot uses eight logical bytes for capture time, bearing, range and
  priority. Two more bytes hold either the previous range or two flags.
  The two calibration events and foreground history are common costs.
  This bounds the information retained, without equalizing Python heap sizes.
- After the buffer drains, Sophia gets the source and the sensor name
  `range`. It receives no measurement, event ID, target time or change label.
  The result is a set of observations. The differing ranges are ambiguous
  at this level. No single range describes all occasions.
- [An external reader](reader.py) runs in a new interpreter. It receives
  the requested body, the decoded observations and a fixed list of times
  on standard input. It uses no files for evidence. Process separation
  here checks the call boundary and is not a filesystem security boundary.
  It compares the recalled range with the original side of the midpoint
  for that bearing. A missing or duplicate occasion gives `unknown`.
  No recognition, voluntary direction of attention or native belief revision
  can be inferred from this supplied rule.
- [The grader](score.py) checks exact attachments against the controlled
  inputs after the decision. It also reverses returns, removes the anchors,
  removes all evidence, injects the foreground records and checks an absent
  tick. For complete changes, restoring the original range assignments while
  preserving IDs should reverse the decisions. [A second check](audit.py)
  independently ranks the full native recordings and compares every selected
  timestamp and returned reading with the bounded cases.

The layouts are the independent units. The matched histories differ only in
which range is attached to each bearing within a changed pair. Their sets of
ranges are identical. All later times are queried, including the ones for
which a rule discarded the reading. An always-maintain rule gets 176 of
192 individual questions right in the first matrix by guessing the common
answer. It misses every change and supplies no evidence.

## First comparison

The [protocol](protocol.md) was frozen at `3c0cd42`. The
[measurements](run-01/cases.jsonl) used runner `301214e`.
[Individual grades](run-01/grades.jsonl) and [summary](run-01/summary.json)
cover eight ordinary histories and eight matched histories with one swap.
The complete pair requires both changed readings. A follow-up requires both
a correct revision and a correct later return at the same bearing. Two
readings at the end of a stream had no later observation, leaving
14 possible follow-ups.

| Peripheral selection | Complete pairs / 8 | Changed readings / 16 | Routine readings / 176 | Follow-ups / 14 |
| --- | ---: | ---: | ---: | ---: |
| Recent four | 3 | 6 | 58 | 4 |
| Largest adjacent range jump | 0 | 5 | 59 | 1 |
| Largest departure at that bearing | 8 | 16 | 48 | 3 |
| Switch to the other anchor's side | 8 | 16 | 48 | 4 |
| All twelve, extra storage | 8 | 16 | 176 | 14 |

The one-bit Switch rule tied the magnitude comparison on complete changes.
Alternating bearings can give a large jump even during an ordinary interval.
All bounded rules supported 64 of 192 occasions, abstained on the other 128
and made no wrong revisions. The advantage on changes came entirely from
which routine details were displaced. Five of the eight complete changes
that Switch retained were absent from Recent's answers.

## Fresh layouts and the return to normal

The [follow-up protocol](follow-up.md) was frozen at `6abdac5` after seeing
the first run. Runner `c8b21c5` tested eight fresh layouts with zero, one
and two interruptions. Transition remembers the last side of the midpoint
at each bearing. It gives equal priority to a crossing away from the usual
side and a crossing back. Newer observations win ties. See the
[measurements](run-02/cases.jsonl), [individual grades](run-02/grades.jsonl)
and [summary](run-02/summary.json).

The first three numeric columns count complete interruptions out of eight.
The final two count changes paired with their next return. The two-interruption
trials have 26 possible returns because six changed readings are at the end
of their stream.

| Selection | One interruption | First of two | Second of two | Follow-ups, one / 14 | Follow-ups, two / 26 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recent | 2 | 0 | 6 | 2 | 6 |
| Jump | 3 | 0 | 0 | 2 | 4 |
| Bearing | 8 | 8 | 8 | 1 | 0 |
| Switch | 8 | 8 | 8 | 2 | 0 |
| Transition | 8 | 0 | 8 | 14 | 10 |
| All | 8 | 8 | 8 | 14 | 26 |

With a single interruption, Switch and Transition each retained 16 of 16
changed readings and 16 of 80 routine readings. Only two of Switch's
routine readings were the first evidence of recovery. Transition retained
all 14 such readings. Two interruptions exposed the tradeoff. Switch spent
all four slots on the departures. Transition favored newer crossings and
kept neither changed reading from the first interruption. In the eight
unchanged controls every bounded rule kept 32 of 96 routine readings.
None made a false revision.

All 224 primary range queries reported `ambiguous` and returned every retained
occurrence. The checks passed for 1,664 peripheral and 2,688 foreground
readings, excluding foreground calibration. Absent-sensor and closed-source
probes returned `no_match` and `unavailable` respectively. Reversing the
order of evidence left decisions unchanged. Removing calibration or offering
only the other body produced abstentions. In complete changed histories,
undoing the swaps while keeping IDs fixed reversed all 224 affected decisions.
These counts include repeated controls on the same 16 layouts.

The fixture supplies the two bearings, separated bands, threshold rule
and shared capture times. Both conditional filters exploit this construction.
A lookup of the same retained records could support the same decisions.
The experiment establishes delayed access through native memory. It gives
no evidence that Sophia selected a body, learned what was relevant or
independently revised a belief. The next test could vary the later question
on identical histories, including questions requiring ordinary detail,
and charge for extra information retained about earlier changes.

## Cost on the first matrix

Times below are wall milliseconds, median / nearest-rank p95. Each rule has
192 foreground ticks and 16 later requests. Each tick processes the peripheral
step first, then admits and reads back the foreground observation. The later
request includes draining the buffer and the native query. Measurements exclude
startup, calibration, reader process creation, the independent checks and
shutdown. This is a sequential CPU schedule on a shared host.

| Selection | Whole tick | Foreground alone | Native query alone | Deferred admission plus query |
| --- | ---: | ---: | ---: | ---: |
| Recent | 43.6 / 58.1 | 43.5 / 58.1 | 65.5 / 95.8 | 212.1 / 258.0 |
| Jump | 42.7 / 55.5 | 42.7 / 55.4 | 62.8 / 85.2 | 199.5 / 247.5 |
| Bearing | 44.1 / 62.0 | 44.0 / 61.9 | 57.7 / 72.7 | 196.2 / 235.1 |
| Switch | 44.2 / 61.1 | 44.2 / 61.0 | 63.0 / 75.6 | 195.5 / 271.2 |
| All | 80.5 / 113.1 | 44.3 / 60.4 | 136.8 / 156.3 | 136.8 / 156.3 |

Switch saved work during the stream but added about 59 ms to the median
later request. The foreground operation itself took about the same time.
The median peripheral journal payload plus receipts was 2,502,402 bytes for
each bounded rule versus 5,838,943 bytes for All. The logical slot count
is a poor estimate of encoded storage. See the summary for checkpoint sizes.
These figures cover two small scalar channels. They do not predict camera,
network or conversation latency.

## Reproduce

From this directory, use Python 3.12.14 and PyTorch 2.8.0+cpu. To verify
the recorded decisions only, Python's standard library suffices.

```bash
set -eu
for dir in run-01 run-02; do
  (cd "$dir" && sha256sum -c SHA256SUMS)
  python -B score.py "$dir" >/dev/null
done
python -B audit.py run-01 run-02 | diff -u comparison.csv -
python -B report.py | diff -u report.html -
python -B -m unittest -v test_retention
```

For a new run, point `SOPHIA_SRC` at the root of the Sophia worktree at
`a01857e89324177d04216d3ed3c6ea592e279e72`. Use its development
dependencies, the locked Cliste 0.3.1 wheels on `CLISTE_DEPS`, and
`FOUNDRY_SRC` at Foundry v0.7.7 (`da8e181ed113efe8f1e2bb893eee9608dd278a69`).
Use new output directories. The runner rejects existing destinations.
For the exact measured sources, use workspace revision
`301214e54d79b149b8078ee9d3578ce9e697f9ac` for the first run and
`c8b21c5a59d8131f4bd353df1d81076121d105d2` for the reserve. The commands
below use the combined runner and grader. A subsequent variable rename
in the reader and type hint in the grader reproduce all recorded grades.
Session and event IDs are generated afresh. Compare measurements and
decisions across runs, allowing for different identifiers and elapsed times.

```bash
set -eu
export PYTHONPATH="$SOPHIA_SRC/src:$SOPHIA_SRC:$FOUNDRY_SRC:$CLISTE_DEPS"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OTEL_SDK_DISABLED=true
python -B run.py first
python -B run.py reserve --reserve
python -B score.py first
python -B score.py reserve
python -B audit.py first reserve
```
