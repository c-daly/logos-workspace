# Stationary embodiment qualification

Part of [Sophia–Cliste integration](https://github.com/c-daly/logos-workspace/issues/16).
This check covers identity, passive observation admission and ordinary recall across
independent memory owners. It does not exercise action selection or recognition.

## Results on 31 December 2026

The first attempt stopped during intake. The next three completed
the live and fresh-process checks with both original events and all their
sampled values intact. The third used the single-pass reader. The fourth
scored bounded groups of rows together on the CPU.

| Attempt | Workspace runner | Sophia | Evidence |
| --- | --- | --- | --- |
| `run-01` | `5ae9aed` | `68c1833` | [Initial capture](run-01/live.jsonl), [failure](run-01/live.stderr), [versions](run-01/versions.txt) |
| `run-02` | `81b9495` | `9c37ea5` | [Live](run-02/live.jsonl), [restored](run-02/restored.jsonl), [verification](run-02/verification.json), [versions](run-02/versions.txt) |
| `run-03` | `3dd9dbe` | `d420826` | [Live](run-03/live.jsonl), [restored](run-03/restored.jsonl), [verification](run-03/verification.json), [versions](run-03/versions.txt) |
| `run-04` | `ea0ca71` | `07e8202` | [Live](run-04/live.jsonl), [restored](run-04/restored.jsonl), [verification](run-04/verification.json), [versions](run-04/versions.txt) |

The first attempt opened both connections and admitted Skala's scan before
requesting MIRA's frame. The client reported an incomplete body message.
MIRA's provider has an eight-second idle deadline. The logs do not prove
why that connection closed. The second attempt initiated both passive
captures concurrently, using the same provider deadlines. The intervening
Sophia change concerned FastAPI shutdown, outside the runner's Python service
path. The remaining attempts kept the same capture procedure.

The [native interface](../../docs/designs/2026-12-31-body-memories.md)
returned the same outcomes in all three successful runs. Times below are seconds
inside `BodyMemories.recall`. Opening memories, restoring state, capture,
admission, immediate readback and result serialization are outside this clock.

| Native request | Outcome | 02 live | 02 restored | 03 live | 03 restored | 04 live | 04 restored |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| After Skala reconnect | Original event and session under new lease | 0.916 | n/a | 0.262 | n/a | 0.293 | n/a |
| All configured lives | Skala and MIRA, empty life had no match | 6.837 | 7.723 | 1.642 | 1.699 | 0.379 | 0.420 |
| Camera | MIRA only | 7.589 | 6.286 | 1.759 | 1.648 | 0.476 | 0.355 |
| Absent LiDAR | Three searches had no match | 0.237 | 0.184 | 0.088 | 0.060 | 0.103 | 0.083 |
| After MIRA memory closed | Skala, MIRA unavailable, empty life had no match | 0.641 | 0.472 | 0.219 | 0.171 | 0.102 | 0.084 |

The [second](run-02/skala-stop.json), [third](run-03/skala-stop.json)
and [fourth](run-04/skala-stop.json)
operator records show stopped mode and zero commands. RGB, inertial and
range values matched across runs. Sample times changed. All three used
identical runner files, image IDs, Talos, Skala and dependency sources.
The no-hit controls also varied, and run 04 overlapped unit testing. Use
the matched comparisons for [removing verification re-encodes](latency/paired/README.md)
and [batching the CPU decoder](latency/batch/README.md) to assess each change.

The full 32 × 24 sample was encoded as numeric JSON in ordinary
experience. The handoff's earlier harness stored a digest in place of the
sample and used a supplied common cue. Its elapsed times and these single
measurements have different workloads. Foreground latency and continuous
sensor rates remain unqualified. The database emitted notices about an absent
optional checkpoint property on first use. See [stderr](run-02/live.stderr).

## Independent checks

The workspace replay tests reject a changed camera pixel with matching event
IDs and a closed source misreported as an empty search. In Sophia, synchronizing
two readers at a barrier checks overlap. Reversing owners, exchanging measurements,
repeating an identical reading and retaining a different reading test provenance,
ties and ambiguity. Separate controls cover a wrong source, a timeout, an error
in one reader and a failed open. Only the stationary integration uses live
simulator observations. These controls do not establish learned source selection.

The focused Sophia run at `c01c10a` (test additions only since `9c37ea5`)
passed 74 cases in `tests/unit/cognition/test_body*.py`,
`tests/unit/cognition/test_continuing_memory.py` and
`tests/unit/api/test_experience_health.py`. Both `fastapi_lifespan` cases in
`tests/integration/test_experience_store.py` passed on a marked, disposable
Neo4j 5.11.0 instance. Two setup attempts with a 512 MiB data mount failed
before pytest. The database reported insufficient space for log preallocation.
The successful setup used a 1 GiB mount. The Talos standalone suite passed
236 tests. In the offline ROS Jazzy image, all 30 Skala tests in
`test_body_session.py` and `test_direct_control.py` passed.

## Protocol fixed before execution

Open the Skala and stationary MIRA Gazebo providers concurrently on separate
clocks. Admit one frame per provider through Sophia. Keep the complete sampled
RGB array and inertial measurements. The MIRA fixture samples 32 × 24 RGB
pixels from a 640 × 480 simulated image. LiDAR is unavailable. The third
configured life has no writer of observations. A passive observer records raw
frames before returning them unchanged. No answer IDs, semantic associations,
motion commands or experiment-specific cues enter the reader.

Close both sessions, reconnect Skala and require a new session ID. A request for
Skala must recover the original sensor event with its original session. Query all
memories in one Sophia call, then request the camera and an absent sensor. Close
the MIRA owner and repeat the general request. A new process on only the storage
network reverses opening order, repeats those four requests and has no access to
the capture files. A host-side verifier compares every returned event and its
measurement attachment against the earlier capture and receipt. The simulator
operator independently reports Skala's command sequence and stopped state.

Each stage must match exactly. A wrong or missing observation, extra answer,
lost session or source, unacknowledged failure, or command fails the check. The
client deadline is 180 seconds per process. Each attempt gets a new directory
and a fresh disposable database. These are two observations per successful
run. Exact lookup by category can explain the general query. Sensor selection,
measurement swaps, multiple competing readings, concurrent calls and failures
are tested separately in Sophia's unit suite. Independent worlds provide no
common time base. Timings are diagnostic only.

## Reproduction

Use Linux, Bash, Docker, Git, Python 3.12, unzip, and the installed images listed
in each run's `versions.txt`. Provide the two original archives by path.
Their SHA-256 values are checked before launching. The model and the read-only
ROS provider are the only inputs extracted. Supply Cliste core and codecs
0.3.1 unpacked from the wheels pinned by Sophia's lock, and Foundry v0.7.7
source at `da8e181ed113efe8f1e2bb893eee9608dd278a69`. Run from the workspace
checkout with sibling worktrees at the revisions in the run record.

```bash
export MIRA_MODEL_ZIP DUAL_PROBE_ZIP CLISTE_DEPS FOUNDRY_SRC
scripts/qualify-body-memories.sh ../skala HEAD ../talos HEAD ../sophia HEAD \
  experiments/body-memories-20261231/new-attempt
python3 -B scripts/qualify_body_memories.py verify experiments/body-memories-20261231/new-attempt
python3 -B -m unittest discover -s tests -p 'test_*.py'
(cd experiments/body-memories-20261231/run-01 && sha256sum -c SHA256SUMS)
(cd experiments/body-memories-20261231/run-02 && sha256sum -c SHA256SUMS)
(cd experiments/body-memories-20261231/run-03 && sha256sum -c SHA256SUMS)
(cd experiments/body-memories-20261231/run-04 && sha256sum -c SHA256SUMS)
```
