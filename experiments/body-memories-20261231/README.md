# Stationary embodiment qualification

Part of [Sophia–Cliste integration](https://github.com/c-daly/logos-workspace/issues/16).
This check covers identity, passive observation admission and ordinary recall across
independent memory owners. It does not exercise action selection or recognition.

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
```
