# Interrupted movement and recovery in Skala

30 December 2026 · [Workspace #20](https://github.com/c-daly/logos-workspace/issues/20) · [Original body-effect check](../skala-body-loop-20261222/README.md)

Sophia received an uncertain result both when a pulse stopped early and when
it ran to completion after a disconnect. Distinguishing these cases required
an independent measurement in Gazebo. In the matched reverse trials, the
operator requested a disconnect after about 9 mm. The original server completed
132.99 mm of travel. The guarded server stopped at 16.25 mm.

## What the simulator measured

Each run used a fresh simulator and disposable Neo4j database. Select the
intervention to see its trace, or the Skala revision to see the saved
source commits, Docker image IDs, tags and selected intervention.
The control and interrupted pulse in that row have identical track speeds
(both +0.065 or both −0.065 m/s) and a two-second duration. All distances are
in millimetres. The last column is the first scan time in seconds on the new
clock after a world reset.

| Intervention | Skala | Full control | At intervention | At rest | Completed pulses | New scan |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Pause, forward](pause-before.jsonl) | [Original](pause-before.versions.txt) | 130.00 | 63.44 | — | 1 | — |
| [Pause, forward](pause-forward.jsonl) | [#3](pause-forward.versions.txt) | 130.13 | 66.95 | 72.15 | 1 | 0.6 |
| [Pause, reverse](pause-reverse.jsonl) | [#3](pause-reverse.versions.txt) | 130.00 | 56.03 | 61.49 | 1 | 0.4 |
| [Disconnect, reverse](disconnect-before.jsonl) | [Original](disconnect-before.versions.txt) | 133.25 | 8.84 | 132.99 | 2 | — |
| [Disconnect, reverse](disconnect-reverse.jsonl) | [#4](disconnect-reverse.versions.txt) | 132.21 | 8.58 | 16.25 | 1 | 0.4 |
| [Disconnect, forward](disconnect-forward.jsonl) | [#4](disconnect-forward.versions.txt) | 133.25 | 19.89 | 29.25 | 1 | 0.4 |
| [Pause, forward](pause-main.jsonl) | [Merged](pause-main.versions.txt) | 130.00 | 69.68 | 75.40 | 1 | 0.4 |
| [Disconnect, reverse](disconnect-main.jsonl) | [Merged](disconnect-main.versions.txt) | 129.87 | 19.76 | 29.25 | 1 | 0.4 |

For a pause, the intervention sample is the pose in the frozen world. For
a disconnect, it is the last sample before asking the client to close its
socket. The difference to the resting pose includes scheduling, transport
and simulation delays. Each final pose was sampled at least one simulated
second after the gym reported ready and stopped. These measurements cannot
establish a physical stopping distance or a worst-case time bound.

The two original runs deliberately exercised the same checks against Skala
`9fc879c`. Each stopped at the first failed check, so later phases are absent.

- During the pause the server reported `uncertain` with the reason
  `body rejected the request`, even though the tracks had moved. [Skala #3](https://github.com/c-daly/skala/pull/3)
  reports that motion may have occurred. Validation errors still permit a
  corrected request in the same session.
- On disconnect the client lost the reply while the gym continued refreshing
  the drive and acknowledged the second pulse. [Skala #4](https://github.com/c-daly/skala/pull/4)
  checks for a detected peer close before renewing velocity. The completed
  sequence stayed at one, corresponding to the control pulse.

## What Sophia retained

The ordinary [runner](../../scripts/qualify-skala-body-loop.sh) first exercises
four exploratory movements, two signed range goals and a separate restore
process. These checks use the original matched direct-lookup baseline.
The interruption test then uses a separate life with no supporting events
for the selected command. The test prescribes both pulses and their order.

1. The [body probe](../../scripts/body_lifecycle_probe.py) checks exclusive
   ownership, records the confirmed pulse with fresh scans on either side
   and waits before repeating it.
2. The [operator](../../scripts/check_skala_lifecycle.py) measures less than
   2 mm of drift during 0.8 simulated seconds of inactivity. It intervenes
   after more than 8 mm of motion and before completion. The interrupted
   pulse must end over 8 mm from both zero and the full control distance.
   These are fixture checks. The operator alone sees the world pose and
   controls Gazebo. The client receives only a newline at each barrier.
3. The operator resets the pose using a separate lease. A replacement
   process with the same life must obtain a fresh scan, recover both event
   IDs and their respective statuses, and predict the original measured
   range change using only the confirmed event. The expected IDs and effects
   stay with the operator. The body client has no access to the output files.
4. The operator rewinds the world clock while the second session is open.
   The old session must fail to observe. A third session must supply a fresh
   scan on the rewound clock and finish stopped with zero commands.
   Epoch 0 and epoch 1 label the periods on either side of this observed
   rewind in the operator log. A pose reset alone leaves the clock advancing.

The four successful branch runs and both runs on Skala main recovered both
outcomes. The recalled signed front-range changes on the branches were
−131.52 mm and +131.39 mm (forward and reverse pause), +133.63 mm (reverse
disconnect) and −134.68 mm (forward disconnect). With both changes on
[Skala main](https://github.com/c-daly/skala/commit/d9b90dc188f4e87c43c7996736137f85cc764136),
the corresponding values were −131.39 mm (forward pause) and +131.26 mm
(reverse disconnect).

Range comes from the body sensor. Travel in the table comes from the
operator's world coordinates. This tests
retention and exclusion of an uncertain result for an already demonstrated
action. A direct lookup of the single confirmed event gives the same value.
Generalization, silent network loss, continuous operation and physical
hardware remain untested by this procedure.

## Separate manual takeover check

A [separate run](manual-forward.jsonl) used a [disposable copy](manual-forward.versions.txt) of Skala
`76e04ea` with the diagnostic change from `f278632` applied. An operator
inside the private ROS domain selected `manual` on `/sim/control_mode`
after 17.94 mm of the second forward pulse. The controller reported manual
mode at 25.30 mm. The robot came to rest at 26.00 mm against a 130.00 mm
control. No manual velocity was supplied.

The departing body session could no longer acknowledge a stop. Its cleanup
left manual control intact for the next 1.02 simulated seconds and a new body
connection received `busy`. Only the operator switched back to `stopped`.
The same recall and reset checks passed. This was a separate intervention,
outside the two automated modes below.

## Reproduce

Use local images compatible with the selected commits. These runs used the
Skala ROS Jazzy image, a CPU Sophia runtime with Cliste core and codecs 0.3.1
and Foundry 0.7.7, and Neo4j 5.11.0. The runner records the resolved commits,
image IDs and intervention in `versions.txt`. Each trace here has the original
record alongside it as `<run>.versions.txt`. These local image tags identify
the runs. Use the recorded immutable IDs to check an image before reuse.
Each invocation needs a **new** output directory. Set `SOPHIA_IMAGE` to the
local CPU image name first.

```bash
SKALA_IMAGE=skala/ros2-workstation:jazzy-local \
SOPHIA_IMAGE="${SOPHIA_IMAGE:?select a local CPU image}" \
BODY_CHECK_LIFECYCLE=disconnect BODY_PULSE_DIRECTION=reverse \
scripts/qualify-skala-body-loop.sh \
  /path/to/skala d9b90dc \
  /path/to/talos 99bf8ef \
  /path/to/sophia 8c68a54 \
  /tmp/skala-disconnect-reverse
```

Skala `d9b90dc` contains both fixes. For the pause check set
`BODY_CHECK_LIFECYCLE=pause` and `BODY_PULSE_DIRECTION=forward`. Either
direction is available for each intervention. Use a checkout containing
the selected commits. The branch runs used `f278632` for pause, `fda1531`
for reverse disconnect and `76e04ea` for forward disconnect. Only tests
changed between the latter two commits. To reproduce the earlier failures,
select `9fc879c`.

Leaving `BODY_CHECK_LIFECYCLE` unset or setting it to `off` runs just the
original baseline. The optional phase writes `lifecycle.jsonl` and shares
the runner's deadline of 180 wall seconds per invocation of the test
process, configurable with `BODY_RUN_TIMEOUT_SECONDS`. The runner publishes
no ports and removes its own containers and networks on exit.
