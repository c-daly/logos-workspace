# Steering and camera control while Skala is moving

30 December 2026 · [Workspace #20](https://github.com/c-daly/logos-workspace/issues/20) · [Pulse baseline](../skala-body-loop-20261222/README.md) · [Interruption checks](../skala-body-lifecycle-20261230/README.md)

In the open-floor simulation, the robot changed direction twice and moved
78.9 mm during a camera-only change. Six action records, including their
measurements and event IDs, survived a Sophia restart. The second body
session sent no actuator commands.

Sophia ran a **prescribed** sequence through the existing Talos body client.
This checks the path from an admitted intent to movement, feedback and
later recall. It does not test whether Sophia would pick the maneuver,
avoid a wall, learn a navigation policy or transfer it to hardware.

## What moved

Each row corresponds to one update. Blank axes keep their earlier targets.
The columns for speed, turn rate and camera position use the next body
observation after the immediate command result. The rightmost column is
independent. It gives the straight-line displacement between the first
and last sampled Gazebo poses during each command interval.

| Step | Supplied change | Forward m/s | Turn rad/s | Pan, tilt rad | World displacement |
|---|---|---:|---:|---:|---:|
| 1 | Left 0.04, right 0.09 m/s | 0.065 | +0.175 | 0, 0 | 124.9 mm |
| 2 | Right 0.04 m/s | 0.040 | 0 | 0, 0 | 75.4 mm |
| 3 | Pan +0.24, tilt −0.12 rad | 0.040 | 0 | +0.24, −0.12 | 78.9 mm |
| 4 | Left 0.09 m/s | 0.065 | −0.175 | +0.24, −0.12 | 120.1 mm |
| 5 | Both tracks zero | 0 | 0 | +0.24, −0.12 | 3.8 mm |
| 6 | Center the camera | 0 | 0 | 0, 0 | 0 mm |

The first turn changed world heading by +0.339 rad and the second by
−0.320 rad. The camera-only interval kept the heading within 0.001 rad.
Displacement depends on decision timing. The observed 3.8 mm in step 5
covers the sampled part of the braking interval. A physical stopping
distance requires a separate measurement.

The drive lease lasts four wall seconds after a track update. Moving the
camera or reading a sensor leaves the deadline unchanged. The simulator
retains the latest position target for each camera joint. The body sends
track and camera targets separately from odometry and joint readings.
Sophia records each immediate before/after pair, with no scalar range
credit for these live intervals. The later readings in the table are
additional measurements for this check.

## Why the doorway run failed

The [doorway trace](doorway/trajectory.jsonl) exposed a weakness in the
first check. The chassis reached approximately x = 0.290 m at the wall.
Just before the brake, track odometry still reported +0.065 m/s and
−0.175 rad/s, even though the independent position had barely changed in
more than half a second. Total displacement and both turn signs passed.
Those checks alone would have credited a stop to the brake.

The revised check rejects that trial at simulator time 25.806 s. It
checks overlapping windows of four world samples while the drive is
active, starting 0.2 s after the first moving sample. Each window must
show more than 0.01 m/s of travel, and span at most 0.6 s. The 190-sample
[open-floor trace](open/trajectory.jsonl) recorded a minimum of 0.040 m/s
in these windows. Shorter interruptions may go undetected. The observer
runs on the simulator's private loopback. Sophia receives no world pose
or operator controls.

The doorway trial used the same commits and command sequence. The earlier
runner used the default doorway and recorded only the control mode.
The revised direct run specifies open ground and records the scenario.
The original pulse baseline still uses the doorway.

The brake check permits initial slowdown. From the next body reading that
reports rest, it requires at least two world samples at distinct times
before camera recentering. Translation must remain within 0.005 m/s and
rotation within 0.01 rad/s through the final stop, with a numerical tolerance
of one micrometre and one microradian per sample pair. The recorder samples
every 40 ms while braking and every 80 ms otherwise. The original recordings
used 80 ms throughout and provide enough independent samples for this check.

## Repeat after camera handoff changes

The first two trials used Skala `600f9f2`. At `15edf74`, a pulse
session waits for the pan and tilt joints to return to center and the panel
preserves its control token through a slow claim. The [repeat trace](review/trajectory.jsonl)
contains 157 samples. It again shows opposite turns, a minimum rolling
speed of 0.040 m/s and travel during the camera change. All six results
were restored with no additional command.

## Braking and concurrent operation

A later [201-sample run](brake/trajectory.jsonl) used the faster brake
sampling above. Six world samples from 29.478 through 29.716 simulator
seconds showed the chassis at rest after the brake observation and before
the camera recentered. All six retained results matched again.

An [interrupted trial](interrupted/trajectory.jsonl) ran while two other
Gazebo worlds were active. The second drive update was followed by a
camera-only command. The fourth action returned `uncertain` with
`direct control interrupted`. The observer recorded `stopped` at
28.696 simulator seconds with three accepted commands. The attempt ended
before braking or recovery could be checked. The trace does not distinguish
lease expiry from another interruption. The 201-sample run followed after
one of the other worlds exited, with the same revisions and four-second
lease. These two runs cannot establish causality or a concurrency limit.

| Trial | Revisions and images | Movement and feedback | Recovery | Isolation |
|---|---|---|---|---|
| Open floor | [Versions](open/versions.txt) | [Six updates](open/sophia.jsonl) · [Stop](open/sophia-stop.json) | [Restored](open/restore.jsonl) · [Stop](open/restore-stop.json) | [Operator](open/operator-isolation.json) |
| Doorway | [Versions](doorway/versions.txt) | [Six updates](doorway/sophia.jsonl) · [Stop](doorway/sophia-stop.json) | [Restored](doorway/restore.jsonl) · [Stop](doorway/restore-stop.json) | [Operator](doorway/operator-isolation.json) |
| Open floor after review | [Versions](review/versions.txt) | [Six updates](review/sophia.jsonl) · [Stop](review/sophia-stop.json) | [Restored](review/restore.jsonl) · [Stop](review/restore-stop.json) | [Operator](review/operator-isolation.json) |
| Interrupted | [Versions](interrupted/versions.txt) | [Three updates and an uncertain attempt](interrupted/sophia.jsonl) | Not reached | [Operator](interrupted/operator-isolation.json) |
| Brake check | [Versions](brake/versions.txt) | [Six updates](brake/sophia.jsonl) · [Stop](brake/sophia-stop.json) | [Restored](brake/restore.jsonl) · [Stop](brake/restore-stop.json) | [Operator](brake/operator-isolation.json) |

The JSONL files contain the emitted data records. Process diagnostics are
excluded. The command traces have different session durations. These
runs establish the presence or absence of motion in each trial, without
estimating an average performance improvement.

## Replay without services

From the workspace root, replay the measurements and the negative controls.

```bash
python3 scripts/check_skala_direct.py experiments/skala-direct-controls-20261230/open
python3 scripts/check_skala_direct.py experiments/skala-direct-controls-20261230/review
python3 scripts/check_skala_direct.py experiments/skala-direct-controls-20261230/brake
python3 -m unittest discover -s tests -p test_skala_direct.py
```

The tests verify the expected doorway failure and deliberately alter
camera and restored feedback while leaving the targets or IDs unchanged.
They also check a delayed stop with unchanged body readings and a trace
with too little evidence of rest before the camera recenters.

## Run the live check

Use checkouts containing [Skala #5](https://github.com/c-daly/skala/pull/5),
[Talos](https://github.com/c-daly/talos/commit/99bf8ef5a25ede873afa767e065a09452f4d57f7)
and [Sophia #278](https://github.com/c-daly/sophia/pull/278).
Select an existing CPU runtime image with the dependencies of the chosen
Sophia commit. The recorded run used Cliste core and codecs 0.3.1,
Foundry 0.7.7, ROS 2 Jazzy and Neo4j 5.11.0. The runner archives the
specified commits, creates private networks with no published ports,
and removes its own containers and networks on exit. Choose a new output
directory each time.

```bash
SKALA_IMAGE=skala/ros2-workstation:jazzy-local \
SOPHIA_IMAGE="${SOPHIA_IMAGE:?select a local CPU image}" \
BODY_CONTROL_MODE=direct \
scripts/qualify-skala-body-loop.sh \
  /path/to/skala 15edf74 \
  /path/to/talos 99bf8ef \
  /path/to/sophia 2327ebb \
  /tmp/skala-direct
```

Leave `BODY_CONTROL_MODE` unset to repeat the two-goal pulse baseline.
It met both goals and restored all six action IDs on these revisions.
The reverse-pulse disconnect check also passed. Direct mode uses a
separate run from pulse interventions.

## Operate a separate world

From the Skala checkout, run
`scripts/skala-sim gym-gazebo 1 visible --detach --body-port 18821 --body-mode direct`.
Open [Direct controls](http://localhost:18773/controls.html) and select
**Take control**. Enter the first two track values above, select **Drive**
and apply the next change with **Update**. Pan and tilt use degrees in the
panel. **Zero both** brakes while retaining control. **Stop** or Escape
releases the session. A connected Talos body and the operator cannot
drive at the same time. To shut down this world, run
`docker stop skala-waypoint-visible`.
