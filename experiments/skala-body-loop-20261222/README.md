# First Sophia–Talos body-effect loop with Skala

Date: 2026-12-22. Work tracked in [workspace #20](https://github.com/c-daly/logos-workspace/issues/20), [Talos #72](https://github.com/c-daly/talos/pull/72) and [Sophia #241](https://github.com/c-daly/sophia/pull/241).

## Question and procedure

Can Sophia capture a guarded movement and its consequence through the existing continuing-memory interface, recall the effect, and use that experience to select another movement?

The selected Skala Gazebo doorway world runs at real time. Talos describes a bounded three-value track pulse and timestamped 36-bin body-relative range scan. Skala's existing gym owns motion arbitration, pulse timing, watchdog and stop acknowledgment. The operator supplies the world and two signed front-range goals. Sophia's bounded experimental policy supplies the action selection for each goal. The two exploratory candidates are derived from the advertised actuator bounds, with equal track speeds of ±0.125 m/s and a 0.6-second duration. Exploration follows a fixed balanced order of positive, negative, negative, positive.

The measured effect is the signed difference in the mean of the three forward-facing range bins (0°, ±10°), using the actual fresh scans just before motion and after confirmed settling. The Sophia process receives the body interface, range samples and command feedback. The simulator network, raw gym state, world identity, pose, reset and scoring controls are isolated from it.

Command intent is committed to Sophia's existing Cliste-backed experience owner before dispatch. Each outcome is associated with an opaque action-identity cue, including the interface description. The policy recalls actual decoded outcome occurrences and estimates effect with their mean. The matched baseline computes a direct lookup and mean from those same samples. The baseline is recorded by the qualification runner and does not supply predictions to the policy.

## Measurements

The first live run completed four exploratory and two goal-directed motions successfully. A second run used a newly launched simulator, disposable memory and committed service sources through the workspace operator script. Its complete measurements are preserved in [sophia.jsonl](sophia.jsonl).

| Trial | Track speed (m/s) | Observed range change (m) | Time reported (wall s) |
| --- | ---: | ---: | ---: |
| Explore 1 | +0.125 | −0.082121 | 7.41 |
| Explore 2 | −0.125 | +0.081615 | 9.76 |
| Explore 3 | −0.125 | +0.082121 | 12.21 |
| Explore 4 | +0.125 | −0.082121 | 14.68 |
| Increase range | −0.125 | +0.075804 | 18.41 |
| Decrease range | +0.125 | −0.075804 | 22.33 |

Wall times are monotonic elapsed seconds from the qualification module's start after imports. Before any exposure, both predictions were absent and the policy abstained for both goals (2.06 s). After four exploratory commands, the first experience-based decision was reported at 16.10 s. Both selected actions had the intended sign. The recalled mean and direct-lookup mean were identical for each decision. The two successful selected movements are additional observations in the same doorway scene.

All six post-action captures were fresh and settled, and the first session stopped with sequence 6. A separate Sophia process reopened the same life, acquired a new body-session ID, recovered the exact six earlier result IDs and corresponding mean effects, and closed with the gym sequence at 0. The operator script verified these properties and removed its private containers and networks. [Restored predictions](restore.jsonl), [first stop](sophia-stop.json), [second stop](restore-stop.json).

### Controls and limitations

- Measured pre-experience abstention and a matched direct-lookup baseline in both live runs.
- Talos tests cover exclusive access, invalid bounds, stale observations before motion, lost feedback following dispatch and lease release. The standalone suite passed 204 tests with 91.43% coverage.
- Sophia regression tests use actual Cliste admission and recall with controlled body feedback. Contradictory observed effects changed the prediction, unconfirmed settling contributed no effect estimate, further dispatch required recovery, and failed intent admission prevented motion.
- The existing Neo4j checkpoint query emitted a missing-property notification on the disposable database. The checkpoint and subsequent readback completed. The notification is retained in [sophia.jsonl.stderr](sophia.jsonl.stderr).

### Review retest

After review corrections, a third isolated run used Talos 9002e06 and Sophia a0fbbde. It again met both goals (+0.075804 m and −0.075804 m), with the first experience-based decision at 13.26 s and both outcomes reported at 18.41 s. The restore process recovered all six exact result IDs and closed without movement. [Retest observations](review-retest/sophia.jsonl), [restored predictions](review-retest/restore.jsonl), [versions](review-retest/versions.txt).

The reviewed Talos standalone suite passed 206 tests with 91.61% coverage, including a streaming pause/resume and failed-handshake cleanup regression. All 19 Sophia continuing-memory tests passed when the local execution environment permitted event-loop wakeups; two restricted-environment attempts had stalled at the existing asynchronous lifespan test. The uncertain-outcome test now also forces a body cleanup error and verifies that the outcome is still recalled. An operator control run with `BODY_RUN_TIMEOUT_SECONDS=1` exited with status 124 and left no qualification containers or networks running.

The final legacy streaming review correction also bounded writes while allowing indefinitely paused observation reads. The standalone Talos suite then passed 207 tests at 91.37% coverage, including a deliberately stalled command receiver.

The experiment establishes an end-to-end body/experience/decision path and persistence for the prescribed action-effect task. Exact action-identity recall followed by a fixed numerical decision rule matched direct lookup. The goals, candidate generation, front-range metric and exploration order are prescribed by the task. Learning the semantics of unfamiliar capabilities, transferring to novel states or actions, autonomous goal selection, and physical Skala behavior remain unqualified.

The original operator script provided isolated launch, reset by fresh launch, bounded run, stop and teardown. The [follow-up checks](../skala-body-lifecycle-20261230/README.md) exercise pause during motion, client disconnection, manual takeover, operator pose reset and clock rewind. Longer-running asynchronous sensing still needs qualification.

## Skala-owned interface retest

The body provider was subsequently moved into Skala ([Skala #2](https://github.com/c-daly/skala/pull/2)). The common Skala body server accepts a backend factory, and the simulator adapter invokes its existing guarded gym methods directly inside the simulator process. Talos retains the same `bounded-v1` client and independently documented protocol, so Sophia's experimental policy and experience path required no changes.

The retest used Skala ae966e2, Talos 460c971 and Sophia a0fbbde. Its new body session ran directly against Skala. Four exploratory movements led to the first experience-based decision at 15.46 s and both signed range goals were achieved by 21.40 s (+0.075804 m and −0.075804 m). The matched direct lookup again agreed. All six exact result IDs were recovered from a separate Sophia process and the replacement body session issued zero movements. The operator HTTP service responded on simulator loopback and was inaccessible on the body-network address. [Observations](skala-owned/sophia.jsonl), [restore](skala-owned/restore.jsonl), [operator isolation](skala-owned/operator-isolation.json), [versions](skala-owned/versions.txt).

Additional live controls:

- [Legacy launch](skala-owned/legacy.json) built only `skala_sim` and exercised the original browser gym movement and stop in an open floor. The body endpoint remained disabled.
- [Open-floor body launch](skala-owned/body.json) exposed the same 36-bin scan and guarded track pulse, refused another operator lease while the body owned motion, and accepted an ordinary browser movement after body release.
- The Skala standalone suite discovered 107 tests, with 82 passing, 25 skipped and six new body-session tests passing. The independent Talos suite passed 209 tests with 95.45% coverage.
- The normal Skala launcher retains its existing arguments and accepts an optional body port for local development. The qualification uses the body port on its private network and binds the operator port to simulator loopback.

### Skala-owned review retest

Review strengthened successful-observation lease renewal, the post-action capture boundary, and the wall-clock deadline for complete incoming requests. The direct qualification at Skala 7afdb87, Talos 31d2ac5 and Sophia a0fbbde again met both signed range goals (+0.082121 m and −0.082121 m) by 19.69 s, and recovered all six observed outcomes across a restart. [Reviewed run](skala-owned/review-retest/sophia.jsonl), [restore](skala-owned/review-retest/restore.jsonl), [exact versions](skala-owned/review-retest/versions.txt).

In a separate open-floor simulation, a client continuously requested 43 fresh observations for 33.62 seconds, beyond the original 30-second gym lease. The body lease remained valid, a subsequent pulse completed with fresh settled feedback, a competing operator lease was rejected, and the existing browser gym worked after body release. [Live lease result](skala-owned/review-retest/lease.json), [repeatable probe](skala-owned/endpoint_smoke.py). Unit controls also verify expiry of a connection that sends only partial requests and rejection of invalid body limits. The final Skala standalone suite discovered 110 tests with 85 passing and 25 skips. Talos passed 210 standalone tests with 95.70% coverage, including its independent high-descriptor streaming regression. A deliberate one-second client deadline using Skala 0856cd0 exited 124 and left no qualification containers or networks.

The Skala-owned server provides a common transport for future physical drive and sensing backends. Hardware availability, actuator limits and the local drive authority are determined by the selected backend. The direct Gazebo retest qualifies the simulator boundary; the physical backend remains to be connected and commissioned.

## Reproduce

Select compatible local runtime images and committed source revisions. The December 22 run used Skala's ROS Jazzy image and Sophia's CPU qualification runtime with Cliste 0.2.0 and Foundry 0.7.5. The runner mounts the selected Talos client source into the Sophia process. See [image identities and full commit hashes](skala-owned/versions.txt) for this run and the [interruption checks](../skala-body-lifecycle-20261230/README.md) for the later revisions.

```bash
SKALA_IMAGE=skala/ros2-workstation:jazzy-local \
SOPHIA_IMAGE=sophia231-qual:cpu \
scripts/qualify-skala-body-loop.sh \
  /path/to/skala 7afdb87 \
  /path/to/talos 31d2ac5 \
  /path/to/sophia a0fbbde \
  /tmp/skala-body-new-run
```

The script archives the specified commits into disposable read-only source mounts. It launches the private simulator and memory database, creates a fresh cognitive life, runs the experiment and verifies restored experience in a separate process. The simulator and client use one internal body network. Only Sophia joins the internal memory network. The operator API binds to simulator loopback. Readiness checks have bounded request and service deadlines. Each attached Sophia run has a configurable wall-clock deadline of 180 seconds by default (`BODY_RUN_TIMEOUT_SECONDS`). GNU coreutils `timeout` (or `gtimeout`) is checked before resource creation. Host port publishing and shared infrastructure are unnecessary.

The earlier measurements above use the gateway-based runner at [workspace commit f85d018](https://github.com/c-daly/logos-workspace/blob/f85d018ac7e799e0496a9635530f8a6f7495f32d/scripts/qualify-skala-body-loop.sh), with the exact versions and additional Talos runtime image recorded in the original [versions.txt](versions.txt) and [review-retest versions](review-retest/versions.txt).
