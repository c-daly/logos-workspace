# Deferred observation detail · protocol frozen before the first run

Part of [LOGOS workspace #16](https://github.com/c-daly/logos-workspace/issues/16).
Can a later request recover the exact evidence that would overturn a standing
prediction while the foreground is occupied by a different body?

## Boundary

Use the merged Sophia at `a01857e89324177d04216d3ed3c6ea592e279e72` with
Cliste core and codecs 0.3.1 on CPU. Use the real observation admission,
continuing memory, decoder and BodyMemories recall. Use Sophia's test journal
in place of Neo4j to isolate the decision from storage services. No changes
to Sophia or Cliste. This is a controlled simulation of two range probes,
independent of ROS, the physical capabilities of the bodies or a language model.

The fixture assigns focus. Two calibration events per body are admitted first.
Immediately admit and read back every subsequent foreground event. The other
source observes the same number of ticks, but its local buffer has four slots.
Only after the interval, flush its retained records in capture order through
the original session and issue one native request for that body's range sensor.
Pass no event IDs, expected values, times, positions, or selection scores to
recall. Also check a nonexistent sensor and a closed source. No outside lookup
by time before recall. Measure the evidence returned by Sophia separately from
the supplied rules for retention, matching times and making a decision.

## Comparison

Eight fixed independent synthetic layouts (seeds 63100–63107), each with two
matched histories. Alternate which body is peripheral. Randomize the bearing
order, the near/far assignment and actual ranges. Simulate two familiar
bearings, one near and one far. After calibration, six pairs of ticks each
visit both bearings in random order. Add bounded range jitter. In the changed
history exchange the two ranges of one pair. Vary the affected pair across
early, middle and late positions. Keep the other body's entire stream fixed
within the pair. The reader has no access to the variant, schedule, seed,
original stream, policy, scores, or the later grading key. The selector sees
only the calibration and incoming readings, one at a time.

Each bounded rule gets the same four post-calibration readings per body for
the peripheral stream, plus the common calibration and previous range.
Compare equal measurement slots and fixed-width logical bytes. Report actual
journal size separately. No alternate copy of an evicted observation is
available to the decision. Score ties favor newer readings.

- Recent keeps the latest four.
- Jump ranks by absolute range change since the preceding reading.
- Bearing ranks by absolute departure from the calibration at the same bearing.
- Switch gives one bit of priority to readings closer to the other bearing's
  calibration. This simple task-specific rule tests whether a magnitude score
  buys anything.
- All is the unconstrained native control. Admit every peripheral event as it
  arrives, with no local filter. Exclude this control from equal-budget claims.

Rotate run order. Use fresh lives per case and policy. Stop after the fixed
matrix of 80 cases. Preserve failures and all per-case outcomes. No tuning
against these histories. Any subsequent altered design needs fresh seeds.

## Decision and scoring

The supplied prediction from calibration is that each bearing stays on its
original side of the midpoint. Ask about each of the twelve times after
retention. Using only decoded evidence, make a separate decision for each
time. Revise for a reading across the midpoint, maintain for one on the
initial side, abstain without a unique reading and calibration. A missing
reading provides no support for stability. Follow an exception through the
next ordinary reading at that bearing where such a reading exists.

The grader compares every answer with the independently generated capture and
swap schedule. Require exact range, bearing, sample time, frame, body and
original session, including when the same values occur elsewhere. A history
counts as a complete contradiction only when both swapped readings are
recovered and used correctly. Report single readings too. Count wrong
revisions on ordinary data, misses, abstentions, routine coverage and both
members of matched pairs. All time questions within a layout are dependent.
Do not count the two answers from a swapped pair as two independent trials.

Falsifiers include swapped time attachments with identical values, removing
the recalled evidence, substituting the other body, reversing result order,
and presenting a missing time. Compare with an always-maintain prediction.
Check that the all control can recover every valid attachment and that
ordinary controls admit no spurious revisions. Any incomplete recall, losses
on routine observations, and ties with simple rules remain visible.

Record foreground elapsed times per tick, selection time, deferred admission
and request time separately. Report medians and p95 with sample counts. No
latency threshold or claim of production throughput. Timing is wall time on
a shared machine. The primary test is whether either conditional rule
recovers more complete contradictions than both recency and adjacent change
without increasing false revisions. A win qualifies a filtering rule only.
No result here establishes learned or self-directed attention.
