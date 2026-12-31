# Can feedback change where a single detailed read goes?

Freeze this plan before running training or evaluation. Part of [LOGOS
workspace #16](https://github.com/c-daly/logos-workspace/issues/16).
The [earlier comparison](../selective-retention-20261231/README.md) assigned
attention. A December Skala experiment learned a sensor preference for each
of two goals. The question here is whether the selected body changes within
a single fixed goal. Use synthetic observations only. No motion.

## Decision and later use

At each tick a body offers the previous and current side of 500 mm at
the same bearing. A separate adapter supplies these coarse previews to the
selector, including when the previous raw sample was skipped. It also
maintains one previous bit per bearing per source. Each candidate has four
possible two-bit contexts. Hide exact measurements, time, source identity,
seed, schedule, other choices, future queries and all scores at the
individual valuation step. Share the same valuation across both bodies.
The actor may request one exact sample or decline both. A supplied scheduler
takes the highest positive value, breaks ties in a seeded presentation order
and declines if neither value is positive. This abstention convention and
the shared representation are given.

A separate later audit asks for the current bearing, time and exact range
when the actual range differs by at least 300 mm from the previous reading
at that bearing. A grade requires the correct sample at its actual time,
from the original body and session. Neither, one or both readings may qualify.
Two requests compete for one slot. Charge a useless read even if no question
arrives. The selector has no threshold test on raw readings.

## Exposure

Use the merged Sophia judgment and ordinary memory paths with Cliste 0.3.1
on CPU. Supply the test journal. Use the same observation path and probes
as the previous study. No changes to production code or Cliste. Use fixed
critic seed 91. Force balanced exploration of one source (Skala), four
examples per context in four shuffled rounds, seed 71301. Raw training
ranges fall in [110,175] or [820,884]. Commit each judgment before
checking the selected measurement. Only the actual success of a downstream
request teaches the positive arm. Train independent reversed and shuffled
feedback controls using the same exposures. Omit each direction of change
in separate arms. Include before training, intermediate values and a
frozen read after closing and reopening the training journal.
Freeze the four action values before creating the test cases. A cached
four-entry scoring function is sufficient for replay. Retain the original
feedback and native valuation times. Check direct success frequency from
the same practice, a current-bit-only preference and the supplied
transition rule. Use training episodes only for the frequency estimates.
Record all credit and grade assignments.

## Reserve and controls

Eight fresh synthetic layouts (seeds 71400–71407), two assignments
of streams to body names per layout. Each series contains two calibration
ticks and 12 decisions, in pairs at two bearings. Each pair visits both in
random order. Generate deterministic underlying near/far patterns. Each
source exchanges its usual sides during two nonadjacent pairs, including
one interruption shared with the other source. Vary which goes first,
bearing-to-side mapping and presentation order. Use the same patterns
in three worlds. Both streams have ranges [220,310] or [670,790] in the
ordinary world. In the other two worlds replace one stream or the other
by near-boundary values [470,495] or [505,530] preserving every preview.
The exact range distributions are disjoint from training. The four preview
contexts are deliberately familiar. The twin worlds test whether a coarse
signal is sufficient for the actual question. Never count the twins or
role exchanges as independent layouts.

Stop after 48 histories of 12 choices. Write selections before scoring or
reading the test details through memory. Run the trained selection and an
unrestricted both-source control through separate native body memories.
Use one native range query per history and arm. Other comparisons replay
their selected subsets of the unrestricted evidence offline. Record
individual choices, evidence, provenance, misses, false reads, abstentions,
both-source conflicts, source switches, costs and per-layout results.
Check against fixed bodies, first and second presented, an alternating body,
reversed presentation order, untrained scores, corrupted training,
missing contexts and both the empirical and hand-coded simple rules.
Remove or misattach returned evidence to check that identity cannot answer
the audit. All unchanged controls must keep their scores on replay.

Primary endpoint is correctly answered exact questions out of the total
asked on ordinary streams. Report the one-read ceiling, use on ticks with
exactly one useful source, and cost in reads alongside it. A benefit requires
more correct answers than the better fixed body on the same histories, no
more reads, and worse performance with reversed feedback. A tie with lookup
or the transition rule limits the finding to learning a familiar preference.
Report the twins separately regardless of outcome. No tuning against this
reserve. Do not extend the result to autonomous attention, physical sensors,
goal formation or changes in learned representations.
