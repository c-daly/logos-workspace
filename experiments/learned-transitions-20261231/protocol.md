# Learn which observation will help predict the next state

Before training, freeze this as an isolated research experiment for
[workspace #16](https://github.com/c-daly/logos-workspace/issues/16).
The [previous test](../trained-attention-20261231/README.md) gave the
scheduler only the history of the critic's replies. Here the actor has
observed what actually followed each past report. The question is whether
practice can leave a reusable ability in frozen weights, including when
the report's meaning depends on the starting state.

## Exposure and decision

Each past event consists of a start, a reading and a later observed state.
An adapter joins the observations and groups them by source. No grade,
reliability, preferred action, hidden mapping, source ID, time, domain
or cue indicating agreement is a model input. Supply exact equality within
each of the three roles separately. Never compare a reading to the later
state to make a feature. Supply the alphabet sizes, including all possible
outcomes. Count matching patterns in a history. Learn shared functions over
these counts, invariant to order and to independent relabeling of roles.
This is a deliberate structural prior. The learner has no concept of
a reading being literally true, false or opposite.

Train on forced observations of one fresh synthetic source at a time.
Draw independent uniform starts and next states. Draw noisy random
permutations from next state to report, either shared over starts or
specific to each start. Include uninformative sources. Supervise next
state prediction with the subsequent observation. Teach a second output
to anticipate whether that forecast will be correct before seeing the
reading, using the learner's own forecast versus the later observation.
No targets for reliability, polarity or which source to choose.

Train on 2 and 3 symbols, 24 or 48 remembered events. Use CPU PyTorch,
three independent initializations and training streams (371, 372, 373),
1,800 AdamW steps each, 192 examples per step and a fixed learning rate
of 0.003. Keep all final weights including failures. Freeze before test
generation. No selection of a best seed or adjustment on these cases.

Give the frozen actor two histories, the new start and one read. Pick
the higher predicted usefulness before revealing any present report.
Break ties by first offered. Predict the next observation from the chosen
history, start and single revealed reading. Break ties by lowest index.
No updating weights, feedback on test cases or second read. Save choices
before revealing readings and predictions before scoring.

## Fixed evaluation

Use 512 fresh pairs of histories per condition, 48 events per source.
Both sources observe the same transitions. Randomize presentation order.
Use seeds starting at 84000. Pair the binary accurate and inaccurate
conditions by complementing only the focal readings, including the query.
Use the same cases for each training seed and comparator. No independence
claim across paired variants, repeated seeds or controls.

* Two outcomes. Compare 95% and 5% literal agreement, random reports,
  constant reports and a 95% dependable mapping that switches meaning
  with the starting state. The alternative has 70% literal agreement.
* Four outcomes, a size absent from training. Compare a fixed cyclic
  shift and a shift depending on the start, each with 95% fidelity to
  its mapping. Also test a report drawn uniformly from the three wrong
  symbols. The alternative has 65% literal agreement. A poor literal
  record alone need not be informative.
* Abrupt reversal. Contrast a now reversed binary source with wholly
  stale, half updated and entirely replaced histories. Pair the same
  current observations. Replacing history is supplied by the test.
  No automatic detection of a change is implied.

Primary endpoints are focal read frequency and exact forecast accuracy
in each condition, separately per training seed. In both extreme binary
conditions, require a majority of reads to the informative source and
more correct forecasts than always relying on the moderate alternative
and than the untrained architecture. Check against both a literal
accuracy rule and a table of outcomes for each report, with and without
conditioning on start. Include first offered, no history, scrambled
history attachments and removal of the starting state. Count per-case
wins and losses. A tie or loss to a simple table bounds the claim.
Test whether deleting the starting state hurts on state-dependent
mappings. Report stale and ambiguous failures regardless of other results.

Separately replay a fixed subset through Sophia's continuing memory
using a test journal and distinct reading and subsequent observation
events. Reopen before recall. Check attachment, provenance, exact content
and identical frozen decisions. Keep the generated training and statistical
evaluation separate from this integration check. This is a research
learner beside Sophia. No production policy, Cliste change, hardware,
learned sensing or general theory of belief is implied.
