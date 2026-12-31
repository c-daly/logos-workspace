# Can one reader track what changed and what stayed the same?

Freeze before any fitting or evaluation. Follow-up to the
[three prior transition trials](../learned-transitions-20261231/README.md)
in the isolated LOGOS research worktree.

## Exposure

At each past observation record a start symbol, a report, and the state
subsequently observed. Preserve all 48 events in order. For every
hypothetical report and possible outcome compare those three roles with
each past event, separately within roles. Present the eight possible
match patterns as an ordered sequence to one shared recurrent network.
No equality test between reports and outcomes, source name, true mapping,
switch flag, timing boundary, reliability or success label enters the
reader. Providing equality within each role and preserving order are
design choices. They supply relabeling symmetry and access to context.
The model must learn how to use the pattern history.

Train on one forced source per example. Use two or three equally likely
states, independent uniform starts and outcomes, noisy random mappings
from outcomes to reports. Vary mappings by start and sometimes change
one or all during the history. Include random and constant reports.
After a reading train the forecast against the later state. Before a
reading train a second output to anticipate whether that forecast will
succeed, exactly as in the previous test. Keep two independent
initializations and streams, seeds 811 and 812, 2,400 steps each, batch
64, AdamW at 0.003. Freeze both final readers before testing. Save initial
weights and every result. No model selection.

## Paired test

Use 512 new independent layouts, seeds 102000–102511, two starts with
24 past occasions each in shuffled order. The two sources experience
the same starts and outcomes. Randomize the slot of the source under
study. Its reading predicts the state with 95% fidelity to a mapping.
The moderate source has 70% literal agreement. The first mapping can
agree or disagree with the outcome. Reverse it in only one context,
then supply 0, 1, 2, 4, 8, 12 or 24 prior observations of that context
under its new mapping. Hold the other context fixed. Ask separately
about each start using the **same history and same focal report**, with
opposite true outcomes. The alternative is hidden unless bought.
Repeat with a stable common mapping and a global change. In a separate
source-choice control each sensor is useful in only one context, random
in the other. Exchange their roles across starts.

Test two further limits. Use an uninterrupted chain where the next
state becomes the next start. Separately use four symbols, unseen in
training, with a local cyclic remapping and a 65% alternative. Keep the
primary test and these probes separate. Compare against both previous
raw changing readers and the earlier unordered matching reader at seed
371 where applicable. Include a simple per-start table, a short recent
table, a rule that explicitly favors extremes, first offered, literal
agreement and a recent rule restricted to the queried state. Test
untrained weights, no start information, reversed chronology and broken
outcome attachments. Compare filtered reuse of the previous recurrent
reader on the balanced binary histories. Report losses and shortcuts.

Commit choices before revealing any current reports. Provide precisely
one chosen report per policy, commit forecasts before revealing outcomes.
Ties go to first offered and then lowest outcome index. Score exact
forecasts, changes of source and both probes right within the same
layout. Keep matched differences and uncertainty at layout level.
Paired conditions and model seeds are not independent replications.
At eight changed observations the primary criterion is that each reader
beats the moderate source on both contexts and beats each previous
unfiltered learner on jointly correct pairs. Check the contrasting
cases where either chronology or context is removed. Measure the cost
to the stable context versus the common mapping. Success against a
filtered or recent rule is a separate question. Stop after this fixed
test. Reopen Sophia's test journal and verify the first case for the
local eight-observation pair, the crossed sources, the continuous chain
and the four-symbol probe. No production changes or autonomous sampling.
