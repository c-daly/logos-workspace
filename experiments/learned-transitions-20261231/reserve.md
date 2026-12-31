# Can the behavior be learned from raw histories?

Follow-up frozen after run 01, before training a recurrent reader or
generating the reserve. The first architecture compares symbols only
within each role. Complementing every binary reading and its history
therefore preserves its input representation up to permutation. The equal
490/512 scores at both extremes do not by themselves show learning of
that symmetry. The first model also scored only 22/512 immediately after
a reversal and loses chronological order. Keep those results.

For an independent test of the mechanism, restrict this follow-up to
two outcomes. Remove all equality features, match counts, symmetric
pooling and alphabet permutations from the architecture. Train an LSTM
with 24 hidden units on raw ordered triples of binary numbers. Present
the current starting bit for selection, then the chosen reading bit
for forecasting. No hand-coded relation between symbols, recent history
window, sign rule, reliability input or supplied action preference.
Train with the same downstream losses, forced exposure and uniform
starts and outcomes as in run 01. Use 48 previous episodes, 128 per
batch, 2,000 AdamW steps at 0.003, seeds 461 and 462. Compare two matched
curricula. In one the mapping is stable. In the other half the examples
change their mapping once, at a random boundary. Keep the streams of
random draws and initial weights paired. Save and test every final
checkpoint. No tuning on these results.

Use new seeds 86200–86711 for 512 binary histories. Keep the same paired
aligned, contrary, state-dependent, random and constant conditions.
Measure abrupt reversal from 95% to 5% agreement after 0, 1, 2, 4, 8,
12, 24 and 48 new observations, preserving exactly the same present
reading and true outcome. The extreme with 48 new observations is the
contrary condition. Recent evidence is supplied through forced reads.
Compare the two curricula, untrained weights, the original frozen
transition reader at seed 371, first, literal, pooled and per-start
tables, a table limited to the last 24, and a rule that explicitly
prefers either extreme and reverses a below-chance reading.
Remove start information and reverse chronological order as separate
controls on the recurrent models. Keep source choice, revealed reading,
forecast, and per-case differences. Separately measure a shuffled
association control. A useful learned choice must beat the literal
moderate source on both extremes and select the informative source
in a majority of cases. Compare the conditional case with start removed.
Report first recovery above the moderate alternative and any later
regression, including losses under stable conditions. No claim about
universality beyond these controlled inputs.
