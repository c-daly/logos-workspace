# Does more training make the raw learner consistent?

The 2,000-step training curves show late improvement and seed dependence.
Seed 461 on stable data remained near 50% through step 2,000. The same
initialization exposed to occasional changes only began improving around
step 1,800. Seed 462 on stable data improved earlier. Freeze this follow-up
before completing the original evaluation. Keep all original runs.

Replay the identical two curricula and two seeds to 6,000 steps. Require
the 2,000-step weights to match the earlier run exactly. Keep the same
models, inputs, losses, optimizer and learning rate. No checkpoint
selection. Evaluate the original and extended versions together on
512 fresh paired cases per binary condition, seeds 89000–89511. Use
the reserve comparisons and all eight reversal points. Assess whether
every run beats the moderate source in both stable extreme cases.
Test the additional value of the starting state and chronology with
the same ablations. Retain all losses and end this study there.
