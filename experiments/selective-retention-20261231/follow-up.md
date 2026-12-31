# Follow-up frozen after run 01 and before viewing the reserve

The comparison in [the first protocol](protocol.md) favored both conditional
rules on the planned contradiction measure. It also showed a weakness.
Switch recovered both contradictory readings on all eight layouts but paired
only 4 of 14 changed readings with their next ordinary observation. Bearing
managed 3 of 14. Those results motivated this separate follow-up.

Change just the external selection rule. For each bearing, retain one flag
for which side of the calibration midpoint the last observed range fell on.
Give priority to crossings in either direction, breaking ties toward more
recent captures. Store the two flags in two bytes in place of the prior
two-byte range. The same two reference observations and four eight-byte
slots remain. Each retained measurement must stand on its own. A flag cannot
reach the later answer process.

Use eight fresh layouts (seeds 64200–64207) and three matched variants each.
The first has no changes. The second swaps one pair at indices 3, 0, 4, 1,
5, 2, 1 and 3 respectively. The third swaps two nonadjacent pairs at
(0, 3), (1, 4), (2, 5), (0, 4), (1, 3), (0, 5), (2, 4) and (1, 5).
Vary presentation order. The last variant deliberately exceeds the available
slots if both departures and returns are to be retained. Run all six policies
including All on each variant, stopping at 144 cases. Preserve the original
inputs, scores, evidence and hashes for run 01.

Primary question on the single-swap reserve: does Transition keep more exact
departure and next-return pairs than Switch without losing any complete
contradictions or creating false revisions? Report failures, abstentions and
plain routine coverage. Report the overload result separately, including
which occurrence is lost. No inference of transfer beyond this generator.
A two-sided rule has a structural advantage here because the task explicitly
values threshold crossings. No tuning or new rules on the reserve.
