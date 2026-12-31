# Can two observations identify a previously unseen profile?

Multi-source recognition experiment for [workspace #16](https://github.com/c-daly/logos-workspace/issues/16).
Freeze before generating observations. The earlier [body memory study](../body-memories-20261231/README.md)
demonstrated simultaneous recall. This test asks which, if any, of four
camera observations corresponds to a separate range scan. No motion,
production changes or physical sensing.

## Two stationary synthetic views

A relief has eight vertical columns. Each half contains a permutation of
40, 80, 120 and 160 mm heights. Every relief has the same height histogram.
A downward strip of eight range samples measures distance from 360 mm,
with independent uniform integer errors of ±4 mm. An orthographic
side view is an 18 by 16 binary silhouette. Each column occupies two
pixels horizontally. Each pixel column has an independent height error of
−1, 0 or +1 pixel at 10 mm per pixel. A separate two-level light sensor
on the camera side supplies a downstream question. Both levels appear
twice in each gallery. Hide light values until the choice is committed.
The two cameras in the paired conditions have opposite horizontal axes.
These are analytical projections, not a claim about installed sensors.

Train on 48 simultaneous pairs per mounting. Pairing is supplied only
during fitting. Hold out both the left and right permutations used in
evaluation. Use fixed partition seed 31301. Keep the two closest
permutations related by exchanging 40 and 80 mm together in the split.
Six held-out pairs per half supply four groups of three distinct
permutations each. Cross the four left and four right groups to make 16
gallery layouts. In each, the first two left and right variants form a
two-by-two product. Four queries have matches. Two others replace just
one half with the third variant and have no match. Hold the same gallery
for all six decisions, shuffle capture order independently, and randomize
camera presentation. No synchronized clocks or joint IDs in evaluation.
Both mountings repeat the same underlying profiles. Do not treat paired
conditions, shared halves, or requests within a gallery as independent.

## Native boundary and learned association

Use passive sensor sessions with two separate Sophia memories and the
test journal. Close and reopen before one generic BodyMemories recall per
batch. Validate the original observations, sources and receipts. Check
what the native result supplies, and query the exact first range sample
as a sensor-specific control. An external reader receives only numeric
samples, never IDs, sequence numbers, times, setup labels, other query
answers or truth. Present each query independently with all four views.
Choose the index before looking up the corresponding light reading.
Do not give credit for recovering the same timestamp or event.

Fit a least-squares map from silhouette column occupancies (paired
pixel columns averaged) to the eight ranges. Use an intercept, no
tuning. Accept a candidate only when every visible predicted distance
agrees within 18 mm, below half the smallest height step. Return the
unique compatible view, abstain on multiple matches, report no match
when none fit and mark unavailable evidence separately. Record all
predicted distances, compatible indices, committed choices, errors
and subsequent use. The absolute tolerance, aligned column grouping,
training pairs and association procedure are supplied.

Compare a shuffled training correspondence, direct and reflected
geometry, correctly calibrated geometry, nearest training exemplar,
always first, and no evidence. Apply both learned maps across both
mountings. Check reversing presentation order and dropping either
half of the scan. Test absent views, wrong light attachment, missing
sensing and cases without a matching physical profile. No second
training pass or evaluation-based threshold selection. Retain failures.

Primary endpoints are correct unique matches out of 64, correct
absence decisions out of 32, incorrect commitments and usable light
answers, separately per mounting. For the partial controls, report
how often the reader refuses to resolve the 64 ambiguous requests.
An improvement over scrambled correspondences supports learning a
sensor relation. A tie with a geometric rule limits the explanation
to calibration. Profile compatibility cannot distinguish physical
copies or establish autonomous object recognition.
