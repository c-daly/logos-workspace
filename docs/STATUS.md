# LOGOS Project Status

The five Sophia studies from [workspace PR #27](https://github.com/c-daly/logos-workspace/pull/27)
now live in [logos-experiments](https://github.com/c-daly/logos-experiments/tree/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310).
Download the linked HTML reports and open them locally to replay the recorded decisions.

## 31 December 2026 · [Matching a range scan to a side view](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/source-recognition-20261231/README.md)

Sophia recalled all 512 synthetic observations after reopening separate
body memories with a test journal. An external reader matched 64 of 64
unseen profiles and rejected 32 of 32 absences per camera orientation.
Known geometry tied the learned calibration. With only half a scan,
all 64 present cases remained ambiguous. The [replay](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/source-recognition-20261231/report.html)
shows how a wrong orientation can produce a convincing false match.

## 31 December 2026 · [Tracking a change in one starting state](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/contextual-transitions-20261231/README.md)

After eight fresh observations of a local reversal, two training runs
answered both the changed and unaffected questions correctly in 459 and
478 of 512 synthetic layouts. Filtering the previous recurrent reader's
history by starting state achieved 454 and 467. The combined reader
adapted sooner. Both filtered runs led after 24 observations.
The [interactive replay](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/contextual-transitions-20261231/report.html)
shows the same signal interpreted in two contexts. The reader remains
experimental.

## 31 December 2026 · [Learning which evidence to use](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/learned-transitions-20261231/README.md)

Four experimental recurrent learners predicted 478 of 512 fresh binary
outcomes correctly with a source that agreed only about 5% of the time.
After a reversal and four new examples, training with changes yielded
461–464 correct forecasts versus 34–43 with stable practice. The raw
learners struggled when the starting state determined the signal's
meaning. A separate learner handled that dependency but discarded order.
The [interactive comparison](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/learned-transitions-20261231/report.html)
uses recorded predictions. Sophia's memory supplied a separate replay
check. Production decisions are unchanged.

## 31 December 2026 · [Training attention](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/trained-attention-20261231/README.md)

On fresh synthetic streams, four rounds of practice answered 104 of 224
later questions. Twelve rounds answered 176, the limit with one read per
tick. The critic's advice reached that limit after one round in replay,
as did a simple rule that read on a change of range band. The test supplied
the previews and scheduler. [Paired scenes](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/trained-attention-20261231/report.html)
show where the same preview concealed different needs.

## 31 December 2026 · [Selective retention](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/selective-retention-20261231/README.md)

Across 224 synthetic cases Sophia recovered all 1,664 admitted peripheral
observations. An experimental four-slot filter retained every available
return to normal following one interruption on eight fresh layouts.
With two interruptions it lost the first in all eight. The fixture supplied
the focus, filtering and decision rules. The [per-reading comparison](https://github.com/c-daly/logos-experiments/blob/5cb826c0e976a7d05935ebb0ef9a1b77bdeff310/selective-retention-20261231/report.html)
shows which details each rule discarded.

## 31 December 2026 · [Independent body memories](designs/2026-12-31-body-memories.md)

The changes for [workspace #16](https://github.com/c-daly/logos-workspace/issues/16)
preserved a configured body name across Skala connections and admitted passive
measurements from two stationary Gazebo bodies. In the
[completed check](../experiments/body-memories-20261231/README.md), one
Sophia call returned both exact observations live and after a process restart.
Closing MIRA's memory left Skala's result intact. The first attempt lost
MIRA's connection during capture. The first successful run took 6.84 seconds
live and 7.72 seconds after restart for recall alone. With batched CPU
decoding, a fresh run took 379 ms live and 420 ms after restart.
[Matched replays](../experiments/body-memories-20261231/latency/batch/README.md)
isolate the change on one saved scene. Sustained interactive use, cross-body
recognition and physical behavior remain open.

## 30 December 2026 · [Skala simulation and Talos](https://github.com/c-daly/logos-workspace/issues/20)

The [direct control check](../experiments/skala-direct-controls-20261230/README.md)
used [Skala #5](https://github.com/c-daly/skala/pull/5) and
[Sophia #278](https://github.com/c-daly/sophia/pull/278) through the existing
Talos client. A supplied sequence steered, straightened, aimed the camera
while rolling and braked. A replacement process recalled all six measured
intervals without moving. A doorway trial showed the tracks still turning
after the chassis had stopped against a wall. The check now requires
independent evidence of sustained travel and rest before the next command.
One concurrent run lost control after three commands. A repeat with one
fewer active simulator completed the six steps. Autonomous steering and
physical motor and servo behavior remain untested.

The bounded body loop on Sophia and Talos main can restore six observed actions
in a new process. The [interruption checks](../experiments/skala-body-lifecycle-20261230/README.md)
also exercise missing confirmation, competing clients, pose reset and a world
clock rewind. A second process recalled both attempts at an identical pulse
and used only the confirmed one to predict its effect.

Skala's original simulator completed the pulse after the client disconnected.
[Skala #4](https://github.com/c-daly/skala/pull/4) interrupted it in the tested
cases. [Skala #3](https://github.com/c-daly/skala/pull/3) corrected the
diagnostic when feedback was lost. Both checks passed again on Skala main
at `d9b90dc`. Long-running operation, a silent network outage and physical
stopping remain unqualified.

## 28 December 2026 · [Sophia and Cliste integration](https://github.com/c-daly/logos-workspace/issues/16)

The first connected loop is on main in Sophia, Hermes and Apollo. The following
checks used branch builds. The next end-to-end test is to teach a fact,
correct it and ask a later question without supplying the answer. Check the
recorded evidence, the context Hermes actually received and the spoken answer.

| Work | Observed behavior | Remaining question |
| --- | --- | --- |
| [Ordered admission](https://github.com/c-daly/sophia/commit/83e4f55a35a935bd7abdd7429ffe4318531a9a10) · [Sophia #154](https://github.com/c-daly/sophia/issues/154) | Both replies from a second conversation entered the journal during a graph stall in three runs. All three rapid follow-ups missed context. | When can the next turn use the completed generation? |
| [Experience encoding](https://github.com/c-daly/sophia/commit/40c373db8562a3fcbbe70cbf822450dd0546f50a) · [Sophia #153](https://github.com/c-daly/sophia/issues/153) | Operational IDs stay available for provenance. Changing identifiers alone leaves encoded content stable in the tested cases. | Can later recall distinguish corrections and their sources? |
| [Direct association experiment](https://github.com/c-daly/sophia/commit/fc0b88af1ab45322890494d030e2d11e24bc9e29) | The combined branch includes both Sophia patches above. On 32 fixed histories, simple fragment overlap recovered the same candidate sets. | Does associative recall improve decisions on fresh cases with less textual overlap? |
| [Sophia catalog publication](https://github.com/c-daly/sophia/commit/bc499d7d42592902dc47b2c41c3d6f5109219012) and [Hermes extraction](https://github.com/c-daly/hermes/commit/014680389f85ca6ef83f671b9e43db1ab81f1bef) | The [proposal checks](../experiments/sophia-hcg-cliste-translation/one-fact-per-edge.md) retained two predicates on one ordered pair. | Can separate running extractors see new types and relations after a graph update? |

## May 2026 baseline

**Generated:** 2026-05-30
**Previous update:** 2026-05-25
**Foundry Version:** v0.7.1 (sophia/hermes pinned; apollo/talos still v0.5.0 — see S1-07)

> **Source of truth.** This status is reconciled against the code on `main` plus
> unmerged frontier branches, not against prose docs. Evidence trail:
> `vault/10-projects/LOGOS/2026-05-29-ecosystem-audit.md` (code-grounded audit,
> verified `file:line`) and `docs/plans/2026-05-29-roadmap-to-mts.md` (the MTS
> roadmap + Sprint-1 tickets). The 2026-05-30 issue realignment
> (`docs/plans/2026-05-30-issue-realignment.md`) carved the work into six MTS
> sprints on GitHub.

---

## The one-paragraph picture

**The foundation is strong; the cognitive core is still largely spec.** What is
built and solid: the service topology (5 repos, shared `logos_*` packages,
ports, config), the reified HCG ontology model, the ingest pipeline
(Hermes NER/embeddings → Sophia proposal processing → Neo4j + Milvus), the Redis
event bus with live inter-service ontology sync, the maintenance scheduler, and
the CI/test-stack/env tooling. What is **not** yet built: the autonomous
reasoning that turns that pipeline into a mind — feedback that mutates the graph,
the maintenance reasoning jobs, K-lines/curiosity/CWM-E gain, memory tiers, and
the persistent event-driven loop. Crucially, the audit found the *built* spine is
**silently broken at one load-bearing seam**: embeddings never durably persist,
which starves the type classifier and emergence. That bug is the keystone of the
near-term plan.

**Where the milestone line sits.** Against the full vision (grounding,
embodiment, the 13-paper program) this is an open-ended research program, not a
finite backlog. Against the concrete near-term milestone — **Minimum Thinking
Sophia (MTS)**, defined below — the project is roughly **35–40%**, and MTS is six
sprints out (see `docs/plans/2026-05-29-roadmap-to-mts.md`).

---

## Keystone finding: embeddings silently fail to persist

The audit's central finding, re-verified in current code:

- Live flow has entity nodes in Neo4j but the `hcg_*_embeddings` Milvus
  collections read **0**. Vector persistence is a no-op.
- **Sophia side** (`sophia/src/sophia/ingestion/proposal_processor.py:519-524`):
  the `batch_upsert_embeddings` call sits inside a warn-only `try/except` that
  swallows failure — the pipeline keeps going and logs a `warning`.
- **Logos side** (`logos/logos_hcg/sync.py:155`): the runtime Milvus schema uses
  an `auto_id` INT64 primary key with `uuid` as a plain field, while
  `upsert_embedding`/`batch_upsert_embeddings` call `collection.insert()`
  (`sync.py:315,365`) — so a re-synced `uuid` **appends a duplicate** instead of
  replacing, despite comments claiming upsert semantics. The init script
  (`infra/init_milvus_collections.py`) ships a *contradictory* `uuid`-PK schema,
  and the guard test encodes the init schema, so the divergence passes in CI.

**Consequence:** with no retrievable vectors, the type classifier degrades to the
fallback `'entity'` type for everything, and #505 emergent-type discovery loads 0
cluster members → "no qualifying clusters." This single seam neuters the whole
maintenance/emergence arm.

**Tracked as the Sprint-1 keystone:** **sophia#146** (warn-only swallow at
ingestion) depends on **logos#528** (upsert-by-uuid + schema reconciliation).
Fix logos#528 first, then sophia#146.

---

## What's built and solid

| Area | State | Evidence |
|------|-------|----------|
| Service topology + shared packages | Solid | `logos_config`, `logos_hcg`, `logos_events`, ports, 5 repos wired |
| Reified HCG ontology model | Solid | logos #490 merged on main (flexible-ontology migration) |
| Ingest pipeline (Hermes → Sophia → Neo4j/Milvus) | Built, runs | `ProposalBuilder` (now tested), `ProposalProcessor`; **but** embeddings don't persist (keystone) |
| Redis event bus + inter-service ontology sync | Built, on main | `logos_events.EventBus`; sophia #501 pub/sub publisher merged |
| Maintenance scheduler | Built, on main | sophia #508 merged — runs, but the reasoning jobs it would dispatch (#503/#504/#506) are unbuilt |
| Type classification via centroids | Built | sophia #129 / logos #494 — degrades to fallback while embeddings are empty (keystone) |
| CI / test-stack render-and-copy / env bootstrap | Active, recent | logos #524, logos-workspace #8/#9, apollo #165, sophia #143 |

## What's spec / in-flight / not started

| Area | State | Tracking |
|------|-------|----------|
| Emergent type discovery (#505) | Built + unit-tested, **unmerged**, can't run live until keystone lands | `feat/505-emergent-type-discovery` (sophia), `feat/505-name-cluster` (hermes) — S1-05 |
| Feedback that mutates the graph | Not started — `/feedback` is a stub that logs and returns | Sprint 2 (#499 epic, #503/#504/#506/#507) |
| Maintenance reasoning jobs | Not started — scheduler has ~no jobs | Sprint 2 |
| Orchestrator + persistent event-driven loop + daemons | Not started — Sophia is request/response | Sprint 3 (under-decomposed by design) |
| K-lines / curiosity / CWM-E gain | Not started — CWM-E state models exist, mechanisms don't | Sprint 4 |
| Memory tiers + planning-in-loop | Not started | Sprint 5 (#415 epic, #460/#464 et al.) |
| CWM→ontology consolidation (retire `logos_cwm_e`) | Not started — root cause of the empty Apollo dashboard | logos #496 (Sprint 6 reconcile) |
| Grounding / JEPA (CWM-G) | Research active, integration deferred (Horizon 2) | V-JEPA→CLIP PoC, txt_R@1 ≈ 0.371 vs 0.42 target |
| Embodiment via Talos | Paused (Horizon 2) | deliberate |

---

## Minimum Thinking Sophia (MTS) — the near-term milestone

MTS is the point where LOGOS stops being *infrastructure + a thin ingestion loop*
and becomes *a small mind that runs*: given a stream of experience (text for now),
Sophia **autonomously grows and maintains** a non-linguistic graph,
**reasons/plans** over it, **learns from feedback**, runs as a **persistent
event-driven loop**, and **surfaces its cognitive state in Apollo**. Everything
past MTS — JEPA grounding, Talos embodiment, the situated multi-device agent, the
efficiency program, the papers — is **Horizon 2**, deliberately out of scope here.

### The six MTS sprints

| # | Goal | Exit (abbrev.) | ~% after |
|---|------|----------------|----------|
| **1** | **Make the built spine actually run & be trusted** | ingest→embed→classify→emerge works on live infra; CI would catch a regression; #505 merged & live-verified | ~45% |
| **2** | Close the feedback loop (Learning v0) | feedback mutates the graph; maintenance jobs run | ~55% |
| **3** | Orchestrator + event-driven loop + daemons | Sophia runs as a persistent process reacting to bus events | ~65% |
| **4** | K-lines + curiosity + CWM-E gain (Cognition v1) | stimulus activates a constellation; non-activation emits curiosity; gain modulates processing | ~75% |
| **5** | Memory tiers + planning-in-loop | knowledge promotes ephemeral→STM→LTM; new knowledge triggers HCGPlanner | ~85% |
| **6** | Demonstrate the thesis (MTS integration) | recorded end-to-end session, Apollo rendering goal→plan→diary→cognitive-state | **~95% = MTS** |

Weight concentrates in Sprints 3–4 (the genuinely novel cognitive mechanisms).
Sprints S3/S4 are intentionally under-decomposed on the board — decompose when
they approach. Full detail and per-ticket ACs in
`docs/plans/2026-05-29-roadmap-to-mts.md`.

---

## Sprint 1 — "Make the built spine actually run & be trusted"

The active sprint. Goal: every component the audit found *built-but-secretly-broken
or untested* is fixed and provably working end-to-end, and #505 lands
live-verified. Critical path: **logos#528 → sophia#146 → {S1-04, S1-05}**.

| Ticket | What | Issue | State |
|--------|------|-------|-------|
| S1-01 🔴 keystone | Embedding persistence silently fails at ingestion | **sophia#146** | open |
| S1-02 🔴 | HCGMilvusSync can't upsert-by-uuid (auto_id PK) + schema divergence | **logos#528** | open |
| S1-03 🟠 | Redis missing from CI test stacks (pub/sub never exercised) | folded into logos #526 | open |
| S1-04 🟠 | De-vacuum integration tests + run them in CI | **logos#529** | open (5 prune PRs linked) |
| S1-05 🟢 | Finish & merge #505 emergent type discovery, live-verified | logos #505 | in-progress |
| S1-06 🟡 | FeedbackConfig default Hermes port 18000→17000 | folded into sophia #142 | open |
| S1-07 🟡 | Cross-repo foundry sync (apollo/talos still v0.5.0) + workspace hygiene | **logos#530** | open |
| S1-08 🟢 | Doc refresh (this document, VISION, COGNITIVE_LOOP, vault landing) | **logos#531** | in-progress |

**Sprint exit (DoD):** seed the demo scenario → run a `/llm` turn mentioning new
entities → confirm (a) embeddings land in Milvus, (b) the classifier assigns
non-fallback types, (c) `type_emergence` mints ≥1 real emergent type, (d) Apollo's
dashboard shows the result — and a CI run that **fails** if any of those breaks.

---

## Known live-data gotcha: empty Apollo dashboard

Apollo's dashboard shows **no graph and no persona entries, with no errors**. Root
cause is schema drift, not missing data: Apollo's `hcg_client.py` queries
`:Entity`/`:Process`/`:State`/`:Plan` labels and `persona_store.py` reads
`:PersonaEntry`, but Sophia no longer writes those as labels post-#490 (persona is
persisted as `cwm_e` CWM-state nodes). Empty result sets aren't errors → blank UI,
clean logs. This is the unstarted work of **logos #496** (consolidate CWM modules
into HCG ontology types; reconcile Apollo's reader), slated for **Sprint 6**.

---

## Deferred manual step (not in this PR)

The vault LOGOS landing/narrative still lists **old ports (18000/28000…) and dead
monorepo paths** and should be re-pointed at the audit
(`2026-05-29-ecosystem-audit.md`) and the MTS roadmap. The vault is edited through
a separate tool, not from this repo, so per S1-08 that update is left as a manual
follow-up for the maintainer. This PR refreshes only the in-repo workspace docs
(`docs/STATUS.md`, `docs/VISION.md`, `docs/COGNITIVE_LOOP.md`).
