# Decision on stable body memory and passive observations

Proposed for [LOGOS workspace #16](https://github.com/c-daly/logos-workspace/issues/16).
Implementation branches are local. This decision covers the bounded Talos protocol
and Sophia's internal Python interface. No Foundry REST schema changes are needed.

## Identity and ownership

One Sophia can use several independent ordinary experience memories. Each
provider advertises its capabilities. An empty actuator list is valid. The body
controls its own feedback and safety. Only Sophia chooses whether to act.

| Field | Meaning |
| --- | --- |
| `body_id` | Configured body name, exact case and spelling. Must be printable, nonempty and unpadded. |
| `entity_id` | Connection lease. Still required for matching requests and replies. |
| `life_id` | Sophia uses `body:<body_id>` for each new persistent owner. |
| `conversation_id` | Original connection identifier on the retained occurrence. |

The earlier capability design called the stable field `body`. The experimental
provider already advertised `body_id`. Use the latter as an optional addition
to bounded-v1. Existing clients can ignore it. Keep an unnamed provider on
the existing single-life action path until it has a configured identity.
Never fall back to a host, port, session ID or position in a list.

Deploy the reader before configuring names. In Skala, supply `body_id:=Skala`
to the gym launch with the body port enabled, or use `--body-id Skala` with
`scripts/skala-sim gym-gazebo`. Configure the matching names in Sophia.
A different spelling addresses a different life. No automatic rename, merge or
import of legacy journals is performed. Keep old histories readable under
their existing names. Before a rename, explicitly decide whether to retain
the prior identifier or migrate the history with verified provenance.
Never rename the experimental `mira-sim-stationary` just to match a display label.

Duplicate configured names, concurrent intake under one name, mismatched
providers and unexpected identity changes fail explicitly. Operators must
assign unique names. A configured name alone cannot authenticate hardware
or detect sequential impostors. The memory owner can remain available through
a disconnected body. Closing the writer is a separate operation.

## Sensor and effect boundaries

`BodyObservationSession.observe()` records a passive frame in one ordinary
experience. Each sample keeps its own name, declared shape, units, coordinate
frame, status and capture time when available. The body clock applies locally.
Per-sensor timestamps override the envelope timestamp. `sensor_status` can
explicitly report quiet, missing, unavailable, stale or invalid. Missing inputs
never become zero measurements. Valid zeros remain valid. A stale envelope
is rejected. An unusable component does not discard other fresh modalities.
The existing action loop uses a separate range and setpoint feedback adapter.

A provider may use inline numeric data or a caller-supplied, body-specific
reader for opaque binary references. A reference carries `payload_ref`,
`size_bytes` and `sha256`. Check dimensions, length and digest before admission
and each resolution. Only the descriptor persists with that observation.
Its bytes require independent retention. The bounded message limit applies
to the wire envelope. Transport, retention, backpressure and production
authentication remain open. The integration test uses an inline camera sample.

## One recall operation

Set `SOPHIA_BODY_IDS` to a JSON array, for example
`["Skala","mira-sim-stationary"]`. Omit it to run the API without body owners.
The FastAPI lifespan restores these owners alongside Sophia's primary life,
exposes `app.state.body_memories`, and closes them before the shared driver.
Code running outside the API can own the same service directly.

```python
memories = await BodyMemories.start(driver, "neo4j", ["Skala", "mira-sim-stationary"])
try:
    with memories.session("Skala", connection) as intake:
        receipt = intake.observe()
    all_sources = await memories.recall()
    scans = await memories.recall(["Skala"], sensor="range_scan")
finally:
    await memories.close()
```

The caller owns the Talos connection. The native operation queries coordinators
in parallel. Each answer retains its body, original occurrence and receipt.
General lookup uses the observation kind. Sensor lookup includes only fresh
present or quiet reports. An optional inline value requests exact JSON content.
IDs and references are detached by the existing experience codec. These are
explicit lookup cues. Matching a tag does not establish semantic recognition.

Distinct readings of a requested sensor within one life yield `ambiguous`.
All alternatives survive, including ties. The operation makes no cross-body
ranking, clock alignment or claim that two sensors observed the same object.
`no_match` requires a successful search. A closed, absent or unreachable
source gives `unavailable`. A failed read or inconsistent provenance gives
`failed`. A caller-specified timeout bounds waiting for an individual result.
A worker thread already inside a database call can still finish afterward.

The evidence and protocol are in `experiments/body-memories-20261231/`.
Further attention, recognition and action experiments require separate review.
