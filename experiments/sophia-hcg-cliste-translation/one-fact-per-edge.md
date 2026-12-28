# One fact per edge in Hermes proposals

The revised prompt asks for a separate edge for each supported fact, including multiple predicates on the same ordered pair. Five short inputs were sent once each through the Hermes combined extractor using OpenAI `gpt-4.1-2025-04-14`. These runs used the startup vocabulary. The model saw the desert comparison example and a different design and construction example. The Jupiter comparison therefore checks following an example.

| Input | Type hints on the proposal | Proposed edges |
| --- | --- | --- |
| Jupiter is the largest planet in the solar system. | jupiter · planet, solar system · astronomical_system | jupiter → **LARGEST_IN** → solar system |
| Inez founded and leads Solace. | inez · person, solace · organization | inez → **FOUNDED** → solace<br>inez → **LEADS** → solace |
| Inez founded Solace. | inez · person, solace · organization | inez → **FOUNDED** → solace |
| Inez founded Solace but never led it. | inez · person, solace · organization | inez → **FOUNDED** → solace |
| Mercury is the closest planet to the Sun. | mercury · planet, sun · star | mercury → **CLOSEST_TO** → sun |

The first live Jupiter check also returned `LOCATED_IN`. It ran before the five recorded cases. This variation leaves open how consistently the extractor avoids redundant facts. The two control sentences produced no positive leadership claim. The negative sentence lost its explicit denial in the proposed edges. Omission differs from an explicit negative assertion.

## What crossed the service boundary

The live extraction requests succeeded. The first proposal assembly used a hosted embedding model name with the local embedding provider and failed at embedding. Each recorded completion was then replayed against the identical system and user messages, using local MiniLM at 384 dimensions. All five proposal builds finished without pipeline failures.

The Jupiter and two-fact proposals were supplied at the Hermes producer’s builder boundary. The isolated check exercised the Hermes delivery queue, Redis, Sophia’s separate intake and graph workers, continuing memory, Neo4j and Milvus. For each statement the raw association call ran and the proposal could be read back before graph processing. Both decisions about prior graph-bound evidence were misses. Two entity bindings were verified for each statement. The graph retained all three descriptive edges across the two pairs of endpoints. Both relationships in the second statement had the same source and target. Hermes read the expected context generation for each conversation, and a separate conversation had no context.

The graph started empty. The Hermes category hints survived, with no seeded realm hierarchy in this check. These results cover proposal structure and delivery. The samples do not establish general extraction accuracy, independent learning or later answer quality.

[System and user messages](jupiter-prompt-revised.json) · [Live responses and initial embedding failures](jupiter-atomic-live.json) · [Completed proposals, summarized](jupiter-atomic-replay.json) · [Redis and graph handoff](atomic-handoff.json)

## Does the type hint become an IS_A edge?

In a separate seeded graph, Sophia ingested the [saved proposal](openai-atomic-proposals.json).
Jupiter had base type `entity`, an `IS_A` edge to `entity`, and the hint `planet`.
The default maintenance pass had two members against a minimum of three.
It made zero naming calls and left the graph unchanged.

Five synthetic members and a supplied cluster name then exercised the write
path. Jupiter acquired `IS_A → planet → entity` and retained `LARGEST_IN`.
Mercury arrived after that pass, when the planet node existed. Its hint was
also `planet` and its immediate parent on intake was `entity`. There was no
subsequent pass for Mercury. This control establishes that Sophia can write the
chain when given the grouping and name. Independent discovery remains open.
[Seeded graph and controlled readback](jupiter-typing-readback.json)
