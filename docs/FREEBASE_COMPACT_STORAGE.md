# Compact Freebase Storage For KGQA

## Goal

The compact database is the executable Freebase substrate for CWQ, WebQSP,
and GrailQA. It is not an RDF archive and it is not a text corpus. It keeps the
graph, literals, and schema metadata needed to execute formal queries and agent
tools while removing presentation and provenance payloads that do not
participate in KGQA reasoning.

The compact build is published directly under the `agent_harness` directory.
Builders refuse to overwrite a published output and use separate partial files
for resumable construction.

## Compatibility Baseline

GrailQA recommends [dki-lab/Freebase-Setup](https://github.com/dki-lab/Freebase-Setup).
That project fixes missing RDF datatype decorations and loads the full dump into
Virtuoso. It does not define a KGQA-specific relation whitelist or remove large
presentation predicates. Its schema notes identify metadata that a compatible
executor must retain:

| Freebase metadata | Compact representation |
| --- | --- |
| `type.object.name` | `entity_label` or schema name |
| `common.topic.alias` | `entity_alias` |
| `type.object.type` | `entity_type` |
| `type.type.properties` | relation domain fallback |
| `type.type.expected_by` | relation range fallback |
| `type.property.schema` | relation domain |
| `type.property.expected_type` | relation range |
| `freebase.type_profile.included_types` | `type_parent` |
| `freebase.type_profile.strict_included_types` | `type_parent` |
| `freebase.type_hints.mediator` | type-profile audit signal |
| `type.property.master_property` | relation schema |
| `type.property.reverse_property` | relation schema |

Direct property declarations are authoritative. The inverse
`properties/expected_by` forms only fill missing domain or range values.

The source Parquet already separates literal datatype and language. Numeric
values are additionally recognized from their lexical form, and ISO-like dates
are recognized when the original Freebase dump omitted datatype decoration.
Raw values and datatypes are always retained for audit.

## Retention Policy

### Kept

- All executable entity relations with `m.*` or `g.*` subjects.
- English and untagged semantic literals.
- Exact entity type membership and the three supported type-parent predicates.
- Relation domain, range, reverse/master relation, uniqueness, and names.
- CVT nodes inferred conservatively from bridge structure and type-level
  coverage. Freebase mediator hints attached to `m.*` type-profile resources
  are not treated as executable type IDs.
- `base.*` and `user.*` semantic relations.
- Benchmark-used `common.*` relations including `common.topic.image`,
  `common.topic.notable_types`, `common.topic.notable_for`,
  `common.notable_for.object`, and `common.notable_for.notable_object`.
- Raw CVT edges. A CVT relation path is never flattened into a synthetic
  relation in the truth database.

### Removed

- Non-English names, aliases, and semantic literal payloads.
- GUID, key, permission, creator, timestamp, and attribution facts.
- Descriptions, articles, webpages, equivalent webpages, document text, and
  image-object metadata.
- `common.notable_for.display_name` and
  `common.notable_for.predicate`, which form a very large presentation cache.
- Unhandled `type.*` implementation metadata after the executable schema fields
  above have been routed into normalized tables.

Formal benchmark queries are used only to audit this policy. They do not become
a relation whitelist, so test relations cannot affect database construction.

## Storage Model

The compact truth database dictionary-encodes node, type, and relation strings.
Entity and literal edges are split:

```text
entity_edge(head_id, relation_id, tail_id)
literal_edge(head_id, relation_id, value_text, value_num, value_date, ...)
```

Only topic-centered query indexes are built:

- forward entity expansion;
- reverse entity expansion;
- direct literal lookup;
- normalized label and alias lookup;
- reverse type membership.

The runtime database is a sidecar, not a second graph copy. It contains relation
lookup/statistics and optional one-CVT-hop literal proof rows. Runtime opens both
truth and sidecar using read-only immutable SQLite connections.

## Measured Sample

On 16 evenly spaced source shards:

| Metric | Result |
| --- | ---: |
| Raw rows | 51,962,707 |
| Entity edges | 5,879,015 |
| Literal edges | 2,096,563 |
| Retained edges | 7,975,578 |
| Final truth size with indexes | 742.2 MiB |
| Scan + index + finalize time | about 113 seconds |
| Runtime sidecar in this partial sample | 1.1 MiB |

The independently sampled source profile estimates about 380.6 million entity
edges and 99.0 million literal edges in the full build. Linear size projection
from the complete 16-shard build is approximately 45 GiB for compact truth.
Treat this as a planning estimate: global dictionary reuse lowers some costs,
while the full edge distribution and explicit CVT materialization can raise
others.

The same source profile found zero blocked formal relations across CWQ train,
dev and test, WebQSP train and test, and the locally available GrailQA data.

## Build And Acceptance

Run the source profile first, then build into a new HDD directory using the
commands in the project README. Accept the full database only when all of the
following hold:

1. All 964 source shards are committed and source row accounting is exact.
2. Structural validation and all required index probes pass.
3. CVT repair has completed and both `cvt_node` and the runtime CVT literal
   materialization are non-empty.
4. Formal-query audits report no policy-blocked relations.
5. Representative CWQ, WebQSP, and GrailQA paths execute against the compact
   store, including reverse edges, type hierarchy, CVT literals, and
   argmin/argmax attributes.
6. Random retained and dropped records agree with the raw Parquet source.
7. Full `PRAGMA integrity_check` is run separately before archival, not in the
   latency-sensitive publish step.
