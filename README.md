# KGQA Agent Harness

Execution-first Freebase infrastructure for an agentic KGQA research harness.
The recommended pipeline builds an integer-encoded compact truth database
and a small runtime accelerator sidecar directly from the raw Freebase Parquet
shards. The original text-keyed builders remain available only for reproducibility.

The builder never uses benchmark queries as a relation whitelist. CWQ, WebQSP,
and GrailQA formal queries are only used by the post-build coverage audit.

The retention rationale, GrailQA Freebase compatibility mapping, and measured
capacity sample are documented in
[`docs/FREEBASE_COMPACT_STORAGE.md`](docs/FREEBASE_COMPACT_STORAGE.md).

## Install

```bash
cd /home/ubuntu/research/ssd/BeiqiLi/202607/kgqa-agent-harness
python -m pip install -e '.[test]'
```

## Dataset Registry

Create the split-safe manifest before compiling any gold formal query. The
registry uses the canonical 3098-question WebQSP train file from the local RJE
checkout and rejects identical train/test hashes or cross-split sample IDs.

```bash
kgqa-harness prepare-datasets \
  --output configs/datasets.yaml \
  --report /home/ubuntu/research/hdd01/freebase/agent_harness/reports/dataset_validation.json
```

Dataset loaders expose separate `offline_gold` and `inference` views. The
inference view never returns SPARQL, S-expressions, graph queries, or answers.

## Compile And Execute Gold Plans

CWQ SPARQL, WebQSP native parses, and GrailQA graph queries compile to the same
`QueryGraph -> ToolPlan` representation. WebQSP manual parses use SPARQL only
when no native inferential chain exists.

```bash
kgqa-harness compile-formal \
  --manifest configs/datasets.yaml \
  --dataset cwq \
  --split train \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/plans/cwq_train.jsonl

kgqa-harness execute-formal \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --plans /home/ubuntu/research/hdd01/freebase/agent_harness/plans/cwq_train.jsonl \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/executions/cwq_train.jsonl \
  --report /home/ubuntu/research/hdd01/freebase/agent_harness/reports/cwq_train_execution.json \
  --resume
```

Compilation writes structured unsupported rows instead of aborting the batch.
Execution preserves variable bindings, source ownership, CVT edges, literal
attributes, proof bundles, per-tool timings, and gold comparison metrics.
Use `--limit 100 --stratify-operators` for an operator-balanced smoke run.

Run every gold-bearing split with resumable execution and a combined
plan/question-level report:

```bash
bash scripts/run_full_formal_evaluation.sh
```

GrailQA `test_public` is intentionally excluded because it has no public gold
formal query or answer. The combined report is written to
`/home/ubuntu/research/hdd01/freebase/agent_harness/reports/formal_execution_summary.json`.
The same script first writes a QLever-ready missing topic-entity/relation audit
to `/home/ubuntu/research/hdd01/freebase/agent_harness/reports/dataset_db_coverage.json`.

Fetch audited gaps into a reviewable dry-run snapshot, then apply that exact
snapshot transactionally:

```bash
kgqa-harness patch-qlever-coverage \
  --coverage-report /home/ubuntu/research/hdd01/freebase/agent_harness/reports/dataset_db_coverage.json \
  --truth-db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness/staging

kgqa-harness patch-qlever-coverage \
  --coverage-report /home/ubuntu/research/hdd01/freebase/agent_harness/reports/dataset_db_coverage.json \
  --truth-db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness/staging \
  --reuse-fetched PATH_FROM_DRY_RUN/fetched_patch.json \
  --apply
```

Patch directories retain the source report, fetched QLever rows, and exact
inserted IDs. QLever-empty entities are reported but never fabricated.

## Trusted Executable Memory

Build planner-safe memory only from answer-exact train executions:

```bash
kgqa-harness build-trusted-memory \
  --manifest configs/datasets.yaml \
  --runtime-db /path/to/runtime_index.sqlite \
  --execution /path/to/cwq_train_execution.jsonl \
  --execution /path/to/webqsp_train_execution.jsonl \
  --execution /path/to/grailqa_train_execution.jsonl \
  --output-dir /path/to/trusted_v1
```

The command publishes `trusted_episodes.jsonl`, `memory.sqlite`, and
`build_report.json` only after validation succeeds. Runtime retrieval exposes
delexicalized plans and proof shapes without gold answers, formal queries,
bindings, or concrete proof entities.

```bash
kgqa-harness retrieve-memory \
  --memory-db /path/to/trusted_v1/memory.sqlite \
  --question "Which countries in Oceania have population below 523000?" \
  --predict-structure \
  --top-k 5
```

`--predict-structure` uses the question-only rule analyzer. It never reads a
ToolPlan or gold relation. The retriever first builds a question-only BM25 pool.
Predicted pattern/operator hints are reported immediately, but they only change
ranking when a live `--topic-type` or `--observed-relation` grounds the sketch in
the current KG neighborhood. Without live grounding, the command deliberately
keeps BM25 order stable.

`evaluate-memory-retrieval` accepts train execution files for
leave-one-parent-out evaluation and dev plan/execution files for held-out
evaluation. Predicted hints are the default; oracle hints must be requested
explicitly and are reported only as an upper bound.

```bash
kgqa-harness evaluate-memory-retrieval \
  --memory-db /path/to/trusted_v1/memory.sqlite \
  --query-execution /path/to/cwq_dev_execution.jsonl \
  --query-execution /path/to/grailqa_dev_execution.jsonl \
  --output /path/to/predicted_dev_retrieval.json \
  --structural-hints predicted \
  --top-k 1 --top-k 5 --top-k 10
```

The report includes question-only BM25 retrieval, safe `predicted_hybrid`
retrieval, rule-based QuerySketch pattern accuracy, operator
precision/recall/F1, hint coverage, and actual rerank coverage. Before live KG
observations are supplied, the safe hybrid equals BM25 by design. Use
`--structural-hints both` only for a separate oracle comparison.

## Live Relation Grounding

Observe direct relation schemas before expanding any target entities:

```bash
kgqa-harness observe-relation-options \
  --runtime-db /path/to/runtime_index.sqlite \
  --entity m.0fhp9 \
  --direct-only
```

If a selected direct option ends at a mediator, expand only that relation's
CVT fields:

```bash
kgqa-harness observe-relation-options \
  --runtime-db /path/to/runtime_index.sqlite \
  --entity m.0fhp9 \
  --cvt-relation government.governmental_jurisdiction.governing_officials \
  --cvt-direction forward
```

The store aggregates over the complete input entity set. It does not sample or
return frontier entities. `ground-relation-slot` combines these live options
with trusted-memory paths and reports every score component.

Teacher-forced source-set evaluation measures relation availability and rank;
it is deliberately not reported as end-to-end QA accuracy:

```bash
kgqa-harness evaluate-relation-grounding \
  --runtime-db /path/to/runtime_index.sqlite \
  --memory-db /path/to/memory.sqlite \
  --query-execution /path/to/cwq_dev_execution.jsonl \
  --output /path/to/cwq_dev_grounding.json \
  --top-k 1 --top-k 5 --top-k 10
```

The report separates a relation present on the current source rows
(`live_edge_option`) from an optional relation that is schema-valid and can be
executed with missing-value semantics (`schema_optional_option`). Metadata
projection relations such as `type.object.name` are counted separately and do
not affect relation-grounding recall. Results are also stratified by tool, slot
role, CVT status, source cardinality, and relation prefix.

## Policy Memory And Isolated Policy Evaluation

Build relation-free plan memory and teacher-forced step memory from immutable
trusted training episodes. Every accepted plan is replayed through the same
runtime executor, and all schema options observed before each learned decision
are persisted without frontier entities:

```bash
kgqa-harness build-policy-memory \
  --trusted-memory /home/ubuntu/research/hdd01/freebase/agent_harness/memory/trusted_v1/memory.sqlite \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/cwq_train_execution.jsonl \
  --execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/webqsp_train_execution.jsonl \
  --execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/grailqa_train_execution.jsonl \
  --output-dir /home/ubuntu/research/hdd01/freebase/agent_harness/memory/policy_v1 \
  --progress-every 1000 \
  --resume
```

`plan_episodes.jsonl` contains delexicalized, relation-free `QuerySketch`
labels. `step_episodes.jsonl` contains delexicalized state signatures and the
verified next joint action. `policy_memory.sqlite` contains FTS5 plan/step
indexes, a normalized relation-option dictionary, and complete state-to-option
associations. The replay first applies the same anchor-order optimizer used by
formal execution. If a verified intermediate result exceeds the configured
materialization threshold, later cardinalities and postconditions are reused
from the trusted trace while relation options are enumerated from live runtime
type schema; this is reported separately as `verified_trace_reuse`.

If an already-published policy memory predates type-compatible schema and CVT
path observation, inspect the recoverable missing options without modifying the
artifact:

```bash
kgqa-harness repair-policy-memory-options \
  --policy-memory /home/ubuntu/research/hdd01/freebase/agent_harness/memory/policy_v1/policy_memory.sqlite \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --progress-every 100
```

Add `--apply` to update only missing-option states in place. The repair derives
candidate relations from explicit type parents, type memberships shared by all
instances, and complete direct/CVT literal schema paths before consulting the
verified action for coverage. It never inserts the gold relation directly.
SQLite updates are transactional, and `step_episodes.jsonl` plus
`build_report.json` are regenerated after a successful quick check.

Evaluate operation structure without using gold formal queries as input:

```bash
kgqa-harness evaluate-operation-sketch \
  --manifest configs/datasets.yaml \
  --policy-memory /home/ubuntu/research/hdd01/freebase/agent_harness/memory/policy_v1/policy_memory.sqlite \
  --query-execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/cwq_dev_execution.jsonl \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/reports/cwq_dev_operation_sketch.json \
  --top-k 1 --top-k 5 --top-k 10
```

Evaluate operation and relation selection with source bindings teacher-forced:

```bash
kgqa-harness evaluate-joint-action \
  --manifest configs/datasets.yaml \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --policy-memory /home/ubuntu/research/hdd01/freebase/agent_harness/memory/policy_v1/policy_memory.sqlite \
  --query-execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/cwq_dev_execution.jsonl \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/reports/cwq_dev_joint_action.json \
  --top-k 1 --top-k 5 --top-k 10
```

The joint-action evaluator uses gold bindings only to reconstruct each source
state. Candidate slots come from the question-only predicted sketch; candidate
relations come from live observations and train step memory. Gold actions are
consulted only after ranking. These metrics isolate policy selection quality
and are not end-to-end answer scores.

## Dataset-Aware Joint Action Ranker

Install the optional ranking dependency:

```bash
python -m pip install -e '.[ranking,test]'
```

Policy schema v2 records input arity, source kinds, previous tool, and decision
stage. Rebuild `policy_v1` after upgrading; an older schema is rejected rather
than migrated silently.

Export complete legal action groups and a sampled training view. Complete
relation options and action identities are retained as a compact audit view in
`candidates_all.parquet`. Expensive model features are computed only after
negative selection: all positives and hard negatives plus the configured
ordinary-negative sample are written to `candidates_train.parquet`. Official
dev candidates retain full features in `candidates_validation.parquet` and
never enter model fitting. Schema-valid zero-edge options are enumerated from
all current source types, rather than copied from the gold ToolCall.
StepMemory retrieval is hierarchical: one question-level PlanMemory BM25 pool
is reused by every state in the plan, and state/slot features rerank only the
steps attached to those retrieved plans. This avoids a full StepMemory FTS
query for every decision while preserving leave-one-parent-out retrieval.

```bash
kgqa-harness export-action-ranking-data \
  --manifest configs/datasets.yaml \
  --policy-memory /home/ubuntu/research/hdd01/freebase/agent_harness/memory/policy_v1/policy_memory.sqlite \
  --execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/cwq_train_execution.jsonl \
  --execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/webqsp_train_execution.jsonl \
  --execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/grailqa_train_execution.jsonl \
  --validation-execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/cwq_dev_execution.jsonl \
  --validation-execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/grailqa_dev_execution.jsonl \
  --output-dir /home/ubuntu/research/hdd01/freebase/agent_harness/ranking/action_v1 \
  --plan-top-k 5 \
  --max-ordinary-negatives 256 \
  --seed 17
```

If a combined export is interrupted after train groups finish but while
processing validation, keep the closed partial directory and rebuild only the
validation view:

```bash
kgqa-harness export-action-ranking-validation \
  --manifest configs/datasets.yaml \
  --policy-memory /path/to/policy_v1/policy_memory.sqlite \
  --validation-execution /path/to/cwq_dev_execution.jsonl \
  --validation-execution /path/to/grailqa_dev_execution.jsonl \
  --output-dir /path/to/action_v1_validation
```

The ranker can then combine the recovered train and validation directories via
`--validation-ranking-data`. Unsuccessful validation executions are counted
and skipped rather than aborting the full export.

Train a global LambdaRank model and one residual model per dataset:

```bash
kgqa-harness train-action-ranker \
  --ranking-data /home/ubuntu/research/hdd01/freebase/agent_harness/ranking/action_v1 \
  --output-dir /home/ubuntu/research/hdd01/freebase/agent_harness/rankers/action_v1 \
  --scope global-and-domain \
  --oof-folds 5 \
  --num-threads 8
```

CWQ and GrailQA residual weights use the exported official dev groups. WebQSP
uses a stable parent-level 20% training fold because its standard release has
no equivalent official dev split. A residual is published with `beta=0` when
it does not improve Joint Recall@5, with NDCG@10 and the smaller beta used as
tie breakers.

Evaluate all ranking modes under identical teacher-forced source states and
the shared legal-action enumerator:

```bash
kgqa-harness evaluate-action-ranker \
  --manifest configs/datasets.yaml \
  --runtime-db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --policy-memory /home/ubuntu/research/hdd01/freebase/agent_harness/memory/policy_v1/policy_memory.sqlite \
  --ranker-dir /home/ubuntu/research/hdd01/freebase/agent_harness/rankers/action_v1 \
  --query-execution /home/ubuntu/research/hdd01/freebase/agent_harness/runs/formal_final_20260719/executions/cwq_dev_execution.jsonl \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/reports/cwq_dev_action_ranker.json \
  --top-k 1 --top-k 5 --top-k 10
```

The report compares heuristic, StepMemory-only, global, domain-only, and
global-plus-residual scores. It also reports candidate coverage, full-plan
recall, CVT/direct/optional strata, MRR, NDCG, and parent-bootstrap confidence
intervals. These are isolated policy metrics, not end-to-end answer accuracy.

## Python Tool API

The runtime sidecar is the only path callers need to provide. It locates and
attaches the immutable compact truth database from its metadata.

```python
from kgqa_agent_harness import CompactFreebaseStore, ToolPlanExecutor
from kgqa_agent_harness.tools import KGTools

with CompactFreebaseStore(
    "/home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite"
) as store:
    tools = KGTools(store)
    attractions = tools.expand_forward(
        ["m.0fhp9"], "travel.travel_destination.tourist_attractions"
    )
```

Execution tools do not apply hidden frontier limits. Relation observation is
schema-level aggregation; large candidate sets are joined through temporary
SQLite input tables rather than queried one entity at a time.

Keep SQLite temporary files on HDD:

```bash
export SQLITE_TMPDIR=/home/ubuntu/research/hdd01/freebase/agent_harness/staging/sqlite_tmp
mkdir -p "$SQLITE_TMPDIR"
```

## Build The Truth Database

### Recommended Compact Build

Profile the retention policy before committing to a multi-hour build. The
profile scans evenly spaced shards when `--sample-shards` is present and scans
all 964 shards when it is omitted. Formal queries are used only to detect an
accidental blocked relation; they never become a relation whitelist.

```bash
kgqa-harness profile-source \
  --parquet-dir /home/ubuntu/research/hdd01/freebase/data \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/reports/source_profile.json \
  --dataset /home/ubuntu/research/hdd01/QADatasets/CWQ/ComplexWebQuestions_train.json \
  --dataset /home/ubuntu/research/hdd01/QADatasets/CWQ/ComplexWebQuestions_dev.json \
  --dataset /home/ubuntu/research/hdd01/QADatasets/CWQ/ComplexWebQuestions_test.json \
  --dataset /home/ubuntu/research/hdd01/QADatasets/WebQSP/WebQSP.train.json \
  --dataset /home/ubuntu/research/hdd01/QADatasets/WebQSP/WebQSP.test.json \
  --dataset /home/ubuntu/research/ssd/BeiqiLi/202607/PoG/data/grailqa.json \
  --sample-shards 32
```

The compact policy retains all executable entity relations, English/untagged
literals, exact type membership, type hierarchy, relation schema, explicit CVT
types, `base.*`, `user.*`, and benchmark-used `common.*` relations. It removes
multilingual presentation literals, web/document payloads, provenance, and the
very large `common.notable_for.display_name` cache. Entity and relation strings
are dictionary encoded once; graph edges contain integer IDs.

Build into the dedicated HDD directory. Published outputs are never
overwritten, and partial builds remain resumable in `staging`.

```bash
export SQLITE_TMPDIR=/home/ubuntu/research/hdd01/freebase/agent_harness/staging/sqlite_tmp
mkdir -p "$SQLITE_TMPDIR"

kgqa-harness build-compact-truth \
  --parquet-dir /home/ubuntu/research/hdd01/freebase/data \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness/staging \
  --batch-rows 500000 \
  --scan-workers 4 \
  --cache-mib 16384 \
  --validation-mode structural \
  --resume
```

Compact truth separates entity and literal edges. It builds only the indexes
needed by topic-centered KGQA: forward expansion, reverse entity expansion,
direct literal lookup, normalized label/alias lookup, and reverse type lookup.
There is no global relation-edge index and no duplicated primary-name alias.

Infer CVT nodes after truth publication. The first command builds a resumable
analysis database and report without modifying truth. Review the report, then
apply the exact same analysis with `--resume --apply`:

```bash
kgqa-harness repair-cvt \
  --truth-db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness/staging \
  --batch-nodes 1000000 \
  --cache-mib 8192 \
  --report /home/ubuntu/research/hdd01/freebase/agent_harness/reports/cvt_repair_report.json

kgqa-harness repair-cvt \
  --truth-db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness/staging \
  --batch-nodes 1000000 \
  --cache-mib 8192 \
  --report /home/ubuntu/research/hdd01/freebase/agent_harness/reports/cvt_repair_report.json \
  --resume \
  --apply
```

CVT inference first maps the dump's explicit `freebase.type_hints.mediator`
type-profile resources to uniquely named executable schema types. It then
identifies unnamed bridge nodes and accepts typed
nodes whose type has at least five members and at least 95% bridge coverage.
Untyped bridge nodes use a lower-confidence structural fallback. The repair
stores its original mediator flags and intermediate analysis in the staging
database, so the 46 GiB truth graph does not need to be copied or rebuilt.

### Legacy Text-Keyed Builder

Run this in tmux. The published output is never overwritten. Each Parquet shard
is committed atomically, so the same command with `--resume` continues from the
last completed shard.

```bash
kgqa-harness build-truth \
  --parquet-dir /home/ubuntu/research/hdd01/freebase/data \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/truth/freebase_truth.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/staging \
  --batch-rows 100000 \
  --scan-workers 4 \
  --cache-mib 16384 \
  --validation-mode structural \
  --resume
```

For a resume smoke test, add `--stop-after-shards 1`. The command intentionally
leaves the `.partial` database unpublished; rerun without that option and with
`--resume` to finish.

## Build The Runtime Index

### Recommended Compact Sidecar

The compact runtime is an accelerator, not another copy of the KG. It stores relation
lookup/statistics and compact one-hop CVT literal rows. At query time the store
opens the truth database immutable and attaches the sidecar immutable.

`build-compact-runtime` now refuses CVT materialization when `truth.cvt_node` is
empty, preventing a relation-only sidecar from being reported as complete.

```bash
kgqa-harness build-compact-runtime \
  --truth-db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness/staging \
  --batch-rows 250000 \
  --cache-mib 16384 \
  --validation-mode structural \
  --resume
```

Direct literals are not materialized again: `literal_edge(head_id,
relation_id)` already provides the required lookup. Use
`--no-materialize-cvt-literals` only for a minimal smoke build.

### Legacy Single-File Runtime

```bash
kgqa-harness build-runtime \
  --truth-db /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/truth/freebase_truth.sqlite \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/runtime/runtime_index.sqlite \
  --staging-dir /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/staging \
  --materialize-cvt-literals \
  --batch-rows 250000 \
  --cache-mib 16384 \
  --validation-mode structural \
  --resume
```

The runtime index contains entity labels, aliases, exact type membership,
relation schema, bidirectional adjacency indexes, node/relation statistics, and
both direct and one-CVT-hop literal attribute rows. A runtime process can open
this one database using `mode=ro&immutable=1`.

## Validate And Audit

For the compact build:

```bash
kgqa-harness inspect-db \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite

kgqa-harness validate-index \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness/truth/freebase_truth.sqlite \
  --representative

kgqa-harness inspect-db \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite

kgqa-harness audit-formal-queries \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite \
  --dataset /path/to/ComplexWebQuestions_train.json \
  --dataset /path/to/WebQSP.train.json \
  --dataset /path/to/grailqa.json \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness/reports/formal_query_coverage.json
```

The compact runtime records the immutable truth path in metadata, so diagnostic
commands can attach the truth database without duplicating graph tables.

For the legacy single-file build:

```bash
kgqa-harness inspect-db \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/runtime/runtime_index.sqlite

kgqa-harness validate-index \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/runtime/runtime_index.sqlite \
  --representative

kgqa-harness audit-formal-queries \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/runtime/runtime_index.sqlite \
  --dataset /path/to/ComplexWebQuestions_train.json \
  --dataset /path/to/WebQSP.train.json \
  --dataset /path/to/grailqa_v1.0_train.json \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/reports/formal_query_coverage.json

kgqa-harness benchmark-index \
  --db /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/runtime/runtime_index.sqlite \
  --samples 100 \
  --output /home/ubuntu/research/hdd01/freebase/agent_harness_legacy/reports/runtime_benchmark.json
```

Use `validate-index --quick` for routine checks. The default full integrity check
is intentionally expensive. Build commands support `--validation-mode structural`,
`quick`, and `full`; use structural for large HDD builds, quick for a bounded
publish-time scan, and run the full check later as an independent archival check.
