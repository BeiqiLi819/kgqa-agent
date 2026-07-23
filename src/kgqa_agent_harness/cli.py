from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys

from .db.diagnostics import (
    audit_formal_queries,
    benchmark_runtime_index,
    inspect_database,
    validate_database,
)
from .db.runtime_builder import RuntimeBuildOptions, build_runtime_index
from .db.truth_builder import TruthBuildOptions, build_truth_database
from .db.compact_truth_builder import CompactTruthBuildOptions, build_compact_truth_database
from .db.compact_runtime_builder import (
    CompactLiteralIndexOptions,
    CompactRuntimeBuildOptions,
    build_compact_literal_indexes,
    build_compact_runtime_index,
)
from .db.source_profile import SourceProfileOptions, profile_freebase_source
from .db.cvt_repair import CVTRepairOptions, repair_cvt_metadata
from .db.qlever_patch import QLeverCoveragePatchOptions, patch_truth_from_qlever_coverage
from .db.snapshot_sync import QLeverSnapshotSyncOptions, sync_qlever_snapshot
from .datasets import audit_dataset_manifest_coverage, prepare_dataset_manifest
from .snapshot_audit import SnapshotAuditOptions, audit_snapshot_drift
from .memory import (
    MemoryQuery,
    MemoryRetriever,
    RetrievalEvaluationOptions,
    TrustedMemoryBuildOptions,
    build_trusted_memory,
)
from .memory.evaluation import evaluate_memory_retrieval
from .policy import (
    JointActionEvaluationOptions,
    OperationSketchEvaluationOptions,
    PolicyMemoryBuildOptions,
    PolicyOptionRepairOptions,
    build_policy_memory,
    evaluate_joint_action,
    evaluate_operation_sketch,
    repair_policy_memory_options,
)
from .ranking import (
    RankerEvaluationOptions,
    RankerTrainingOptions,
    RankingExportOptions,
    RankingValidationExportOptions,
    evaluate_action_ranker,
    export_action_ranking_data,
    export_action_ranking_validation,
    train_action_ranker,
)
from .agent import (
    GroundingEvaluationOptions,
    RelationOption,
    RelationSlot,
    RuleBasedQueryAnalyzer,
    SlotRelationGrounder,
    evaluate_relation_grounding,
)
from .store import CompactFreebaseStore
from .workflows import compile_formal_dataset, execute_formal_plans, summarize_formal_executions


def _path(value: str) -> Path:
    return Path(value).expanduser()


def _add_build_common(
    parser: argparse.ArgumentParser,
    *,
    default_batch: int,
    default_validation: str = "quick",
) -> None:
    parser.add_argument("--output", type=_path, required=True)
    parser.add_argument("--staging-dir", type=_path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-rows", type=int, default=default_batch)
    parser.add_argument("--cache-mib", type=int, default=16_384)
    parser.add_argument(
        "--validation-mode",
        choices=("structural", "quick", "full"),
        default=default_validation,
        help=f"Publish-time SQLite validation level (default: {default_validation})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kgqa-harness")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    truth = subparsers.add_parser("build-truth", help="Build an auditable truth SQLite DB from Parquet")
    truth.add_argument("--parquet-dir", type=_path, required=True)
    _add_build_common(truth, default_batch=100_000)
    truth.add_argument("--scan-workers", type=int, default=4)
    truth.add_argument("--progress-every-rows", type=int, default=5_000_000)
    truth.add_argument(
        "--stop-after-shards",
        type=int,
        help="Stop without publishing after N newly committed shards (smoke/resume testing)",
    )

    runtime = subparsers.add_parser("build-runtime", help="Build the single-file runtime index")
    runtime.add_argument("--truth-db", type=_path, required=True)
    _add_build_common(runtime, default_batch=250_000)
    runtime.add_argument("--high-degree-threshold", type=int, default=500)
    runtime.add_argument("--materialize-cvt-literals", action="store_true")

    profile = subparsers.add_parser(
        "profile-source",
        help="Profile raw Parquet retention before building compact databases",
    )
    profile.add_argument("--parquet-dir", type=_path, required=True)
    profile.add_argument("--output", type=_path, required=True)
    profile.add_argument("--dataset", type=_path, action="append", default=[])
    profile.add_argument("--sample-shards", type=int)
    profile.add_argument("--batch-rows", type=int, default=500_000)
    profile.add_argument("--scan-workers", type=int, default=4)

    compact_truth = subparsers.add_parser(
        "build-compact-truth",
        help="Build integer-encoded, benchmark-audited compact Freebase truth DB",
    )
    compact_truth.add_argument("--parquet-dir", type=_path, required=True)
    _add_build_common(compact_truth, default_batch=500_000, default_validation="structural")
    compact_truth.add_argument("--scan-workers", type=int, default=4)
    compact_truth.add_argument("--progress-every-rows", type=int, default=5_000_000)
    compact_truth.add_argument("--stop-after-shards", type=int)

    compact_runtime = subparsers.add_parser(
        "build-compact-runtime",
        help="Build a small accelerator sidecar referencing compact truth",
    )
    compact_runtime.add_argument("--truth-db", type=_path, required=True)
    _add_build_common(compact_runtime, default_batch=250_000, default_validation="structural")
    compact_runtime.add_argument(
        "--no-materialize-cvt-literals",
        action="store_true",
        help="Skip one-hop CVT literal acceleration",
    )

    literal_index = subparsers.add_parser(
        "build-literal-index",
        help="Add resumable value-first numeric/date indexes to a compact runtime",
    )
    literal_index.add_argument("--runtime-db", type=_path, required=True)
    literal_index.add_argument("--staging-dir", type=_path, required=True)
    literal_index.add_argument("--batch-rows", type=int, default=1_000_000)
    literal_index.add_argument("--cache-mib", type=int, default=8_192)

    repair_cvt = subparsers.add_parser(
        "repair-cvt",
        help="Infer mediator types/CVT nodes from a completed compact truth DB",
    )
    repair_cvt.add_argument("--truth-db", type=_path, required=True)
    repair_cvt.add_argument("--staging-dir", type=_path, required=True)
    repair_cvt.add_argument("--resume", action="store_true")
    repair_cvt.add_argument("--apply", action="store_true")
    repair_cvt.add_argument("--batch-nodes", type=int, default=1_000_000)
    repair_cvt.add_argument("--cache-mib", type=int, default=8_192)
    repair_cvt.add_argument("--min-type-members", type=int, default=5)
    repair_cvt.add_argument("--min-candidate-ratio", type=float, default=0.95)
    repair_cvt.add_argument("--report", type=_path)

    inspect = subparsers.add_parser("inspect-db", help="Inspect schema and build metadata")
    inspect.add_argument("--db", type=_path, required=True)
    inspect.add_argument("--exact-counts", action="store_true")

    validate = subparsers.add_parser("validate-index", help="Validate a truth DB or runtime index")
    validate.add_argument("--db", type=_path, required=True)
    validate.add_argument("--quick", action="store_true")
    validate.add_argument("--representative", action="store_true")

    audit = subparsers.add_parser("audit-formal-queries", help="Audit formal-query entity/relation coverage")
    audit.add_argument("--db", type=_path, required=True)
    audit.add_argument("--dataset", type=_path, action="append", required=True)
    audit.add_argument("--output", type=_path)

    benchmark = subparsers.add_parser("benchmark-index", help="Measure runtime lookup latency")
    benchmark.add_argument("--db", type=_path, required=True)
    benchmark.add_argument("--samples", type=int, default=100)
    benchmark.add_argument("--limit", type=int, default=100)
    benchmark.add_argument("--output", type=_path)

    prepare = subparsers.add_parser(
        "prepare-datasets", help="Create a hash-verified, split-safe dataset manifest"
    )
    prepare.add_argument("--output", type=_path, required=True)
    prepare.add_argument("--report", type=_path, required=True)

    compile_formal = subparsers.add_parser(
        "compile-formal", help="Compile dataset-native gold queries into QueryGraph and ToolPlan"
    )
    compile_formal.add_argument("--manifest", type=_path, required=True)
    compile_formal.add_argument("--dataset", choices=("cwq", "webqsp", "grailqa"), required=True)
    compile_formal.add_argument("--split", required=True)
    compile_formal.add_argument("--output", type=_path, required=True)
    compile_formal.add_argument("--limit", type=int)
    compile_formal.add_argument("--progress-every", type=int, default=100)

    execute_formal = subparsers.add_parser(
        "execute-formal", help="Execute compiled ToolPlans against the compact Freebase store"
    )
    execute_formal.add_argument("--runtime-db", type=_path, required=True)
    execute_formal.add_argument("--plans", type=_path, required=True)
    execute_formal.add_argument("--output", type=_path, required=True)
    execute_formal.add_argument("--report", type=_path, required=True)
    execute_formal.add_argument("--resume", action="store_true")
    execute_formal.add_argument("--limit", type=int)
    execute_formal.add_argument(
        "--stratify-operators",
        action="store_true",
        help="Round-robin plans across operator signatures before applying --limit",
    )
    execute_formal.add_argument("--timeout-ms", type=int, default=30_000)
    execute_formal.add_argument("--progress-every", type=int, default=10)
    execute_formal.add_argument(
        "--reuse-success-from",
        type=_path,
        action="append",
        default=[],
        help=(
            "Reuse an earlier successful execution only when dataset, split, sample ID, "
            "compiled ToolPlan fingerprint, and gold-answer fingerprint are identical"
        ),
    )
    execute_formal.add_argument(
        "--invalidate-relations-from",
        type=_path,
        action="append",
        default=[],
        help=(
            "JSON delta containing additions/removals; cached plans touching changed "
            "relations are executed again"
        ),
    )

    summarize = subparsers.add_parser(
        "summarize-formal", help="Aggregate plan-level and question-level execution coverage"
    )
    summarize.add_argument("--execution", type=_path, action="append", required=True)
    summarize.add_argument("--output", type=_path, required=True)

    snapshot_audit = subparsers.add_parser(
        "audit-snapshot-drift",
        help="Compare benchmark gold and local formal execution against QLever",
    )
    snapshot_audit.add_argument("--manifest", type=_path, required=True)
    snapshot_audit.add_argument("--execution", type=_path, action="append", required=True)
    snapshot_audit.add_argument("--output", type=_path, required=True)
    snapshot_audit.add_argument("--report", type=_path, required=True)
    snapshot_audit.add_argument("--endpoint", default="https://qlever.dev/api/freebase")
    snapshot_audit.add_argument("--timeout-seconds", type=int, default=120)
    snapshot_audit.add_argument("--retries", type=int, default=5)
    snapshot_audit.add_argument("--resume", action="store_true")
    snapshot_audit.add_argument("--progress-every", type=int, default=10)
    snapshot_audit.add_argument(
        "--reuse-success-from",
        type=_path,
        action="append",
        default=[],
        help="Reuse prior successful QLever audits when query, gold, and local answers are identical",
    )

    dataset_coverage = subparsers.add_parser(
        "audit-dataset-coverage",
        help="Audit manifest topic entities and relations against the compact Freebase store",
    )
    dataset_coverage.add_argument("--runtime-db", type=_path, required=True)
    dataset_coverage.add_argument("--manifest", type=_path, required=True)
    dataset_coverage.add_argument("--output", type=_path, required=True)

    qlever_patch = subparsers.add_parser(
        "patch-qlever-coverage",
        help="Fetch audited gaps from QLever and transactionally patch compact truth",
    )
    qlever_patch.add_argument("--coverage-report", type=_path, required=True)
    qlever_patch.add_argument("--truth-db", type=_path, required=True)
    qlever_patch.add_argument("--runtime-db", type=_path)
    qlever_patch.add_argument("--staging-dir", type=_path, required=True)
    qlever_patch.add_argument("--endpoint", default="https://qlever.dev/api/freebase")
    qlever_patch.add_argument("--timeout-seconds", type=int, default=120)
    qlever_patch.add_argument("--max-relation-rows", type=int, default=100_000)
    qlever_patch.add_argument(
        "--reuse-fetched",
        type=_path,
        help="Reuse a reviewed fetched_patch.json from a previous dry run",
    )
    qlever_patch.add_argument("--apply", action="store_true")

    snapshot_sync = subparsers.add_parser(
        "sync-qlever-snapshot",
        help="Synchronize audited answer divergences against QLever proof facts",
    )
    snapshot_sync.add_argument("--audit", type=_path, required=True)
    snapshot_sync.add_argument("--execution", type=_path, action="append", required=True)
    snapshot_sync.add_argument("--truth-db", type=_path, required=True)
    snapshot_sync.add_argument("--runtime-db", type=_path, required=True)
    snapshot_sync.add_argument("--staging-dir", type=_path, required=True)
    snapshot_sync.add_argument("--endpoint", default="https://qlever.dev/api/freebase")
    snapshot_sync.add_argument("--timeout-seconds", type=int, default=120)
    snapshot_sync.add_argument("--retries", type=int, default=5)
    snapshot_sync.add_argument("--max-proof-rows", type=int, default=20_000)
    snapshot_sync.add_argument("--progress-every", type=int, default=10)
    snapshot_sync.add_argument("--limit", type=int)
    snapshot_sync.add_argument(
        "--reuse-fetched", type=_path,
        help="Apply a previously reviewed fetched_snapshot.json without network access",
    )
    snapshot_sync.add_argument("--apply", action="store_true")

    trusted_memory = subparsers.add_parser(
        "build-trusted-memory",
        help="Build execution-verified train memory and a SQLite FTS5 index",
    )
    trusted_memory.add_argument("--manifest", type=_path, required=True)
    trusted_memory.add_argument("--runtime-db", type=_path, required=True)
    trusted_memory.add_argument("--execution", type=_path, action="append", required=True)
    trusted_memory.add_argument("--output-dir", type=_path, required=True)
    trusted_memory.add_argument("--progress-every", type=int, default=1000)
    trusted_memory.add_argument(
        "--expected-episode-count",
        type=int,
        help="Fail without publishing if the trusted count differs",
    )

    retrieve_memory = subparsers.add_parser(
        "retrieve-memory", help="Inspect BM25 plus structural executable-memory retrieval"
    )
    retrieve_memory.add_argument("--memory-db", type=_path, required=True)
    retrieve_memory.add_argument("--question", required=True)
    retrieve_memory.add_argument("--pattern", default="")
    retrieve_memory.add_argument("--operator", action="append", default=[])
    retrieve_memory.add_argument("--topic-type", action="append", default=[])
    retrieve_memory.add_argument("--observed-relation", action="append", default=[])
    retrieve_memory.add_argument("--dataset", action="append", default=[])
    retrieve_memory.add_argument("--exclude-parent", action="append", default=[])
    retrieve_memory.add_argument("--top-k", type=int, default=5)
    retrieve_memory.add_argument("--candidate-pool", type=int, default=200)
    retrieve_memory.add_argument("--max-per-parent", type=int, default=1)
    retrieve_memory.add_argument("--bm25-only", action="store_true")
    retrieve_memory.add_argument(
        "--predict-structure",
        action="store_true",
        help="Infer pattern/operators from question text instead of requiring manual hints",
    )

    evaluate_memory = subparsers.add_parser(
        "evaluate-memory-retrieval",
        help="Compare BM25-only and hybrid retrieval against formal-query structure",
    )
    evaluate_memory.add_argument("--memory-db", type=_path, required=True)
    evaluate_memory.add_argument("--query-execution", type=_path, action="append", required=True)
    evaluate_memory.add_argument("--output", type=_path, required=True)
    evaluate_memory.add_argument("--top-k", type=int, action="append", default=[])
    evaluate_memory.add_argument("--candidate-pool", type=int, default=200)
    evaluate_memory.add_argument("--limit", type=int)
    evaluate_memory.add_argument("--progress-every", type=int, default=100)
    evaluate_memory.add_argument("--dataset", action="append", default=[])
    evaluate_memory.add_argument(
        "--structural-hints",
        choices=("predicted", "oracle", "both"),
        default="predicted",
        help="Predicted is the end-to-end default; oracle is an explicit upper bound",
    )

    observe_options = subparsers.add_parser(
        "observe-relation-options",
        help="Aggregate executable direct and one-CVT relation paths for an entity set",
    )
    observe_options.add_argument("--runtime-db", type=_path, required=True)
    observe_options.add_argument("--entity", action="append", required=True)
    observe_options.add_argument(
        "--direct-only",
        action="store_true",
        help="Observe one-hop options only; use before selecting a CVT relation",
    )
    observe_options.add_argument(
        "--cvt-relation",
        help="Observe only the two-hop fields of this selected CVT relation",
    )
    observe_options.add_argument(
        "--cvt-direction", choices=("forward", "reverse"), default="forward"
    )

    ground_slot = subparsers.add_parser(
        "ground-relation-slot",
        help="Rank live relation options for one predicted relation slot",
    )
    ground_slot.add_argument("--runtime-db", type=_path, required=True)
    ground_slot.add_argument("--memory-db", type=_path, required=True)
    ground_slot.add_argument("--question", required=True)
    ground_slot.add_argument("--entity", action="append", required=True)
    ground_slot.add_argument(
        "--role",
        choices=("set_relation", "constraint_relation", "attribute_relation", "projection_relation"),
        required=True,
    )
    ground_slot.add_argument("--phrase", default="")
    ground_slot.add_argument("--operator", default="")
    ground_slot.add_argument("--value", default="")
    ground_slot.add_argument("--value-type", default="")
    ground_slot.add_argument("--target-type", default="")
    ground_slot.add_argument("--top-k", type=int, default=10)
    ground_slot.add_argument("--candidate-pool", type=int, default=200)

    evaluate_grounding = subparsers.add_parser(
        "evaluate-relation-grounding",
        help="Evaluate predicted sketch plus live relation grounding on formal executions",
    )
    evaluate_grounding.add_argument("--runtime-db", type=_path, required=True)
    evaluate_grounding.add_argument("--memory-db", type=_path, required=True)
    evaluate_grounding.add_argument("--query-execution", type=_path, action="append", required=True)
    evaluate_grounding.add_argument("--output", type=_path, required=True)
    evaluate_grounding.add_argument("--top-k", type=int, action="append", default=[])
    evaluate_grounding.add_argument("--candidate-pool", type=int, default=200)
    evaluate_grounding.add_argument("--memory-top-k", type=int, default=20)
    evaluate_grounding.add_argument("--dataset", action="append", default=[])
    evaluate_grounding.add_argument("--limit", type=int)
    evaluate_grounding.add_argument("--progress-every", type=int, default=25)

    policy_memory = subparsers.add_parser(
        "build-policy-memory",
        help="Build relation-free plan memory and teacher-forced step policy memory",
    )
    policy_memory.add_argument("--trusted-memory", type=_path, required=True)
    policy_memory.add_argument("--runtime-db", type=_path, required=True)
    policy_memory.add_argument("--execution", type=_path, action="append", required=True)
    policy_memory.add_argument("--output-dir", type=_path, required=True)
    policy_memory.add_argument("--resume", action="store_true")
    policy_memory.add_argument("--progress-every", type=int, default=1000)
    policy_memory.add_argument("--timeout-ms", type=int, default=30_000)
    policy_memory.add_argument("--observation-cache-size", type=int, default=20_000)
    policy_memory.add_argument("--live-observation-max-sources", type=int, default=10_000)

    repair_policy_options = subparsers.add_parser(
        "repair-policy-memory-options",
        help="Repair missing policy relation options through type-compatible schema expansion",
    )
    repair_policy_options.add_argument("--policy-memory", type=_path, required=True)
    repair_policy_options.add_argument("--runtime-db", type=_path, required=True)
    repair_policy_options.add_argument(
        "--apply",
        action="store_true",
        help="Apply the repair in place; without this flag only report recoverability",
    )
    repair_policy_options.add_argument("--progress-every", type=int, default=100)

    evaluate_sketch = subparsers.add_parser(
        "evaluate-operation-sketch",
        help="Evaluate question-only relation-free operation sketches",
    )
    evaluate_sketch.add_argument("--manifest", type=_path, required=True)
    evaluate_sketch.add_argument("--policy-memory", type=_path, required=True)
    evaluate_sketch.add_argument("--query-execution", type=_path, action="append", required=True)
    evaluate_sketch.add_argument("--output", type=_path, required=True)
    evaluate_sketch.add_argument("--top-k", type=int, action="append", default=[])
    evaluate_sketch.add_argument("--candidate-pool", type=int, default=200)
    evaluate_sketch.add_argument("--dataset", action="append", default=[])
    evaluate_sketch.add_argument("--limit", type=int)
    evaluate_sketch.add_argument("--progress-every", type=int, default=100)

    evaluate_action = subparsers.add_parser(
        "evaluate-joint-action",
        help="Evaluate predicted operation plus relation under teacher-forced source states",
    )
    evaluate_action.add_argument("--manifest", type=_path, required=True)
    evaluate_action.add_argument("--runtime-db", type=_path, required=True)
    evaluate_action.add_argument("--policy-memory", type=_path, required=True)
    evaluate_action.add_argument("--query-execution", type=_path, action="append", required=True)
    evaluate_action.add_argument("--output", type=_path, required=True)
    evaluate_action.add_argument("--top-k", type=int, action="append", default=[])
    evaluate_action.add_argument("--candidate-pool", type=int, default=200)
    evaluate_action.add_argument("--plan-top-k", type=int, default=5)
    evaluate_action.add_argument("--step-memory-top-k", type=int, default=50)
    evaluate_action.add_argument("--dataset", action="append", default=[])
    evaluate_action.add_argument("--limit", type=int)
    evaluate_action.add_argument("--progress-every", type=int, default=25)

    export_ranking = subparsers.add_parser(
        "export-action-ranking-data",
        help="Export complete joint-action groups and sampled LambdaRank training data",
    )
    export_ranking.add_argument("--manifest", type=_path, required=True)
    export_ranking.add_argument("--policy-memory", type=_path, required=True)
    export_ranking.add_argument("--execution", type=_path, action="append", required=True)
    export_ranking.add_argument(
        "--validation-execution", type=_path, action="append", default=[]
    )
    export_ranking.add_argument("--output-dir", type=_path, required=True)
    export_ranking.add_argument("--plan-top-k", type=int, default=5)
    export_ranking.add_argument("--candidate-pool", type=int, default=200)
    export_ranking.add_argument("--step-memory-top-k", type=int, default=64)
    export_ranking.add_argument("--max-ordinary-negatives", type=int, default=256)
    export_ranking.add_argument("--seed", type=int, default=17)
    export_ranking.add_argument("--progress-every", type=int, default=1000)
    export_ranking.add_argument("--limit", type=int)

    export_validation = subparsers.add_parser(
        "export-action-ranking-validation",
        help="Rebuild validation ranking data without replaying train groups",
    )
    export_validation.add_argument("--manifest", type=_path, required=True)
    export_validation.add_argument("--policy-memory", type=_path, required=True)
    export_validation.add_argument(
        "--validation-execution", type=_path, action="append", required=True
    )
    export_validation.add_argument("--output-dir", type=_path, required=True)
    export_validation.add_argument("--plan-top-k", type=int, default=5)
    export_validation.add_argument("--candidate-pool", type=int, default=200)
    export_validation.add_argument("--step-memory-top-k", type=int, default=64)
    export_validation.add_argument("--seed", type=int, default=17)
    export_validation.add_argument("--progress-every", type=int, default=1000)
    export_validation.add_argument("--limit", type=int)

    train_ranker = subparsers.add_parser(
        "train-action-ranker", help="Train global and dataset-residual LambdaRank models"
    )
    train_ranker.add_argument("--ranking-data", type=_path, required=True)
    train_ranker.add_argument("--validation-ranking-data", type=_path)
    train_ranker.add_argument("--output-dir", type=_path, required=True)
    train_ranker.add_argument(
        "--scope", choices=("global", "global-and-domain"), default="global-and-domain"
    )
    train_ranker.add_argument("--oof-folds", type=int, default=5)
    train_ranker.add_argument("--num-threads", type=int, default=8)
    train_ranker.add_argument("--seed", type=int, default=17)

    evaluate_ranker = subparsers.add_parser(
        "evaluate-action-ranker",
        help="Evaluate heuristic, memory, global, domain, and residual action ranking",
    )
    evaluate_ranker.add_argument("--manifest", type=_path, required=True)
    evaluate_ranker.add_argument("--runtime-db", type=_path, required=True)
    evaluate_ranker.add_argument("--policy-memory", type=_path, required=True)
    evaluate_ranker.add_argument("--ranker-dir", type=_path, required=True)
    evaluate_ranker.add_argument(
        "--query-execution", type=_path, action="append", required=True
    )
    evaluate_ranker.add_argument("--output", type=_path, required=True)
    evaluate_ranker.add_argument("--top-k", type=int, action="append", default=[])
    evaluate_ranker.add_argument("--plan-top-k", type=int, default=5)
    evaluate_ranker.add_argument("--candidate-pool", type=int, default=200)
    evaluate_ranker.add_argument("--step-memory-top-k", type=int, default=64)
    evaluate_ranker.add_argument("--bootstrap-samples", type=int, default=1000)
    evaluate_ranker.add_argument("--seed", type=int, default=17)
    evaluate_ranker.add_argument("--progress-every", type=int, default=25)
    evaluate_ranker.add_argument("--limit", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        if args.command == "build-truth":
            path = build_truth_database(
                TruthBuildOptions(
                    parquet_dir=args.parquet_dir,
                    output=args.output,
                    staging_dir=args.staging_dir,
                    resume=args.resume,
                    batch_rows=args.batch_rows,
                    cache_mib=args.cache_mib,
                    scan_workers=args.scan_workers,
                    progress_every_rows=args.progress_every_rows,
                    stop_after_shards=args.stop_after_shards,
                    validation_mode=args.validation_mode,
                )
            )
            result: object = {"path": str(path)}
        elif args.command == "build-runtime":
            path = build_runtime_index(
                RuntimeBuildOptions(
                    truth_db=args.truth_db,
                    output=args.output,
                    staging_dir=args.staging_dir,
                    resume=args.resume,
                    batch_rows=args.batch_rows,
                    cache_mib=args.cache_mib,
                    high_degree_threshold=args.high_degree_threshold,
                    materialize_cvt_literals=args.materialize_cvt_literals,
                    validation_mode=args.validation_mode,
                )
            )
            result = {"path": str(path)}
        elif args.command == "profile-source":
            profile_report = profile_freebase_source(
                SourceProfileOptions(
                    parquet_dir=args.parquet_dir,
                    output=args.output,
                    datasets=tuple(args.dataset),
                    sample_shards=args.sample_shards,
                    batch_rows=args.batch_rows,
                    scan_workers=args.scan_workers,
                )
            )
            result = {
                "output": str(args.output.resolve()),
                "source": profile_report["source"],
                "totals": profile_report["totals"],
                "estimated_full": profile_report["estimated_full"],
                "retention": profile_report["retention"],
                "formal_query_audit": profile_report["formal_query_audit"],
                "elapsed_seconds": profile_report["elapsed_seconds"],
            }
        elif args.command == "build-compact-truth":
            path = build_compact_truth_database(
                CompactTruthBuildOptions(
                    parquet_dir=args.parquet_dir,
                    output=args.output,
                    staging_dir=args.staging_dir,
                    resume=args.resume,
                    batch_rows=args.batch_rows,
                    cache_mib=args.cache_mib,
                    scan_workers=args.scan_workers,
                    progress_every_rows=args.progress_every_rows,
                    stop_after_shards=args.stop_after_shards,
                    validation_mode=args.validation_mode,
                )
            )
            result = {"path": str(path)}
        elif args.command == "build-compact-runtime":
            path = build_compact_runtime_index(
                CompactRuntimeBuildOptions(
                    truth_db=args.truth_db,
                    output=args.output,
                    staging_dir=args.staging_dir,
                    resume=args.resume,
                    batch_rows=args.batch_rows,
                    cache_mib=args.cache_mib,
                    materialize_cvt_literals=not args.no_materialize_cvt_literals,
                    validation_mode=args.validation_mode,
                )
            )
            result = {"path": str(path)}
        elif args.command == "build-literal-index":
            path = build_compact_literal_indexes(
                CompactLiteralIndexOptions(
                    runtime_db=args.runtime_db,
                    staging_dir=args.staging_dir,
                    batch_rows=args.batch_rows,
                    cache_mib=args.cache_mib,
                )
            )
            result = {"path": str(path)}
        elif args.command == "repair-cvt":
            result = repair_cvt_metadata(
                CVTRepairOptions(
                    truth_db=args.truth_db,
                    staging_dir=args.staging_dir,
                    resume=args.resume,
                    apply=args.apply,
                    batch_nodes=args.batch_nodes,
                    cache_mib=args.cache_mib,
                    min_type_members=args.min_type_members,
                    min_candidate_ratio=args.min_candidate_ratio,
                    report=args.report,
                )
            )
        elif args.command == "inspect-db":
            result = inspect_database(args.db, exact_counts=args.exact_counts)
        elif args.command == "validate-index":
            result = validate_database(
                args.db, quick=args.quick, representative=args.representative
            )
        elif args.command == "audit-formal-queries":
            result = audit_formal_queries(args.db, args.dataset, output=args.output)
        elif args.command == "benchmark-index":
            result = benchmark_runtime_index(
                args.db, samples=args.samples, limit=args.limit, output=args.output
            )
        elif args.command == "prepare-datasets":
            result = prepare_dataset_manifest(args.output, args.report)
        elif args.command == "compile-formal":
            result = compile_formal_dataset(
                manifest=args.manifest,
                dataset=args.dataset,
                split=args.split,
                output=args.output,
                limit=args.limit,
                progress_every=args.progress_every,
            )
        elif args.command == "execute-formal":
            result = execute_formal_plans(
                runtime_db=args.runtime_db,
                plans=args.plans,
                output=args.output,
                report=args.report,
                resume=args.resume,
                limit=args.limit,
                timeout_ms=args.timeout_ms,
                progress_every=args.progress_every,
                stratify_operators=args.stratify_operators,
                reuse_success_from=tuple(args.reuse_success_from),
                reuse_invalidation_from=tuple(args.invalidate_relations_from),
            )
        elif args.command == "summarize-formal":
            result = summarize_formal_executions(args.execution, args.output)
        elif args.command == "audit-snapshot-drift":
            result = audit_snapshot_drift(
                SnapshotAuditOptions(
                    manifest=args.manifest,
                    executions=tuple(args.execution),
                    output=args.output,
                    report=args.report,
                    endpoint=args.endpoint,
                    timeout_seconds=args.timeout_seconds,
                    retries=args.retries,
                    resume=args.resume,
                    progress_every=args.progress_every,
                    reuse_success_from=tuple(args.reuse_success_from),
                )
            )
        elif args.command == "audit-dataset-coverage":
            report = audit_dataset_manifest_coverage(
                runtime_db=args.runtime_db,
                manifest=args.manifest,
                output=args.output,
            )
            result = {"output": str(args.output.resolve()), "summary": report["summary"]}
        elif args.command == "patch-qlever-coverage":
            patch_result = patch_truth_from_qlever_coverage(
                QLeverCoveragePatchOptions(
                    coverage_report=args.coverage_report,
                    truth_db=args.truth_db,
                    runtime_db=args.runtime_db,
                    staging_dir=args.staging_dir,
                    endpoint=args.endpoint,
                    apply=args.apply,
                    timeout_seconds=args.timeout_seconds,
                    max_relation_rows=args.max_relation_rows,
                    reuse_fetched=args.reuse_fetched,
                )
            )
            result = {
                key: value
                for key, value in patch_result.items()
                if key
                not in {
                    "inserted_node_ids",
                    "inserted_relation_ids",
                    "inserted_entity_edge_ids",
                    "inserted_literal_edge_ids",
                }
            }
            for key in (
                "inserted_node_ids",
                "inserted_relation_ids",
                "inserted_entity_edge_ids",
                "inserted_literal_edge_ids",
            ):
                if key in patch_result:
                    result[f"{key.removesuffix('_ids')}_count"] = len(patch_result[key])
        elif args.command == "sync-qlever-snapshot":
            result = sync_qlever_snapshot(
                QLeverSnapshotSyncOptions(
                    audit=args.audit,
                    executions=tuple(args.execution),
                    truth_db=args.truth_db,
                    runtime_db=args.runtime_db,
                    staging_dir=args.staging_dir,
                    endpoint=args.endpoint,
                    apply=args.apply,
                    timeout_seconds=args.timeout_seconds,
                    retries=args.retries,
                    max_proof_rows=args.max_proof_rows,
                    progress_every=args.progress_every,
                    limit=args.limit,
                    reuse_fetched=args.reuse_fetched,
                )
            )
        elif args.command == "build-trusted-memory":
            result = build_trusted_memory(
                TrustedMemoryBuildOptions(
                    manifest=str(args.manifest),
                    runtime_db=str(args.runtime_db),
                    executions=tuple(str(path) for path in args.execution),
                    output_dir=str(args.output_dir),
                    progress_every=args.progress_every,
                    expected_episode_count=args.expected_episode_count,
                )
            )
        elif args.command == "retrieve-memory":
            sketch = None
            if args.predict_structure:
                coarse_query = MemoryQuery(
                    question=args.question,
                    dataset_filter=tuple(args.dataset),
                    exclude_parent_ids=tuple(args.exclude_parent),
                )
                with MemoryRetriever.open(args.memory_db) as retriever:
                    coarse_for_sketch = retriever.retrieve_coarse(
                        coarse_query,
                        top_k=args.candidate_pool,
                        candidate_pool=args.candidate_pool,
                    )
                sketch = RuleBasedQueryAnalyzer().analyze(
                    args.question, memory_hits=coarse_for_sketch
                )
            predicted_pattern, predicted_operators = sketch.retrieval_hints() if sketch else ("", ())
            query = MemoryQuery(
                question=args.question,
                dataset_filter=tuple(args.dataset),
                pattern_hint=predicted_pattern if sketch else args.pattern,
                operator_hints=predicted_operators if sketch else tuple(args.operator),
                topic_types=tuple(args.topic_type),
                observed_relations=tuple(args.observed_relation),
                exclude_parent_ids=tuple(args.exclude_parent),
            )
            live_grounding_available = bool(query.topic_types or query.observed_relations)
            structural_rerank = not args.bm25_only and (
                not args.predict_structure or live_grounding_available
            )
            with MemoryRetriever.open(args.memory_db) as retriever:
                hits = retriever.retrieve(
                    query,
                    top_k=args.top_k,
                    candidate_pool=args.candidate_pool,
                    max_per_parent=args.max_per_parent,
                    structural_rerank=structural_rerank,
                )
                result = {
                    "memory_db": str(args.memory_db.resolve()),
                    "metadata": retriever.metadata(),
                    "query": asdict(query),
                    "query_sketch": sketch.to_dict() if sketch else None,
                    "structured_rerank_applied": structural_rerank,
                    "structured_rerank_deferred_reason": (
                        "predicted sketch has no live topic type or observed relation grounding"
                        if args.predict_structure and not live_grounding_available and not args.bm25_only
                        else ""
                    ),
                    "hits": [asdict(hit) for hit in hits],
                }
        elif args.command == "evaluate-memory-retrieval":
            result = evaluate_memory_retrieval(
                RetrievalEvaluationOptions(
                    memory_db=str(args.memory_db),
                    queries=tuple(str(path) for path in args.query_execution),
                    output=str(args.output),
                    top_k=tuple(args.top_k or (1, 5, 10)),
                    candidate_pool=args.candidate_pool,
                    limit=args.limit,
                    progress_every=args.progress_every,
                    dataset_filter=tuple(args.dataset),
                    structural_hints=args.structural_hints,
                )
            )
        elif args.command == "build-policy-memory":
            result = build_policy_memory(
                PolicyMemoryBuildOptions(
                    trusted_memory=str(args.trusted_memory),
                    runtime_db=str(args.runtime_db),
                    executions=tuple(str(path) for path in args.execution),
                    output_dir=str(args.output_dir),
                    resume=args.resume,
                    progress_every=args.progress_every,
                    timeout_ms=args.timeout_ms,
                    observation_cache_size=args.observation_cache_size,
                    live_observation_max_sources=args.live_observation_max_sources,
                )
            )
        elif args.command == "repair-policy-memory-options":
            result = repair_policy_memory_options(
                PolicyOptionRepairOptions(
                    policy_memory=str(args.policy_memory),
                    runtime_db=str(args.runtime_db),
                    apply=args.apply,
                    progress_every=args.progress_every,
                )
            )
        elif args.command == "evaluate-operation-sketch":
            result = evaluate_operation_sketch(
                OperationSketchEvaluationOptions(
                    manifest=str(args.manifest),
                    policy_memory=str(args.policy_memory),
                    queries=tuple(str(path) for path in args.query_execution),
                    output=str(args.output),
                    top_k=tuple(args.top_k or (1, 5, 10)),
                    candidate_pool=args.candidate_pool,
                    limit=args.limit,
                    progress_every=args.progress_every,
                    dataset_filter=tuple(args.dataset),
                )
            )
        elif args.command == "evaluate-joint-action":
            result = evaluate_joint_action(
                JointActionEvaluationOptions(
                    manifest=str(args.manifest),
                    runtime_db=str(args.runtime_db),
                    policy_memory=str(args.policy_memory),
                    queries=tuple(str(path) for path in args.query_execution),
                    output=str(args.output),
                    top_k=tuple(args.top_k or (1, 5, 10)),
                    candidate_pool=args.candidate_pool,
                    plan_top_k=args.plan_top_k,
                    step_memory_top_k=args.step_memory_top_k,
                    limit=args.limit,
                    progress_every=args.progress_every,
                    dataset_filter=tuple(args.dataset),
                )
            )
        elif args.command == "export-action-ranking-data":
            result = export_action_ranking_data(
                RankingExportOptions(
                    manifest=str(args.manifest),
                    policy_memory=str(args.policy_memory),
                    executions=tuple(str(path) for path in args.execution),
                    validation_executions=tuple(
                        str(path) for path in args.validation_execution
                    ),
                    output_dir=str(args.output_dir),
                    plan_top_k=args.plan_top_k,
                    candidate_pool=args.candidate_pool,
                    step_memory_top_k=args.step_memory_top_k,
                    max_ordinary_negatives=args.max_ordinary_negatives,
                    seed=args.seed,
                    progress_every=args.progress_every,
                    limit=args.limit,
                )
            )
        elif args.command == "export-action-ranking-validation":
            result = export_action_ranking_validation(
                RankingValidationExportOptions(
                    manifest=str(args.manifest),
                    policy_memory=str(args.policy_memory),
                    validation_executions=tuple(
                        str(item) for item in args.validation_execution
                    ),
                    output_dir=str(args.output_dir),
                    plan_top_k=args.plan_top_k,
                    candidate_pool=args.candidate_pool,
                    step_memory_top_k=args.step_memory_top_k,
                    seed=args.seed,
                    progress_every=args.progress_every,
                    limit=args.limit,
                )
            )
        elif args.command == "train-action-ranker":
            result = train_action_ranker(
                RankerTrainingOptions(
                    ranking_data=str(args.ranking_data),
                    validation_ranking_data=(
                        str(args.validation_ranking_data)
                        if args.validation_ranking_data
                        else ""
                    ),
                    output_dir=str(args.output_dir),
                    scope=args.scope,
                    oof_folds=args.oof_folds,
                    num_threads=args.num_threads,
                    seed=args.seed,
                )
            )
        elif args.command == "evaluate-action-ranker":
            result = evaluate_action_ranker(
                RankerEvaluationOptions(
                    manifest=str(args.manifest),
                    runtime_db=str(args.runtime_db),
                    policy_memory=str(args.policy_memory),
                    ranker_dir=str(args.ranker_dir),
                    queries=tuple(str(path) for path in args.query_execution),
                    output=str(args.output),
                    top_k=tuple(args.top_k or (1, 5, 10)),
                    plan_top_k=args.plan_top_k,
                    candidate_pool=args.candidate_pool,
                    step_memory_top_k=args.step_memory_top_k,
                    bootstrap_samples=args.bootstrap_samples,
                    seed=args.seed,
                    progress_every=args.progress_every,
                    limit=args.limit,
                )
            )
        elif args.command == "observe-relation-options":
            with CompactFreebaseStore(args.runtime_db) as store:
                observation = (
                    store.observe_cvt_relation_options(
                        args.entity, args.cvt_relation, args.cvt_direction
                    )
                    if args.cvt_relation
                    else store.observe_relation_options(
                        args.entity, include_cvt_paths=not args.direct_only
                    )
                )
            result = asdict(observation)
        elif args.command == "ground-relation-slot":
            with CompactFreebaseStore(args.runtime_db) as store:
                observation = store.observe_relation_options(args.entity)
                topic_types = tuple(
                    sorted(
                        {
                            str(row["type_id"])
                            for row in store.get_entity_types(args.entity).binding_rows
                        }
                    )
                )
            with MemoryRetriever.open(args.memory_db) as retriever:
                coarse = retriever.retrieve_coarse(
                    MemoryQuery(question=args.question),
                    top_k=args.candidate_pool,
                    candidate_pool=args.candidate_pool,
                    max_per_parent=0,
                )
                sketch = RuleBasedQueryAnalyzer().analyze(args.question, memory_hits=coarse)
                pattern, operators = sketch.retrieval_hints()
                options = tuple(RelationOption.from_dict(row) for row in observation.binding_rows)
                observed_relations = tuple(
                    sorted({relation for option in options for relation in option.relation_path})
                )
                memories = retriever.rerank_structured(
                    MemoryQuery(
                        question=args.question,
                        pattern_hint=pattern,
                        operator_hints=operators,
                        topic_types=topic_types,
                        observed_relations=observed_relations,
                    ),
                    coarse,
                    top_k=20,
                    structural_candidate_pool=args.candidate_pool,
                    allow_structural_backfill=False,
                )
            slot = RelationSlot(
                slot_id="cli_slot",
                role=args.role,
                phrase=args.phrase or args.question,
                operator=args.operator,
                value=args.value,
                value_type=args.value_type,
                target_type=args.target_type,
            )
            grounding = SlotRelationGrounder().ground(
                slot, options, memory_hits=memories, top_k=args.top_k
            )
            result = {
                "query_sketch": sketch.to_dict(),
                "observation": {
                    "input_count": observation.input_count,
                    "option_count": observation.output_count,
                    "elapsed_ms": observation.elapsed_ms,
                },
                "grounding": grounding.to_dict(),
            }
        elif args.command == "evaluate-relation-grounding":
            result = evaluate_relation_grounding(
                GroundingEvaluationOptions(
                    runtime_db=str(args.runtime_db),
                    memory_db=str(args.memory_db),
                    queries=tuple(str(path) for path in args.query_execution),
                    output=str(args.output),
                    top_k=tuple(args.top_k or (1, 5, 10)),
                    candidate_pool=args.candidate_pool,
                    memory_top_k=args.memory_top_k,
                    limit=args.limit,
                    progress_every=args.progress_every,
                    dataset_filter=tuple(args.dataset),
                )
            )
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("Interrupted; committed progress is safe for --resume")
        return 130
    except Exception:
        logging.getLogger(__name__).exception("Command failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
    evaluate_action_ranker,
