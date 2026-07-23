from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any

from ..executor import ToolPlanExecutor
from ..memory import MemoryQuery, MemoryRetriever
from ..memory.builder import _iter_jsonl
from ..models import ToolCall, ToolPlan
from ..store import CompactFreebaseStore
from .analyzer import RuleBasedQueryAnalyzer
from .grounding import SlotRelationGrounder
from .models import RelationOption, RelationSlot
from .policy import (
    cardinality_bucket,
    is_metadata_projection_call,
    relation_path_for_call,
    slot_role_for_call,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroundingEvaluationOptions:
    runtime_db: str
    memory_db: str
    queries: tuple[str, ...]
    output: str
    top_k: tuple[int, ...] = (1, 5, 10)
    candidate_pool: int = 200
    memory_top_k: int = 20
    limit: int | None = None
    progress_every: int = 25
    dataset_filter: tuple[str, ...] = ()


def _slot_for_call(
    plan: ToolPlan,
    call: ToolCall,
    question: str,
    sketch_slots: tuple[RelationSlot, ...],
) -> RelationSlot:
    role = slot_role_for_call(plan, call)
    template = next((slot for slot in sketch_slots if slot.role == role), None)
    if template is not None:
        return RelationSlot(
            slot_id=f"{template.slot_id}:{call.call_id}",
            role=template.role,
            phrase=template.phrase,
            source=template.source,
            target=template.target,
            operator=call.operator or template.operator,
            value=call.value or template.value,
            value_type=call.value_type or template.value_type,
            target_type=template.target_type,
            depends_on=template.depends_on,
            direction=template.direction,
        )
    return RelationSlot(
        slot_id=f"relation:{call.call_id}",
        role=role,
        phrase=question,
        operator=call.operator,
        value=call.value,
        value_type=call.value_type,
    )


def _source_ids(call: ToolCall, slots: dict[str, list[dict[str, Any]]]) -> list[str]:
    if not call.inputs:
        return []
    source_variable = str(call.arguments.get("source_variable") or "")
    rows = slots.get(call.inputs[0], [])
    values: list[str] = []
    for row in rows:
        if source_variable and row.get(source_variable):
            values.append(str(row[source_variable]))
            continue
        for key, value in row.items():
            if str(key).startswith("_") or not value:
                continue
            values.append(str(value))
    return list(dict.fromkeys(values))


def _gold_signature(call: ToolCall) -> tuple[tuple[str, ...], tuple[str, ...]]:
    relations = relation_path_for_call(call)
    directions = tuple(call.directions) or tuple("forward" for _ in relations)
    return relations, directions


def _candidate_rank(
    relation_path: tuple[str, ...],
    directions: tuple[str, ...],
    candidates: list[dict[str, Any]],
) -> int:
    for rank, candidate in enumerate(candidates, 1):
        option = candidate["option"]
        if tuple(option["relation_path"]) == relation_path and tuple(option["directions"]) == directions:
            return rank
    return 0


def _quantiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(values)

    def select(percentile: float) -> float:
        index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * percentile + 0.5)))
        return float(ordered[index])

    return {"p50": select(0.50), "p95": select(0.95), "p99": select(0.99)}


def _stratum_report(
    values: dict[str, Counter[str]], top_ks: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for key, counts in sorted(values.items()):
        slots = int(counts["slots"])
        report[key] = {
            "slots": slots,
            "live_coverage": counts["live"] / slots if slots else 0.0,
            "executable_coverage": counts["executable"] / slots if slots else 0.0,
            "recall": {
                str(k): counts[f"hit@{k}"] / slots if slots else 0.0 for k in top_ks
            },
        }
    return report


def _anchor_view(store: CompactFreebaseStore, plan: ToolPlan) -> tuple[dict[str, Any], ...]:
    mids = list(
        dict.fromkeys(
            str(call.arguments.get("value"))
            for call in plan.calls
            if call.tool == "seed_entity" and call.arguments.get("value")
        )
    )
    labels = store.labels(mids)
    types: dict[str, list[str]] = {mid: [] for mid in mids}
    for row in store.get_entity_types(mids).binding_rows:
        types.setdefault(str(row["source_id"]), []).append(str(row["type_id"]))
    return tuple(
        {"mid": mid, "name": labels.get(mid, mid), "types": sorted(types.get(mid, []))}
        for mid in mids
    )


def evaluate_relation_grounding(options: GroundingEvaluationOptions) -> dict[str, Any]:
    runtime_db = Path(options.runtime_db).expanduser().resolve()
    memory_db = Path(options.memory_db).expanduser().resolve()
    query_paths = tuple(Path(value).expanduser().resolve() for value in options.queries)
    output = Path(options.output).expanduser().resolve()
    for path in (runtime_db, memory_db, *query_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    top_ks = tuple(sorted({int(value) for value in options.top_k if int(value) > 0}))
    if not top_ks:
        raise ValueError("at least one positive top-k value is required")
    maximum_k = max(top_ks)
    totals: Counter[str] = Counter()
    strata: dict[str, dict[str, Counter[str]]] = {
        "tool": defaultdict(Counter),
        "slot_role": defaultdict(Counter),
        "cvt": defaultdict(Counter),
        "source_cardinality": defaultdict(Counter),
        "relation_prefix": defaultdict(Counter),
    }
    source_cardinalities: list[int] = []
    option_cardinalities: list[int] = []
    failure_examples: list[dict[str, Any]] = []
    started = time.perf_counter()
    analyzer = RuleBasedQueryAnalyzer()
    grounder = SlotRelationGrounder()
    with CompactFreebaseStore(runtime_db) as store, MemoryRetriever.open(memory_db) as retriever:
        executor = ToolPlanExecutor(store)
        for query_path in query_paths:
            for _, row in _iter_jsonl(query_path):
                if options.limit is not None and totals["questions"] >= options.limit:
                    break
                plan_value = row.get("tool_plan")
                if not isinstance(plan_value, dict) or not plan_value.get("calls"):
                    totals["skipped_missing_plan"] += 1
                    continue
                plan = ToolPlan.from_dict(plan_value)
                question = str(row.get("question") or plan.question)
                parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
                common = {
                    "question": question,
                    "dataset_filter": options.dataset_filter,
                    "exclude_parent_ids": (parent_id,) if plan.split == "train" else (),
                }
                coarse = retriever.retrieve_coarse(
                    MemoryQuery(**common),
                    top_k=options.candidate_pool,
                    candidate_pool=options.candidate_pool,
                    max_per_parent=0,
                )
                topic_entities = _anchor_view(store, plan)
                topic_types = tuple(
                    sorted({value for item in topic_entities for value in item.get("types", ())})
                )
                sketch = analyzer.analyze(
                    question,
                    topic_entities=topic_entities,
                    memory_hits=coarse,
                )
                retrieval_pattern, retrieval_operators = sketch.retrieval_hints()
                slots: dict[str, list[dict[str, Any]]] = {}
                question_ranks: list[int] = []
                question_failed = False
                for call in plan.calls:
                    if is_metadata_projection_call(call):
                        totals["metadata_projection_calls"] += 1
                    elif relation_path_for_call(call):
                        source_ids = _source_ids(call, slots)
                        existing_sources = sorted(store.existing_entity_ids(source_ids))
                        if existing_sources:
                            # Gold plans execute one edge per call. The evaluator
                            # therefore observes direct options at each teacher-
                            # forced state; an end-to-end controller expands a
                            # selected CVT option through the dedicated method.
                            observation = store.observe_relation_options(
                                existing_sources, include_cvt_paths=False
                            )
                            relation_options = tuple(
                                RelationOption.from_dict(value)
                                for value in observation.binding_rows
                            )
                            observed_relations = tuple(
                                sorted(
                                    {
                                        relation
                                        for option in relation_options
                                        for relation in option.relation_path
                                    }
                                )
                            )
                            reranked_memory = retriever.rerank_structured(
                                MemoryQuery(
                                    **common,
                                    pattern_hint=retrieval_pattern,
                                    operator_hints=retrieval_operators,
                                    topic_types=topic_types,
                                    observed_relations=observed_relations,
                                ),
                                coarse,
                                top_k=options.memory_top_k,
                                structural_candidate_pool=options.candidate_pool,
                                allow_structural_backfill=False,
                            )
                            slot = _slot_for_call(plan, call, question, sketch.slots)
                            grounding = grounder.ground(
                                slot,
                                relation_options,
                                memory_hits=reranked_memory,
                                top_k=0,
                            )
                            candidates = [candidate.to_dict() for candidate in grounding.candidates]
                            gold_relations, gold_directions = _gold_signature(call)
                            rank = _candidate_rank(gold_relations, gold_directions, candidates)
                            allow_missing = bool(call.arguments.get("allow_missing", False))
                            schema_available = all(
                                store.relation_exists(relation) for relation in gold_relations
                            )
                            executable = rank > 0 or (allow_missing and schema_available)
                            provenance = (
                                "live_edge_option"
                                if rank > 0
                                else "schema_optional_option"
                                if executable
                                else "missing_option"
                            )
                            question_ranks.append(rank)
                            totals["slots"] += 1
                            totals["observed_options"] += observation.output_count
                            totals["source_entities"] += len(existing_sources)
                            totals["gold_observed"] += int(rank > 0)
                            totals["gold_executable"] += int(executable)
                            totals[provenance] += 1
                            source_cardinalities.append(len(existing_sources))
                            option_cardinalities.append(observation.output_count)
                            matched_option = next(
                                (
                                    candidate["option"]
                                    for candidate in candidates
                                    if tuple(candidate["option"]["relation_path"]) == gold_relations
                                    and tuple(candidate["option"]["directions"]) == gold_directions
                                ),
                                None,
                            )
                            cvt_key = (
                                "cvt_path"
                                if matched_option and matched_option.get("has_cvt")
                                else "cvt_endpoint"
                                if matched_option and matched_option.get("output_kind") == "cvt"
                                else "direct"
                            )
                            stratum_keys = {
                                "tool": call.tool,
                                "slot_role": slot.role,
                                "cvt": cvt_key,
                                "source_cardinality": cardinality_bucket(len(existing_sources)),
                                "relation_prefix": gold_relations[0].split(".", 1)[0],
                            }
                            for dimension, key in stratum_keys.items():
                                counts = strata[dimension][key]
                                counts["slots"] += 1
                                counts["live"] += int(rank > 0)
                                counts["executable"] += int(executable)
                                for k in top_ks:
                                    counts[f"hit@{k}"] += int(0 < rank <= k)
                            for k in top_ks:
                                totals[f"slot_hit@{k}"] += int(0 < rank <= k)
                            if rank == 0 and len(failure_examples) < 50:
                                failure_examples.append(
                                    {
                                        "sample_id": plan.sample_id,
                                        "call_id": call.call_id,
                                        "question": question,
                                        "gold_relation_path": list(gold_relations),
                                        "gold_directions": list(gold_directions),
                                        "source_count": len(existing_sources),
                                        "observed_option_count": observation.output_count,
                                        "option_provenance": provenance,
                                        "allow_missing": allow_missing,
                                        "schema_available": schema_available,
                                        "top_candidates": candidates[:5],
                                    }
                                )
                        else:
                            totals["slots_without_source_entities"] += 1
                    try:
                        slots[call.output] = executor._run_call(call, slots)
                    except Exception as exc:  # evaluation must attribute, not hide, replay failures
                        totals["teacher_replay_errors"] += 1
                        question_failed = True
                        if len(failure_examples) < 50:
                            failure_examples.append(
                                {
                                    "sample_id": plan.sample_id,
                                    "call_id": call.call_id,
                                    "question": question,
                                    "failure": "teacher_replay_error",
                                    "error": str(exc),
                                }
                            )
                        break
                if question_ranks:
                    totals["questions_with_slots"] += 1
                    for k in top_ks:
                        totals[f"full_path_hit@{k}"] += int(
                            all(0 < rank <= k for rank in question_ranks)
                        )
                totals["questions"] += 1
                totals["question_replay_success"] += int(not question_failed)
                if options.progress_every > 0 and totals["questions"] % options.progress_every == 0:
                    LOGGER.info(
                        "[grounding.evaluate] questions=%d slots=%d gold_observed=%d elapsed=%.1fs",
                        totals["questions"],
                        totals["slots"],
                        totals["gold_observed"],
                        time.perf_counter() - started,
                    )
            if options.limit is not None and totals["questions"] >= options.limit:
                break
    slot_count = int(totals["slots"])
    question_count = int(totals["questions_with_slots"])
    report = {
        "runtime_db": str(runtime_db),
        "memory_db": str(memory_db),
        "query_inputs": [str(path) for path in query_paths],
        "evaluation_protocol": "teacher_forced_source_sets_predicted_sketch_live_options",
        "uses_gold_relation_for_ranking": False,
        "uses_gold_relation_for_metrics_only": True,
        "questions": int(totals["questions"]),
        "questions_with_slots": question_count,
        "slots": slot_count,
        "gold_option_coverage": totals["gold_observed"] / slot_count if slot_count else 0.0,
        "live_gold_option_coverage": totals["gold_observed"] / slot_count if slot_count else 0.0,
        "executable_gold_option_coverage": totals["gold_executable"] / slot_count if slot_count else 0.0,
        "average_observed_options": totals["observed_options"] / slot_count if slot_count else 0.0,
        "average_source_entities": totals["source_entities"] / slot_count if slot_count else 0.0,
        "slot_relation_path_recall": {
            str(k): totals[f"slot_hit@{k}"] / slot_count if slot_count else 0.0
            for k in top_ks
        },
        "full_plan_relation_path_recall": {
            str(k): totals[f"full_path_hit@{k}"] / question_count if question_count else 0.0
            for k in top_ks
        },
        "cardinality_quantiles": {
            "source_entities": _quantiles(source_cardinalities),
            "observed_options": _quantiles(option_cardinalities),
        },
        "stratified": {
            dimension: _stratum_report(values, top_ks)
            for dimension, values in strata.items()
        },
        "diagnostics": {
            "live_edge_options": int(totals["live_edge_option"]),
            "schema_optional_options": int(totals["schema_optional_option"]),
            "missing_options": int(totals["missing_option"]),
            "metadata_projection_calls": int(totals["metadata_projection_calls"]),
            "slots_without_source_entities": int(totals["slots_without_source_entities"]),
            "teacher_replay_errors": int(totals["teacher_replay_errors"]),
            "question_replay_success": int(totals["question_replay_success"]),
            "failure_examples": failure_examples,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(output)
    return report
