from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterable

from ..agent.analyzer import RuleBasedQueryAnalyzer
from ..agent.grounding import SlotRelationGrounder
from ..agent.models import QuerySketch, RelationOption, RelationSlot
from ..agent.policy import (
    cardinality_bucket,
    compile_plan_query_sketch,
    directions_for_call,
    is_decision_call,
    relation_path_for_call,
    sketch_signature,
    slot_role_for_call,
)
from ..datasets import iter_dataset_records
from ..executor import ToolPlanExecutor
from ..memory.builder import _iter_jsonl
from ..models import ToolCall, ToolPlan
from ..store import CompactFreebaseStore
from .actions import (
    JointActionEnumerator,
    predicted_slots_for_step,
    state_with_predicted_slot,
)
from .builder import (
    _canonical_tool,
    _decision_stage,
    _joint_action,
    _source_ids,
    _source_kinds,
)
from .models import (
    AgentStateSignature,
    JointAction,
    JointActionEvaluationOptions,
    OperationSketchEvaluationOptions,
    RankedJointAction,
    StepRetrievalHit,
)
from .retriever import PolicyMemoryRetriever


LOGGER = logging.getLogger(__name__)


def _top_ks(values: tuple[int, ...]) -> tuple[int, ...]:
    result = tuple(sorted({int(value) for value in values if int(value) > 0}))
    if not result:
        raise ValueError("at least one positive top-k value is required")
    return result


def _f1(left: Iterable[Any], right: Iterable[Any]) -> float:
    left_counts = Counter(left)
    right_counts = Counter(right)
    overlap = sum((left_counts & right_counts).values())
    precision = overlap / sum(left_counts.values()) if left_counts else 0.0
    recall = overlap / sum(right_counts.values()) if right_counts else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _dependency_edges(sketch: QuerySketch) -> tuple[tuple[str, str], ...]:
    roles = {slot.slot_id: slot.role for slot in sketch.slots}
    return tuple(
        sorted(
            (roles.get(dependency, "unknown"), slot.role)
            for slot in sketch.slots
            for dependency in slot.depends_on
        )
    )


def _value_types(sketch: QuerySketch) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                value
                for value in (
                    *(slot.value_type for slot in sketch.slots),
                    *(item.get("value_type", "") for item in sketch.literal_values),
                )
                if value
            }
        )
    )


def _sketch_metrics(predicted: QuerySketch, gold: QuerySketch) -> dict[str, float]:
    return {
        "pattern": float(predicted.pattern == gold.pattern),
        "slot_role_f1": _f1(
            (slot.role for slot in predicted.slots),
            (slot.role for slot in gold.slots),
        ),
        "operator": float(set(predicted.operators) == set(gold.operators)),
        "value_type": float(_value_types(predicted) == _value_types(gold)),
        "dependency_edge_f1": _f1(
            _dependency_edges(predicted), _dependency_edges(gold)
        ),
        "exact": float(sketch_signature(predicted) == sketch_signature(gold)),
    }


def _sketch_summary(sketch: QuerySketch) -> dict[str, Any]:
    return {
        "pattern": sketch.pattern,
        "answer_kind": sketch.answer_kind,
        "answer_type": sketch.answer_type,
        "slot_roles": [slot.role for slot in sketch.slots],
        "slot_operators": [slot.operator for slot in sketch.slots],
        "operators": list(sketch.operators),
        "value_types": list(_value_types(sketch)),
        "dependency_edges": [list(edge) for edge in _dependency_edges(sketch)],
        "aggregation": sketch.aggregation,
        "ordering": sketch.ordering,
        "analyzer": sketch.analyzer,
    }


def _public_topic_lookup(
    manifest: Path, dataset: str, split: str
) -> dict[str, tuple[dict[str, Any], ...]]:
    return {
        record.sample_id: record.topic_entities
        for record in iter_dataset_records(manifest, dataset, split, view="inference")
    }


def _predicted_sketches(
    question: str,
    topic_entities: tuple[dict[str, Any], ...],
    retriever: PolicyMemoryRetriever,
    *,
    top_k: int,
    candidate_pool: int,
    dataset_filter: tuple[str, ...],
    exclude_parent_ids: tuple[str, ...],
) -> tuple[QuerySketch, list[QuerySketch], list[dict[str, Any]]]:
    rule = RuleBasedQueryAnalyzer().analyze(question, topic_entities=topic_entities)
    plan_hits = retriever.retrieve_plans(
        question,
        top_k=max(1, top_k),
        candidate_pool=candidate_pool,
        dataset_filter=dataset_filter,
        exclude_parent_ids=exclude_parent_ids,
        max_per_parent=1,
    )
    scored: list[tuple[float, int, QuerySketch, dict[str, Any]]] = [
        (
            rule.confidence,
            1,
            rule,
            {"source": "rule", "score": rule.confidence},
        )
    ]
    scored.extend(
        (
            hit.score,
            0,
            hit.sketch,
            {
                "source": "plan_memory",
                "score": hit.score,
                "episode_id": hit.episode_id,
                "dataset": hit.dataset,
            },
        )
        for hit in plan_hits
    )
    scored.sort(key=lambda item: (-item[0], item[1], sketch_signature(item[2])))
    predictions: list[QuerySketch] = []
    diagnostics: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _, _, sketch, diagnostic in scored:
        signature = sketch_signature(sketch)
        if signature in seen:
            continue
        seen.add(signature)
        predictions.append(sketch)
        diagnostics.append(diagnostic)
        if len(predictions) >= top_k:
            break
    return rule, predictions, diagnostics


def _atomic_report(output: Path, report: dict[str, Any]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(output)


def evaluate_operation_sketch(
    options: OperationSketchEvaluationOptions,
) -> dict[str, Any]:
    manifest = Path(options.manifest).expanduser().resolve()
    memory_db = Path(options.policy_memory).expanduser().resolve()
    query_paths = tuple(Path(value).expanduser().resolve() for value in options.queries)
    output = Path(options.output).expanduser().resolve()
    for path in (manifest, memory_db, *query_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    top_ks = _top_ks(options.top_k)
    maximum_k = max(top_ks)
    totals: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    topic_cache: dict[tuple[str, str], dict[str, tuple[dict[str, Any], ...]]] = {}
    started = time.perf_counter()
    with PolicyMemoryRetriever.open(memory_db) as retriever:
        for query_path in query_paths:
            for _, row in _iter_jsonl(query_path):
                if options.limit is not None and totals["questions"] >= options.limit:
                    break
                plan_value = row.get("tool_plan")
                if not isinstance(plan_value, dict) or not plan_value.get("calls"):
                    totals["missing_plan"] += 1
                    continue
                plan = ToolPlan.from_dict(plan_value)
                dataset = str(row.get("dataset") or plan.dataset)
                split = str(row.get("split") or plan.split)
                if options.dataset_filter and dataset not in options.dataset_filter:
                    continue
                parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
                cache_key = (dataset, split)
                if cache_key not in topic_cache:
                    topic_cache[cache_key] = _public_topic_lookup(
                        manifest, dataset, split
                    )
                topics = topic_cache[cache_key].get(parent_id, ())
                question = str(row.get("question") or plan.question)
                gold = compile_plan_query_sketch(plan)
                rule, predictions, prediction_diagnostics = _predicted_sketches(
                    question,
                    topics,
                    retriever,
                    top_k=maximum_k,
                    candidate_pool=options.candidate_pool,
                    dataset_filter=options.dataset_filter,
                    exclude_parent_ids=(parent_id,) if split == "train" else (),
                )
                top_prediction = predictions[0] if predictions else rule
                metrics = _sketch_metrics(top_prediction, gold)
                rule_metrics = _sketch_metrics(rule, gold)
                for key, value in metrics.items():
                    totals[key] += value
                for key, value in rule_metrics.items():
                    totals[f"rule_{key}"] += value
                gold_signature = sketch_signature(gold)
                rank = next(
                    (
                        index
                        for index, candidate in enumerate(predictions, 1)
                        if sketch_signature(candidate) == gold_signature
                    ),
                    0,
                )
                for k in top_ks:
                    totals[f"recall@{k}"] += int(0 < rank <= k)
                if metrics["exact"] == 0.0 and len(examples) < 50:
                    examples.append(
                        {
                            "sample_id": plan.sample_id,
                            "question": question,
                            "gold": _sketch_summary(gold),
                            "predicted": _sketch_summary(top_prediction),
                            "candidate_sources": prediction_diagnostics[:5],
                            "gold_rank": rank,
                        }
                    )
                totals["questions"] += 1
                if options.progress_every > 0 and totals["questions"] % options.progress_every == 0:
                    LOGGER.info(
                        "[policy.sketch] questions=%d exact=%.4f recall@%d=%.4f elapsed=%.1fs",
                        totals["questions"],
                        totals["exact"] / totals["questions"],
                        maximum_k,
                        totals[f"recall@{maximum_k}"] / totals["questions"],
                        time.perf_counter() - started,
                    )
            if options.limit is not None and totals["questions"] >= options.limit:
                break
    count = int(totals["questions"])
    report = {
        "evaluation_protocol": "question_and_public_topics_only_plan_memory_plus_rule_analyzer",
        "manifest": str(manifest),
        "policy_memory": str(memory_db),
        "query_inputs": [str(path) for path in query_paths],
        "questions": count,
        "pattern_accuracy": totals["pattern"] / count if count else 0.0,
        "slot_role_f1": totals["slot_role_f1"] / count if count else 0.0,
        "operator_accuracy": totals["operator"] / count if count else 0.0,
        "value_type_accuracy": totals["value_type"] / count if count else 0.0,
        "dependency_edge_f1": totals["dependency_edge_f1"] / count if count else 0.0,
        "exact_sketch_match": totals["exact"] / count if count else 0.0,
        "sketch_recall": {
            str(k): totals[f"recall@{k}"] / count if count else 0.0 for k in top_ks
        },
        "rule_only": {
            key: totals[f"rule_{key}"] / count if count else 0.0
            for key in (
                "pattern",
                "slot_role_f1",
                "operator",
                "value_type",
                "dependency_edge_f1",
                "exact",
            )
        },
        "diagnostics": {
            "missing_plan": int(totals["missing_plan"]),
            "failure_examples": examples,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    _atomic_report(output, report)
    return report


def _schema_option_from_memory_action(
    store: CompactFreebaseStore, action: JointAction
) -> RelationOption | None:
    if len(action.relation_path) != 1 or not store.relation_exists(action.relation_path[0]):
        return None
    metadata = store.get_relation_metadata(action.relation_path).binding_rows
    if not metadata:
        return None
    row = metadata[0]
    return RelationOption(
        option_id=RelationOption.make_id(
            action.relation_path,
            action.directions or ("forward",),
            action.output_kind or "literal",
            action.value_type,
        ),
        relation_path=action.relation_path,
        directions=action.directions or ("forward",),
        relation_names=(str(row.get("name") or action.relation_path[0]),),
        output_kind=action.output_kind or "literal",
        source_type=str(row.get("schema_type_key") or ""),
        target_type=str(row.get("expected_type_key") or ""),
        value_type=action.value_type,
        provenance="schema_memory_option",
    )


def _candidate_tools(slot: RelationSlot, option: RelationOption | None) -> tuple[str, ...]:
    if option is None:
        if slot.role == "intersection":
            return ("intersect",)
        if slot.role == "union":
            return ("union",)
        if slot.role == "aggregate":
            return ("count",)
        if slot.role == "attribute_relation" and slot.operator in {"argmax", "argmin"}:
            return (slot.operator,)
        if slot.role == "constraint_relation" and slot.target_type:
            return ("filter_by_type",)
        return ()
    if slot.role in {"set_relation", "projection_relation"}:
        if option.output_kind == "literal":
            return ("expand_literal",)
        return ("expand_reverse",) if option.directions[:1] == ("reverse",) else ("expand_forward",)
    if slot.role == "constraint_relation":
        if option.output_kind == "literal":
            normalized_type = slot.value_type.casefold().rsplit("#", 1)[-1].removeprefix("xsd:")
            if normalized_type in {"date", "datetime", "year", "gyear", "time"}:
                return ("filter_by_time", "expand_literal")
            return ("expand_literal",)
        return ("filter_by_entity",)
    if slot.role == "attribute_relation":
        if option.output_kind == "literal":
            return ("expand_literal",)
        return ("expand_reverse",) if option.directions[:1] == ("reverse",) else ("expand_forward",)
    return ()


def _slot_requires_relation_options(slot: RelationSlot) -> bool:
    if slot.role in {"intersection", "union", "aggregate"}:
        return False
    if slot.operator in {"filter_by_type", "count", "intersect", "union"}:
        return False
    return slot.role in {
        "set_relation",
        "projection_relation",
        "constraint_relation",
        "attribute_relation",
    }


def _action_from_candidate(
    slot: RelationSlot, tool: str, option: RelationOption | None
) -> JointAction:
    return JointAction(
        tool=tool,
        slot_role=slot.role,
        relation_path=option.relation_path if option else (),
        directions=option.directions if option else (),
        operator=(
            ""
            if tool in {"argmax", "argmin", "count", "intersect", "union"}
            else slot.operator if slot.operator not in {"filter_by_literal", "filter_by_time"} else ""
        ),
        value_type=slot.value_type,
        output_kind=option.output_kind if option else "",
        target_type=option.target_type if option else slot.target_type,
        allow_missing=(
            option is not None and option.provenance == "schema_memory_option"
        ),
    )


def _memory_action_match(candidate: JointAction, memory: JointAction) -> float:
    components = [float(candidate.tool == memory.tool), float(candidate.slot_role == memory.slot_role)]
    if candidate.relation_path or memory.relation_path:
        components.append(float(candidate.relation_path == memory.relation_path))
        components.append(float(candidate.directions == memory.directions))
    if candidate.operator or memory.operator:
        components.append(float(candidate.operator == memory.operator))
    if candidate.value_type or memory.value_type:
        components.append(float(candidate.value_type == memory.value_type))
    return sum(components) / len(components) if components else 0.0


def _rank_joint_actions(
    state: AgentStateSignature,
    slots: tuple[tuple[int, RelationSlot], ...],
    relation_options: tuple[RelationOption, ...],
    step_hits: list[StepRetrievalHit],
) -> list[RankedJointAction]:
    grounding_by_option: dict[tuple[int, str], float] = {}
    for sketch_rank, slot in slots:
        grounding = SlotRelationGrounder().ground(slot, relation_options, top_k=0)
        grounding_by_option.update(
            {
                (sketch_rank, candidate.option.option_id): candidate.total_score
                for candidate in grounding.candidates
            }
        )
    candidates = JointActionEnumerator().enumerate(
        state,
        slots,
        relation_options,
        memory_actions=(hit.action for hit in step_hits),
    )
    ranked: list[RankedJointAction] = []
    for candidate in candidates:
        action = candidate.action
        option = candidate.relation_option
        supports = [
            hit.total_score * _memory_action_match(action, hit.action)
            for hit in step_hits
        ]
        memory_score = max(supports, default=0.0)
        support_count = sum(
            _memory_action_match(action, hit.action) >= 0.999 for hit in step_hits
        )
        grounding_score = grounding_by_option.get(
            (
                candidate.sketch_rank,
                option.option_id if option is not None else "__none__",
            ),
            0.5 if option is None else 0.0,
        )
        total = 0.65 * grounding_score + 0.35 * memory_score
        ranked.append(
            RankedJointAction(
                action=action,
                relation_option=option,
                total_score=total,
                grounding_score=grounding_score,
                step_memory_score=memory_score,
                memory_support_count=support_count,
            )
        )
    ranked.sort(
        key=lambda item: (
            -item.total_score,
            -item.step_memory_score,
            -item.grounding_score,
            item.action.action_id,
        )
    )
    return ranked


def _rank_for(
    ranked: list[RankedJointAction], gold: JointAction, component: str
) -> int:
    for index, candidate in enumerate(ranked, 1):
        action = candidate.action
        matched = False
        if component == "operation":
            matched = action.tool == gold.tool
        elif component == "relation":
            matched = (
                action.relation_path == gold.relation_path
                and action.directions == gold.directions
            )
        elif component == "joint":
            matched = (
                action.tool == gold.tool
                and action.relation_path == gold.relation_path
                and action.directions == gold.directions
                and (not gold.operator or action.operator == gold.operator)
                and (not gold.value_type or action.value_type == gold.value_type)
                and (not gold.target_type or action.target_type == gold.target_type)
            )
        if matched:
            return index
    return 0


def evaluate_joint_action(options: JointActionEvaluationOptions) -> dict[str, Any]:
    manifest = Path(options.manifest).expanduser().resolve()
    runtime_db = Path(options.runtime_db).expanduser().resolve()
    memory_db = Path(options.policy_memory).expanduser().resolve()
    query_paths = tuple(Path(value).expanduser().resolve() for value in options.queries)
    output = Path(options.output).expanduser().resolve()
    for path in (manifest, runtime_db, memory_db, *query_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    top_ks = _top_ks(options.top_k)
    maximum_k = max(top_ks)
    totals: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    topic_cache: dict[tuple[str, str], dict[str, tuple[dict[str, Any], ...]]] = {}
    started = time.perf_counter()
    with CompactFreebaseStore(runtime_db) as store, PolicyMemoryRetriever.open(memory_db) as retriever:
        executor = ToolPlanExecutor(store)
        for query_path in query_paths:
            for _, row in _iter_jsonl(query_path):
                if options.limit is not None and totals["questions"] >= options.limit:
                    break
                plan_value = row.get("tool_plan")
                if not isinstance(plan_value, dict) or not plan_value.get("calls"):
                    totals["missing_plan"] += 1
                    continue
                plan = ToolPlan.from_dict(plan_value)
                dataset = str(row.get("dataset") or plan.dataset)
                split = str(row.get("split") or plan.split)
                if options.dataset_filter and dataset not in options.dataset_filter:
                    continue
                parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
                cache_key = (dataset, split)
                if cache_key not in topic_cache:
                    topic_cache[cache_key] = _public_topic_lookup(manifest, dataset, split)
                topics = topic_cache[cache_key].get(parent_id, ())
                question = str(row.get("question") or plan.question)
                _, predicted_sketches, sketch_diagnostics = _predicted_sketches(
                    question,
                    topics,
                    retriever,
                    top_k=options.plan_top_k,
                    candidate_pool=options.candidate_pool,
                    dataset_filter=options.dataset_filter,
                    exclude_parent_ids=(parent_id,) if split == "train" else (),
                )
                predicted = predicted_sketches[0] if predicted_sketches else RuleBasedQueryAnalyzer().analyze(question, topic_entities=topics)
                slots: dict[str, list[dict[str, Any]]] = {}
                previous_relations: list[str] = []
                previous_tool = ""
                decision_index = 0
                question_joint_ranks: list[int] = []
                replay_failed = False
                for call in plan.calls:
                    if is_decision_call(call):
                        decision_index += 1
                        gold_role = slot_role_for_call(plan, call)
                        predicted_slots = predicted_slots_for_step(
                            predicted_sketches, decision_index, question
                        )
                        predicted_slot = predicted_slots[0][1]
                        source_ids = _source_ids(call, slots)
                        live_options: tuple[RelationOption, ...] = ()
                        if source_ids:
                            existing = sorted(store.existing_entity_ids(source_ids))
                            if existing:
                                live_options = tuple(
                                    RelationOption.from_dict(value)
                                    for value in store.observe_relation_options(
                                        existing, include_cvt_paths=False
                                    ).binding_rows
                                )
                        source_types = tuple(
                            sorted({option.source_type for option in live_options if option.source_type})
                        )
                        observed_prefixes = tuple(
                            sorted(
                                {
                                    relation.split(".", 1)[0]
                                    for option in live_options
                                    for relation in option.relation_path
                                }
                            )
                        )
                        state_slot = predicted_slot
                        teacher_state = AgentStateSignature(
                            pattern=predicted.pattern,
                            slot_id=state_slot.slot_id,
                            slot_role=state_slot.role,
                            slot_phrase=state_slot.phrase,
                            operator=state_slot.operator,
                            value_type=state_slot.value_type,
                            source_types=source_types,
                            previous_relations=tuple(previous_relations),
                            cardinality_bucket=cardinality_bucket(len(source_ids)),
                            observed_relation_prefixes=observed_prefixes,
                            input_arity=len(call.inputs),
                            source_kinds=_source_kinds(call, slots),
                            previous_tool=previous_tool,
                            decision_stage=_decision_stage(
                                store,
                                relation_decision=bool(live_options),
                                options=live_options,
                                source_types=source_types,
                            ),
                        )
                        state = state_with_predicted_slot(
                            teacher_state, predicted_sketches, predicted_slots
                        )
                        step_hits = retriever.retrieve_steps(
                            question,
                            state,
                            top_k=options.step_memory_top_k,
                            candidate_pool=options.candidate_pool,
                            dataset_filter=options.dataset_filter,
                            exclude_parent_ids=(parent_id,) if split == "train" else (),
                        )
                        option_map = {
                            (option.relation_path, option.directions, option.output_kind): option
                            for option in live_options
                        }
                        for hit in step_hits:
                            if not hit.action.relation_path:
                                continue
                            if hit.action.slot_role != state_slot.role:
                                continue
                            if source_ids and not (
                                state_slot.role == "constraint_relation"
                                and hit.action.allow_missing
                            ):
                                continue
                            option = _schema_option_from_memory_action(store, hit.action)
                            if option is not None:
                                option_map.setdefault(
                                    (option.relation_path, option.directions, option.output_kind),
                                    option,
                                )
                        executable_options = tuple(option_map.values())
                        ranked = _rank_joint_actions(
                            state,
                            predicted_slots,
                            executable_options,
                            step_hits,
                        )
                        live_match = next(
                            (
                                option
                                for option in live_options
                                if option.relation_path == relation_path_for_call(call)
                                and option.directions == directions_for_call(call)
                            ),
                            None,
                        )
                        executable_match = next(
                            (
                                option
                                for option in executable_options
                                if option.relation_path == relation_path_for_call(call)
                                and option.directions == directions_for_call(call)
                            ),
                            None,
                        )
                        gold_action = _joint_action(plan, call, executable_match or live_match)
                        operation_rank = _rank_for(ranked, gold_action, "operation")
                        relation_rank = (
                            _rank_for(ranked, gold_action, "relation")
                            if gold_action.relation_path
                            else 1
                        )
                        joint_rank = _rank_for(ranked, gold_action, "joint")
                        question_joint_ranks.append(joint_rank)
                        totals["decisions"] += 1
                        totals["relation_decisions"] += int(bool(gold_action.relation_path))
                        totals["live_option_coverage"] += int(
                            not gold_action.relation_path or live_match is not None
                        )
                        totals["executable_option_coverage"] += int(
                            not gold_action.relation_path or executable_match is not None
                        )
                        for k in top_ks:
                            totals[f"operation_hit@{k}"] += int(0 < operation_rank <= k)
                            if gold_action.relation_path:
                                totals[f"relation_hit@{k}"] += int(0 < relation_rank <= k)
                            totals[f"joint_hit@{k}"] += int(0 < joint_rank <= k)
                        totals["candidate_option_coverage"] += int(joint_rank > 0)
                        if not any(slot.role == gold_role for _, slot in predicted_slots):
                            failure = "sketch_miss"
                        elif operation_rank == 0:
                            failure = "operation_miss"
                        elif gold_action.relation_path and executable_match is None:
                            failure = "relation_observation_miss"
                        elif joint_rank == 0 or joint_rank > maximum_k:
                            failure = "ranking_miss"
                        else:
                            failure = "success"
                        totals[f"attribution_{failure}"] += 1
                        if failure != "success" and len(failures) < 50:
                            failures.append(
                                {
                                    "sample_id": plan.sample_id,
                                    "call_id": call.call_id,
                                    "question": question,
                                    "failure": failure,
                                    "predicted_slot": predicted_slot.to_dict() if predicted_slot else None,
                                    "gold_slot_role": gold_role,
                                    "gold_action": gold_action.to_dict(),
                                    "live_option_count": len(live_options),
                                    "executable_option_count": len(executable_options),
                                    "top_actions": [item.to_dict() for item in ranked[:5]],
                                    "sketch_sources": sketch_diagnostics[:3],
                                }
                            )
                        previous_relations.extend(gold_action.relation_path)
                        previous_tool = gold_action.tool
                    try:
                        slots[call.output] = executor._run_call(call, slots)
                    except Exception as exc:
                        totals["teacher_replay_errors"] += 1
                        replay_failed = True
                        if len(failures) < 50:
                            failures.append(
                                {
                                    "sample_id": plan.sample_id,
                                    "call_id": call.call_id,
                                    "failure": "teacher_replay_error",
                                    "error": str(exc),
                                }
                            )
                        break
                if question_joint_ranks:
                    totals["questions_with_decisions"] += 1
                    for k in top_ks:
                        totals[f"full_plan_hit@{k}"] += int(
                            all(0 < rank <= k for rank in question_joint_ranks)
                        )
                totals["questions"] += 1
                totals["question_replay_success"] += int(not replay_failed)
                if options.progress_every > 0 and totals["questions"] % options.progress_every == 0:
                    LOGGER.info(
                        "[policy.joint] questions=%d decisions=%d joint@%d=%.4f replay_errors=%d elapsed=%.1fs",
                        totals["questions"],
                        totals["decisions"],
                        maximum_k,
                        totals[f"joint_hit@{maximum_k}"] / max(1, totals["decisions"]),
                        totals["teacher_replay_errors"],
                        time.perf_counter() - started,
                    )
            if options.limit is not None and totals["questions"] >= options.limit:
                break
    decisions = int(totals["decisions"])
    relation_decisions = int(totals["relation_decisions"])
    questions = int(totals["questions_with_decisions"])
    report = {
        "evaluation_protocol": "question_only_predicted_slots_teacher_forced_sources_live_options_step_memory",
        "uses_gold_tool_or_relation_for_candidate_generation": False,
        "uses_gold_source_bindings": True,
        "uses_gold_action_for_metrics_only": True,
        "manifest": str(manifest),
        "runtime_db": str(runtime_db),
        "policy_memory": str(memory_db),
        "query_inputs": [str(path) for path in query_paths],
        "questions": int(totals["questions"]),
        "questions_with_decisions": questions,
        "decisions": decisions,
        "relation_decisions": relation_decisions,
        "live_action_option_coverage": (
            totals["live_option_coverage"] / decisions if decisions else 0.0
        ),
        "executable_action_option_coverage": (
            totals["executable_option_coverage"] / decisions if decisions else 0.0
        ),
        "candidate_action_coverage": (
            totals["candidate_option_coverage"] / decisions if decisions else 0.0
        ),
        "operation_recall": {
            str(k): totals[f"operation_hit@{k}"] / decisions if decisions else 0.0
            for k in top_ks
        },
        "relation_recall": {
            str(k): totals[f"relation_hit@{k}"] / relation_decisions if relation_decisions else 0.0
            for k in top_ks
        },
        "joint_action_recall": {
            str(k): totals[f"joint_hit@{k}"] / decisions if decisions else 0.0
            for k in top_ks
        },
        "full_plan_joint_recall": {
            str(k): totals[f"full_plan_hit@{k}"] / questions if questions else 0.0
            for k in top_ks
        },
        "failure_attribution": {
            key: int(totals[f"attribution_{key}"])
            for key in (
                "sketch_miss",
                "operation_miss",
                "relation_observation_miss",
                "ranking_miss",
                "success",
            )
        },
        "diagnostics": {
            "teacher_replay_errors": int(totals["teacher_replay_errors"]),
            "question_replay_success": int(totals["question_replay_success"]),
            "failure_examples": failures,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    _atomic_report(output, report)
    return report


__all__ = ["evaluate_joint_action", "evaluate_operation_sketch"]
