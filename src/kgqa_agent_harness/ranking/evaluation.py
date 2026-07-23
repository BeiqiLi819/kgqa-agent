from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import math
from pathlib import Path
import random
import sqlite3
import time
from typing import Any, Iterable

from ..agent.analyzer import RuleBasedQueryAnalyzer
from ..agent.grounding import SlotRelationGrounder
from ..agent.models import RelationOption
from ..agent.policy import (
    cardinality_bucket,
    directions_for_call,
    is_decision_call,
    is_relation_decision_call,
    relation_path_for_call,
)
from ..datasets import iter_dataset_records
from ..executor import ToolPlanExecutor
from ..memory.builder import _iter_jsonl
from ..models import ToolPlan
from ..policy.actions import JointActionEnumerator, joint_action_matches, predicted_slots_for_step, state_with_predicted_slot
from ..policy.builder import (
    _decision_stage,
    _joint_action,
    _matching_option,
    _merge_schema_options,
    _observe_options,
    _output_kinds,
    _source_ids,
    _source_kinds,
    _trace_by_call,
    _trace_sample_types,
)
from ..policy.evaluation import _predicted_sketches, _rank_joint_actions
from ..policy.models import AgentStateSignature, JointAction
from ..policy.retriever import PolicyMemoryRetriever
from ..store import CompactFreebaseStore
from .features import build_action_features
from .models import RankerEvaluationOptions
from .ranker import RankerBundle


LOGGER = logging.getLogger(__name__)
_MODES = ("heuristic", "step_memory", "global", "domain_only", "hybrid")


def _public_topics(manifest: Path, dataset: str, split: str) -> dict[str, tuple[dict[str, Any], ...]]:
    return {
        record.sample_id: record.topic_entities
        for record in iter_dataset_records(manifest, dataset, split, view="inference")
    }


def _rank(
    ordered_actions: Iterable[JointAction], gold: JointAction, component: str
) -> int:
    for index, action in enumerate(ordered_actions, 1):
        if component == "operation" and action.tool == gold.tool:
            return index
        if component == "relation" and (
            action.relation_path == gold.relation_path
            and action.directions == gold.directions
        ):
            return index
        if component == "joint" and joint_action_matches(action, gold):
            return index
    return 0


def _grounding_map(slots: Any, options: tuple[RelationOption, ...]) -> dict[tuple[int, str], Any]:
    result: dict[tuple[int, str], Any] = {}
    grounder = SlotRelationGrounder()
    for rank, slot in slots:
        for candidate in grounder.ground(slot, options, top_k=0).candidates:
            result[(rank, candidate.option.option_id)] = candidate
    return result


def _atomic_write(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(path)


def _training_inventory(policy_db: Path) -> tuple[set[str], set[str]]:
    connection = sqlite3.connect(f"file:{policy_db}?mode=ro&immutable=1", uri=True)
    try:
        relations: set[str] = set()
        types: set[str] = set()
        for action_json, in connection.execute("SELECT action_json FROM step_episode"):
            action = JointAction.from_dict(json.loads(str(action_json)))
            relations.update(action.relation_path)
            if action.target_type:
                types.add(action.target_type)
        return relations, types
    finally:
        connection.close()


def _bootstrap_ci(
    parent_ranks: dict[str, list[int]], *, k: int, samples: int, seed: int
) -> dict[str, float]:
    parents = sorted(parent_ranks)
    if not parents or samples <= 0:
        return {"low": 0.0, "high": 0.0}
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(samples):
        selected = [parents[rng.randrange(len(parents))] for _ in parents]
        ranks = [rank for parent in selected for rank in parent_ranks[parent]]
        values.append(sum(0 < rank <= k for rank in ranks) / len(ranks) if ranks else 0.0)
    values.sort()
    return {
        "low": values[max(0, int(0.025 * len(values)) - 1)],
        "high": values[min(len(values) - 1, int(0.975 * len(values)))],
    }


def evaluate_action_ranker(options: RankerEvaluationOptions) -> dict[str, Any]:
    manifest = Path(options.manifest).expanduser().resolve()
    runtime_db = Path(options.runtime_db).expanduser().resolve()
    policy_db = Path(options.policy_memory).expanduser().resolve()
    ranker_dir = Path(options.ranker_dir).expanduser().resolve()
    query_paths = tuple(Path(value).expanduser().resolve() for value in options.queries)
    output = Path(options.output).expanduser().resolve()
    for path in (manifest, runtime_db, policy_db, ranker_dir, *query_paths):
        if not path.exists():
            raise FileNotFoundError(path)
    top_ks = tuple(sorted({int(value) for value in options.top_k if int(value) > 0}))
    if not top_ks:
        raise ValueError("at least one positive top-k value is required")
    max_k = max(top_ks)
    totals: dict[str, Counter[str]] = {mode: Counter() for mode in _MODES}
    overall: Counter[str] = Counter()
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    parent_ranks: dict[str, list[int]] = defaultdict(list)
    failures: list[dict[str, Any]] = []
    topic_cache: dict[tuple[str, str], dict[str, tuple[dict[str, Any], ...]]] = {}
    seen_relations, seen_types = _training_inventory(policy_db)
    started = time.perf_counter()
    bundle = RankerBundle.open(ranker_dir)
    with CompactFreebaseStore(runtime_db) as store, PolicyMemoryRetriever.open(policy_db) as retriever:
        executor = ToolPlanExecutor(store)
        for query_path in query_paths:
            for _, row in _iter_jsonl(query_path):
                if options.limit is not None and overall["questions"] >= options.limit:
                    break
                plan_value = row.get("tool_plan")
                if not isinstance(plan_value, dict) or not plan_value.get("calls"):
                    overall["missing_plan"] += 1
                    continue
                source_plan = ToolPlan.from_dict(plan_value)
                plan, _ = executor._optimize_anchor_order(source_plan)
                trace_by_call = _trace_by_call(row)
                if set(trace_by_call) != {call.call_id for call in plan.calls}:
                    overall["teacher_trace_mismatch"] += 1
                    continue
                dataset = str(row.get("dataset") or plan.dataset)
                split = str(row.get("split") or plan.split)
                parent = str(row.get("parent_sample_id") or row.get("sample_id") or "")
                cache_key = (dataset, split)
                if cache_key not in topic_cache:
                    topic_cache[cache_key] = _public_topics(manifest, dataset, split)
                topics = topic_cache[cache_key].get(parent, ())
                question = str(row.get("question") or plan.question)
                _, predictions, _ = _predicted_sketches(
                    question,
                    topics,
                    retriever,
                    top_k=options.plan_top_k,
                    candidate_pool=options.candidate_pool,
                    dataset_filter=(),
                    exclude_parent_ids=(parent,) if split == "train" else (),
                )
                if not predictions:
                    predictions = [
                        RuleBasedQueryAnalyzer().analyze(question, topic_entities=topics)
                    ]
                bindings: dict[str, list[dict[str, Any]]] = {}
                slot_type_hints: dict[str, tuple[str, ...]] = {}
                slot_kinds: dict[str, tuple[str, ...]] = {}
                previous_relations: list[str] = []
                previous_tool = ""
                decision_index = 0
                question_ranks: dict[str, list[int]] = {mode: [] for mode in _MODES}
                replay_failed = False
                symbolic_mode = False
                for call in plan.calls:
                    trace_step = trace_by_call[call.call_id]
                    if (
                        str(trace_step.get("status") or "") != "success"
                        or str(trace_step.get("tool") or "") != call.tool
                    ):
                        replay_failed = True
                        overall["teacher_trace_mismatch"] += 1
                        break
                    trace_input_count = int(trace_step.get("input_count") or 0)
                    trace_output_count = int(trace_step.get("output_count") or 0)
                    matched: RelationOption | None = None
                    source_type_hints = tuple(
                        sorted(
                            {
                                type_id
                                for input_name in call.inputs
                                for type_id in slot_type_hints.get(input_name, ())
                            }
                        )
                    )
                    if is_decision_call(call):
                        decision_index += 1
                        source_ids = [] if symbolic_mode else _source_ids(call, bindings)
                        if is_relation_decision_call(call):
                            if symbolic_mode:
                                executable_options = _merge_schema_options(
                                    store, (), source_type_hints
                                )
                            else:
                                executable_options = _observe_options(
                                    store,
                                    call,
                                    source_ids,
                                    None,
                                    source_type_hints,
                                )
                        else:
                            executable_options = ()
                        live_options = tuple(
                            option
                            for option in executable_options
                            if option.provenance.startswith("live_edge_option")
                        )
                        source_types = tuple(
                            sorted(
                                set(source_type_hints)
                                | {
                                    option.source_type
                                    for option in executable_options
                                    if option.source_type
                                }
                            )
                        )
                        prefixes = tuple(
                            sorted(
                                {
                                    relation.split(".", 1)[0]
                                    for option in executable_options
                                    for relation in option.relation_path
                                }
                            )
                        )
                        predicted_slots = predicted_slots_for_step(
                            predictions, decision_index, question
                        )
                        first_slot = predicted_slots[0][1]
                        teacher_state = AgentStateSignature(
                            pattern=predictions[0].pattern,
                            slot_id=first_slot.slot_id,
                            slot_role=first_slot.role,
                            slot_phrase=first_slot.phrase,
                            operator=first_slot.operator,
                            value_type=first_slot.value_type,
                            source_types=source_types,
                            previous_relations=tuple(previous_relations),
                            cardinality_bucket=cardinality_bucket(trace_input_count),
                            observed_relation_prefixes=prefixes,
                            input_arity=len(call.inputs),
                            source_kinds=(
                                tuple(
                                    sorted(
                                        {
                                            kind
                                            for input_name in call.inputs
                                            for kind in slot_kinds.get(input_name, ())
                                        }
                                    )
                                )
                                if symbolic_mode
                                else _source_kinds(call, bindings)
                            ),
                            previous_tool=previous_tool,
                            decision_stage=_decision_stage(
                                store,
                                relation_decision=is_relation_decision_call(call),
                                options=executable_options,
                                source_types=source_types,
                            ),
                        )
                        state = state_with_predicted_slot(
                            teacher_state, predictions, predicted_slots
                        )
                        step_hits = retriever.retrieve_steps(
                            question,
                            state,
                            top_k=options.step_memory_top_k,
                            candidate_pool=options.candidate_pool,
                            dataset_filter=(),
                            exclude_parent_ids=(parent,) if split == "train" else (),
                        )
                        candidates = JointActionEnumerator().enumerate(
                            state,
                            predicted_slots,
                            executable_options,
                            memory_actions=(hit.action for hit in step_hits),
                        )
                        grounding = _grounding_map(predicted_slots, executable_options)
                        feature_values = [
                            build_action_features(
                                dataset,
                                state,
                                candidate,
                                grounding=grounding.get(
                                    (
                                        candidate.sketch_rank,
                                        candidate.relation_option.option_id
                                        if candidate.relation_option
                                        else "__none__",
                                    )
                                ),
                                step_hits=step_hits,
                            )
                            for candidate in candidates
                        ]
                        score_modes = bundle.score_modes(dataset, feature_values)
                        ordered: dict[str, list[JointAction]] = {}
                        for mode in ("global", "domain_only", "hybrid"):
                            order = sorted(
                                range(len(candidates)),
                                key=lambda index: (
                                    -float(score_modes[mode][index]),
                                    candidates[index].candidate_id,
                                ),
                            )
                            ordered[mode] = [candidates[index].action for index in order]
                        step_order = sorted(
                            range(len(candidates)),
                            key=lambda index: (
                                -feature_values[index].numeric["step_memory_max"],
                                candidates[index].candidate_id,
                            ),
                        )
                        ordered["step_memory"] = [
                            candidates[index].action for index in step_order
                        ]
                        heuristic = _rank_joint_actions(
                            state, predicted_slots, executable_options, step_hits
                        )
                        ordered["heuristic"] = [item.action for item in heuristic]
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
                        matched = executable_match or live_match
                        gold = _joint_action(plan, call, matched)
                        candidate_covered = any(
                            joint_action_matches(candidate.action, gold)
                            for candidate in candidates
                        )
                        overall["decisions"] += 1
                        overall["relation_decisions"] += int(bool(gold.relation_path))
                        overall["live_option_coverage"] += int(
                            not gold.relation_path or live_match is not None
                        )
                        overall["executable_option_coverage"] += int(
                            not gold.relation_path or executable_match is not None
                        )
                        overall["candidate_coverage"] += int(candidate_covered)
                        stage = state.decision_stage
                        if executable_match and executable_match.output_kind == "cvt":
                            stage = "cvt_entry"
                        elif not gold.relation_path:
                            stage = "structural"
                        if gold.allow_missing:
                            stage = "schema_optional"
                        seen_key = (
                            "seen_relation"
                            if all(relation in seen_relations for relation in gold.relation_path)
                            else "unseen_relation"
                        )
                        type_key = (
                            "seen_type"
                            if not gold.target_type or gold.target_type in seen_types
                            else "unseen_type"
                        )
                        for mode in _MODES:
                            operation_rank = _rank(ordered[mode], gold, "operation")
                            relation_rank = _rank(ordered[mode], gold, "relation") if gold.relation_path else 1
                            joint_rank = _rank(ordered[mode], gold, "joint")
                            question_ranks[mode].append(joint_rank)
                            mode_totals = totals[mode]
                            mode_totals["decisions"] += 1
                            mode_totals["mrr_sum"] += 1.0 / joint_rank if joint_rank else 0.0
                            for k in top_ks:
                                mode_totals[f"operation_hit@{k}"] += int(0 < operation_rank <= k)
                                mode_totals[f"relation_hit@{k}"] += int(
                                    bool(gold.relation_path) and 0 < relation_rank <= k
                                )
                                mode_totals[f"joint_hit@{k}"] += int(0 < joint_rank <= k)
                                mode_totals[f"ndcg@{k}"] += (
                                    1.0 / math.log2(joint_rank + 1)
                                    if 0 < joint_rank <= k
                                    else 0.0
                                )
                            if mode == "hybrid":
                                parent_ranks[parent].append(joint_rank)
                                for key in (stage, seen_key, type_key):
                                    strata[key]["decisions"] += 1
                                    for k in top_ks:
                                        strata[key][f"joint_hit@{k}"] += int(
                                            0 < joint_rank <= k
                                        )
                        if not candidate_covered and len(failures) < 50:
                            failures.append(
                                {
                                    "sample_id": plan.sample_id,
                                    "call_id": call.call_id,
                                    "failure": "candidate_generation_miss",
                                    "gold_action": gold.to_dict(),
                                    "candidate_count": len(candidates),
                                    "state": state.to_dict(),
                                }
                            )
                        previous_relations.extend(gold.relation_path)
                        previous_tool = gold.tool
                    try:
                        skip_materialization = symbolic_mode or trace_output_count > 10_000
                        if skip_materialization:
                            output_rows: list[dict[str, Any]] = []
                            symbolic_mode = True
                            overall["teacher_symbolic_calls"] += 1
                        else:
                            output_rows = executor._run_call(call, bindings)
                            if len(output_rows) != trace_output_count:
                                raise ValueError(
                                    f"replay cardinality mismatch for {call.call_id}: "
                                    f"expected {trace_output_count}, got {len(output_rows)}"
                                )
                        bindings[call.output] = output_rows
                        output_types: set[str] = set()
                        if matched is not None and matched.target_type:
                            output_types.add(matched.target_type)
                        if not output_types:
                            output_types.update(source_type_hints)
                        if call.tool == "seed_entity" and output_rows:
                            seed_ids = sorted(
                                {
                                    str(value)
                                    for binding in output_rows
                                    for value in binding.values()
                                    if str(value).startswith(("m.", "g."))
                                }
                            )
                            output_types.update(
                                str(value["type_id"])
                                for value in store.get_entity_types(seed_ids).binding_rows
                                if value.get("type_id")
                            )
                        if not output_types:
                            output_types.update(_trace_sample_types(store, trace_step))
                        slot_type_hints[call.output] = tuple(sorted(output_types))
                        input_kinds = tuple(
                            sorted(
                                {
                                    kind
                                    for input_name in call.inputs
                                    for kind in slot_kinds.get(input_name, ())
                                }
                            )
                        )
                        slot_kinds[call.output] = _output_kinds(
                            call, matched, input_kinds
                        )
                    except Exception as exc:
                        replay_failed = True
                        overall["teacher_replay_errors"] += 1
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
                for mode in _MODES:
                    if question_ranks[mode]:
                        totals[mode]["questions"] += 1
                        for k in top_ks:
                            totals[mode][f"full_plan_hit@{k}"] += int(
                                all(0 < rank <= k for rank in question_ranks[mode])
                            )
                overall["questions"] += 1
                overall["replay_success"] += int(not replay_failed)
                if options.progress_every > 0 and overall["questions"] % options.progress_every == 0:
                    LOGGER.info(
                        "[ranking.evaluate] questions=%d decisions=%d hybrid_joint@%d=%.4f elapsed=%.1fs",
                        overall["questions"],
                        overall["decisions"],
                        max_k,
                        totals["hybrid"][f"joint_hit@{max_k}"] / max(1, overall["decisions"]),
                        time.perf_counter() - started,
                    )
            if options.limit is not None and overall["questions"] >= options.limit:
                break
    decisions = int(overall["decisions"])
    relation_decisions = int(overall["relation_decisions"])
    comparison: dict[str, Any] = {}
    for mode in _MODES:
        values = totals[mode]
        questions = int(values["questions"])
        comparison[mode] = {
            "operation_recall": {
                str(k): values[f"operation_hit@{k}"] / decisions if decisions else 0.0
                for k in top_ks
            },
            "relation_recall": {
                str(k): values[f"relation_hit@{k}"] / relation_decisions if relation_decisions else 0.0
                for k in top_ks
            },
            "joint_action_recall": {
                str(k): values[f"joint_hit@{k}"] / decisions if decisions else 0.0
                for k in top_ks
            },
            "full_plan_joint_recall": {
                str(k): values[f"full_plan_hit@{k}"] / questions if questions else 0.0
                for k in top_ks
            },
            "mrr": values["mrr_sum"] / decisions if decisions else 0.0,
            "ndcg": {
                str(k): values[f"ndcg@{k}"] / decisions if decisions else 0.0
                for k in top_ks
            },
        }
    report = {
        "evaluation_protocol": "predicted_sketch_teacher_forced_source_shared_complete_action_enumerator",
        "uses_gold_tool_or_relation_for_candidate_generation": False,
        "uses_gold_source_bindings": True,
        "uses_gold_action_for_metrics_only": True,
        "questions": int(overall["questions"]),
        "decisions": decisions,
        "relation_decisions": relation_decisions,
        "candidate_action_coverage": overall["candidate_coverage"] / decisions if decisions else 0.0,
        "live_relation_option_coverage": overall["live_option_coverage"] / decisions if decisions else 0.0,
        "executable_relation_option_coverage": overall["executable_option_coverage"] / decisions if decisions else 0.0,
        "comparison": comparison,
        "stratified_hybrid": {
            key: {
                "decisions": int(values["decisions"]),
                "joint_action_recall": {
                    str(k): values[f"joint_hit@{k}"] / values["decisions"]
                    if values["decisions"]
                    else 0.0
                    for k in top_ks
                },
            }
            for key, values in sorted(strata.items())
        },
        "bootstrap_95_ci": {
            f"hybrid_joint_recall_at_{k}": _bootstrap_ci(
                parent_ranks,
                k=k,
                samples=options.bootstrap_samples,
                seed=options.seed + k,
            )
            for k in top_ks
        },
        "diagnostics": {
            "teacher_replay_errors": int(overall["teacher_replay_errors"]),
            "teacher_trace_mismatch": int(overall["teacher_trace_mismatch"]),
            "teacher_symbolic_calls": int(overall["teacher_symbolic_calls"]),
            "replay_success": int(overall["replay_success"]),
            "failure_examples": failures,
        },
        "inputs": {
            "manifest": str(manifest),
            "runtime_db": str(runtime_db),
            "policy_memory": str(policy_db),
            "ranker_dir": str(ranker_dir),
            "queries": [str(path) for path in query_paths],
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    _atomic_write(output, report)
    return report


__all__ = ["evaluate_action_ranker"]
