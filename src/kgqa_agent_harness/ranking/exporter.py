from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import heapq
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from ..agent.grounding import SlotRelationGrounder
from ..agent.models import QuerySketch, RelationOption, RelationSlot
from ..agent.policy import (
    cardinality_bucket,
    is_decision_call,
    is_relation_decision_call,
)
from ..executor import ToolPlanExecutor
from ..memory.builder import (
    _entity_constants,
    _iter_jsonl,
    _literal_constants,
    _replace_mentions,
)
from ..models import ToolPlan
from ..policy.actions import (
    JointActionEnumerator,
    joint_action_matches,
    normalize_value_type,
    predicted_slots_for_step,
    state_with_predicted_slot,
)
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
from ..policy.evaluation import _predicted_sketches, _public_topic_lookup
from ..policy.models import AgentStateSignature, JointAction, JointActionCandidate
from ..policy.retriever import PolicyMemoryRetriever
from ..store import CompactFreebaseStore
from .features import (
    StepMemoryFeatureIndex,
    build_action_features,
    feature_schema,
    relation_prefix,
)
from .models import RankingExportOptions, RankingValidationExportOptions


LOGGER = logging.getLogger(__name__)


class _ParquetSink:
    def __init__(self, path: Path, *, batch_size: int = 50_000) -> None:
        self.path = path
        self.batch_size = batch_size
        self.rows: list[dict[str, Any]] = []
        self.writer: pq.ParquetWriter | None = None
        self.count = 0

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        table = pa.Table.from_pylist(self.rows)
        if self.writer is None:
            self.writer = pq.ParquetWriter(
                self.path, table.schema, compression="zstd", use_dictionary=True
            )
        self.writer.write_table(table)
        self.count += len(self.rows)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        if self.writer is not None:
            self.writer.close()


def _stable_id(prefix: str, *values: object) -> str:
    payload = json.dumps(values, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _delexicalized_question(
    store: CompactFreebaseStore, row: dict[str, Any], plan_value: dict[str, Any]
) -> str:
    entity_ids = _entity_constants(plan_value)
    labels = store.labels(entity_ids)
    replacements = {
        entity_id: f"$ENTITY_{index}"
        for index, entity_id in enumerate(entity_ids)
    }
    graph = plan_value.get("query_graph") or {}
    node_labels = {
        str(node.get("value") or node.get("node_id") or ""): str(
            node.get("label") or ""
        )
        for node in graph.get("nodes", ())
    }
    for entity_id, placeholder in tuple(replacements.items()):
        for label in (labels.get(entity_id, ""), node_labels.get(entity_id, "")):
            if label and label != entity_id:
                replacements[label] = placeholder
    for value, _ in _literal_constants(plan_value, set(entity_ids)):
        replacements.setdefault(value, f"$VALUE_{sum(key.startswith('$VALUE_') for key in replacements.values())}")
    return _replace_mentions(str(row.get("question") or ""), replacements)


def _execution_rows(
    paths: Iterable[Path],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in paths:
        for _, row in _iter_jsonl(path):
            status = str(row.get("status") or row.get("execution", {}).get("status") or "")
            if status != "success":
                continue
            dataset = str(row.get("dataset") or "")
            parent = str(row.get("parent_sample_id") or row.get("sample_id") or "")
            fingerprint = str(row.get("plan_fingerprint") or "")
            if dataset and parent and fingerprint:
                rows[(dataset, parent, fingerprint)] = row
    return rows


def _load_options(connection: sqlite3.Connection, step_pk: int) -> tuple[RelationOption, ...]:
    rows = connection.execute(
        "SELECT ro.option_json,so.provenance,so.source_count,so.source_coverage,so.edge_count "
        "FROM state_option so JOIN relation_option ro ON ro.option_pk=so.option_pk "
        "WHERE so.step_pk=? ORDER BY ro.option_id",
        (step_pk,),
    ).fetchall()
    result: list[RelationOption] = []
    for row in rows:
        value = json.loads(str(row["option_json"]))
        value.update(
            {
                "provenance": str(row["provenance"]),
                "source_count": int(row["source_count"]),
                "source_coverage": float(row["source_coverage"]),
                "edge_count": int(row["edge_count"]),
            }
        )
        result.append(RelationOption.from_dict(value))
    return tuple(result)


def _grounding_map(
    slots: tuple[tuple[int, RelationSlot], ...], options: tuple[RelationOption, ...]
) -> dict[tuple[int, str], Any]:
    result: dict[tuple[int, str], Any] = {}
    grounder = SlotRelationGrounder()
    for rank, slot in slots:
        grounded = grounder.ground(slot, options, top_k=0)
        for candidate in grounded.candidates:
            result[(rank, candidate.option.option_id)] = candidate
    return result


def _candidate_is_hard(
    candidate: JointActionCandidate,
    gold: JointAction,
    *,
    candidate_id: str,
    heuristic_top: set[str],
    memory_top: set[str],
) -> bool:
    action = candidate.action
    option = candidate.relation_option
    gold_prefix = relation_prefix(gold.relation_path[0]) if gold.relation_path else ""
    candidate_prefix = relation_prefix(action.relation_path[0]) if action.relation_path else ""
    return bool(
        action.tool == gold.tool
        or (gold_prefix and candidate_prefix == gold_prefix)
        or (gold.target_type and action.target_type == gold.target_type)
        or (
            gold.value_type
            and normalize_value_type(action.value_type)
            == normalize_value_type(gold.value_type)
        )
        or (option and (option.output_kind == "cvt" or option.has_cvt))
        or candidate_id in heuristic_top
        or candidate_id in memory_top
    )


def _candidate_base_row(
    *,
    group_id: str,
    partition: str,
    dataset: str,
    candidate: JointActionCandidate,
    label: int,
    hard_negative: bool,
    selected: bool,
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "partition": partition,
        "dataset": dataset,
        "candidate_id": candidate.candidate_id,
        "option_id": candidate.relation_option.option_id if candidate.relation_option else "__none__",
        "action_json": json.dumps(candidate.action.to_dict(), sort_keys=True, separators=(",", ":")),
        "label": int(label),
        "hard_negative": bool(hard_negative),
        "selected_for_training": bool(selected),
    }


def _candidate_feature_row(
    *, base_row: dict[str, Any], features: Any
) -> dict[str, Any]:
    row = dict(base_row)
    row.update({f"n_{key}": float(features.numeric[key]) for key in sorted(features.numeric)})
    row.update({f"c_{key}": str(features.categorical[key]) for key in sorted(features.categorical)})
    return row


def _write_ranking_group(
    *,
    export_options: RankingExportOptions,
    group_sink: _ParquetSink,
    all_sink: _ParquetSink,
    train_sink: _ParquetSink,
    validation_sink: _ParquetSink,
    partition: str,
    dataset: str,
    parent: str,
    plan_fingerprint: str,
    plan_episode_id: str,
    step_episode_id: str,
    step_index: int,
    stored_question: str,
    state: AgentStateSignature,
    slots: tuple[tuple[int, RelationSlot], ...],
    options_values: tuple[RelationOption, ...],
    step_hits: tuple[Any, ...] | list[Any],
    gold: JointAction,
) -> dict[str, int]:
    group_started = time.perf_counter()
    candidates = JointActionEnumerator().enumerate(
        state,
        slots,
        options_values,
        memory_actions=(hit.action for hit in step_hits),
    )
    group_id = _stable_id(
        "group_", dataset, parent, plan_fingerprint, step_index
    )
    candidate_items = tuple((candidate, candidate.candidate_id) for candidate in candidates)
    enumeration_finished = time.perf_counter()
    grounding = _grounding_map(slots, options_values)
    memory_index = StepMemoryFeatureIndex(step_hits)
    labels = {
        candidate_id: int(joint_action_matches(candidate.action, gold))
        for candidate, candidate_id in candidate_items
    }
    positives = sum(labels.values())

    def heuristic_score(candidate: JointActionCandidate) -> float:
        grounded = grounding.get(
            (
                candidate.sketch_rank,
                candidate.relation_option.option_id
                if candidate.relation_option
                else "__none__",
            )
        )
        return float(grounded.total_score if grounded else 0.0)

    heuristic_top = {
        candidate_id
        for candidate, candidate_id in heapq.nsmallest(
            64,
            candidate_items,
            key=lambda item: (
                -heuristic_score(item[0]),
                item[1],
            ),
        )
    }
    memory_top = {
        candidate_id
        for candidate, candidate_id in heapq.nsmallest(
            64,
            candidate_items,
            key=lambda item: (
                -memory_index.proxy_score(item[0]),
                item[1],
            ),
        )
    }
    hard_ids = {
        candidate_id
        for candidate, candidate_id in candidate_items
        if not labels[candidate_id]
        and _candidate_is_hard(
            candidate,
            gold,
            candidate_id=candidate_id,
            heuristic_top=heuristic_top,
            memory_top=memory_top,
        )
    }
    ordinary = [
        candidate_id
        for _, candidate_id in candidate_items
        if not labels[candidate_id]
        and candidate_id not in hard_ids
    ]
    sample_count = min(export_options.max_ordinary_negatives, len(ordinary))
    sampled = set(
        heapq.nsmallest(
            sample_count,
            ordinary,
            key=lambda candidate_id: hashlib.sha256(
                f"{export_options.seed}:{group_id}:{candidate_id}".encode("utf-8")
            ).digest(),
        )
    )
    selected = {
        candidate_id
        for _, candidate_id in candidate_items
        if labels[candidate_id]
        or candidate_id in hard_ids
        or candidate_id in sampled
    }
    selection_finished = time.perf_counter()
    group_sink.append(
        {
            "group_id": group_id,
            "partition": partition,
            "dataset": dataset,
            "parent_sample_id": parent,
            "plan_episode_id": plan_episode_id,
            "step_episode_id": step_episode_id,
            "step_index": step_index,
            "delexicalized_question": stored_question,
            "state_json": json.dumps(
                replace(state, slot_phrase=stored_question).to_dict(),
                sort_keys=True,
                separators=(",", ":"),
            ),
            "gold_action_json": json.dumps(
                gold.to_dict(), sort_keys=True, separators=(",", ":")
            ),
            "candidate_count": len(candidates),
            "positive_count": positives,
            "training_eligible": bool(positives and partition == "train"),
            "failure_reason": "" if positives else "candidate_generation_miss",
        }
    )
    feature_candidates = 0
    for candidate, candidate_id in candidate_items:
        base_row = _candidate_base_row(
            group_id=group_id,
            partition=partition,
            dataset=dataset,
            candidate=candidate,
            label=labels[candidate_id],
            hard_negative=candidate_id in hard_ids,
            selected=candidate_id in selected,
        )
        all_sink.append(base_row)
        needs_features = bool(
            positives
            and (
                (partition == "train" and candidate_id in selected)
                or partition == "validation"
            )
        )
        if not needs_features:
            continue
        features = build_action_features(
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
            step_memory_index=memory_index,
        )
        row = _candidate_feature_row(base_row=base_row, features=features)
        feature_candidates += 1
        if partition == "train":
            train_sink.append(row)
        else:
            validation_sink.append(row)
    group_finished = time.perf_counter()
    return {
        "groups": 1,
        "candidate_generation_miss": int(not positives),
        "candidates_all": len(candidates),
        "candidates_train": len(selected) if positives and partition == "train" else 0,
        "candidates_validation": len(candidates)
        if positives and partition == "validation"
        else 0,
        "positive_candidates": positives,
        "feature_candidates": feature_candidates,
        "audit_only_candidates": len(candidates) - feature_candidates,
        "enumeration_milliseconds": int(
            (enumeration_finished - group_started) * 1000
        ),
        "selection_milliseconds": int(
            (selection_finished - enumeration_finished) * 1000
        ),
        "feature_write_milliseconds": int(
            (group_finished - selection_finished) * 1000
        ),
    }


def _export_validation_groups(
    *,
    export_options: RankingExportOptions,
    manifest: Path,
    runtime_db: Path,
    validation_paths: tuple[Path, ...],
    retriever: PolicyMemoryRetriever,
    group_sink: _ParquetSink,
    all_sink: _ParquetSink,
    train_sink: _ParquetSink,
    validation_sink: _ParquetSink,
    counts: Counter[str],
    datasets: Counter[str],
) -> None:
    if not validation_paths:
        return
    topic_cache: dict[
        tuple[str, str], dict[str, tuple[dict[str, Any], ...]]
    ] = {}
    with CompactFreebaseStore(runtime_db) as store:
        executor = ToolPlanExecutor(store)
        for validation_path in validation_paths:
            for line_number, row in _iter_jsonl(validation_path):
                if (
                    export_options.limit is not None
                    and counts["groups"] >= export_options.limit
                ):
                    return
                plan_value = row.get("tool_plan")
                if not isinstance(plan_value, dict) or not plan_value.get("calls"):
                    counts["validation_missing_plan"] += 1
                    continue
                execution = row.get("execution")
                execution_status = (
                    str(execution.get("status") or "")
                    if isinstance(execution, dict)
                    else ""
                )
                if execution_status != "success":
                    counts["validation_unsuccessful_execution"] += 1
                    if counts["validation_unsuccessful_execution"] <= 10:
                        LOGGER.warning(
                            "[ranking.validation] skipped unsuccessful execution "
                            "path=%s line=%d sample_id=%s status=%s",
                            validation_path,
                            line_number,
                            row.get("sample_id")
                            or row.get("parent_sample_id")
                            or "",
                            execution_status or "missing",
                        )
                    continue
                try:
                    source_plan = ToolPlan.from_dict(plan_value)
                    trace_by_call = _trace_by_call(row)
                except (KeyError, TypeError, ValueError) as exc:
                    counts["validation_invalid_source"] += 1
                    if counts["validation_invalid_source"] <= 10:
                        LOGGER.warning(
                            "[ranking.validation] skipped invalid source "
                            "path=%s line=%d sample_id=%s error=%s",
                            validation_path,
                            line_number,
                            row.get("sample_id")
                            or row.get("parent_sample_id")
                            or "",
                            exc,
                        )
                    continue
                plan, _ = executor._optimize_anchor_order(source_plan)
                if set(trace_by_call) != {call.call_id for call in plan.calls}:
                    counts["validation_trace_mismatch"] += 1
                    continue
                dataset = str(row.get("dataset") or plan.dataset)
                split = str(row.get("split") or plan.split)
                parent = str(
                    row.get("parent_sample_id") or row.get("sample_id") or ""
                )
                cache_key = (dataset, split)
                if cache_key not in topic_cache:
                    topic_cache[cache_key] = _public_topic_lookup(
                        manifest, dataset, split
                    )
                topics = topic_cache[cache_key].get(parent, ())
                question = str(row.get("question") or plan.question)
                stored_question = _delexicalized_question(store, row, plan_value)
                _, predictions, _ = _predicted_sketches(
                    question,
                    topics,
                    retriever,
                    top_k=export_options.plan_top_k,
                    candidate_pool=export_options.candidate_pool,
                    dataset_filter=(),
                    exclude_parent_ids=(),
                )
                bindings: dict[str, list[dict[str, Any]]] = {}
                slot_type_hints: dict[str, tuple[str, ...]] = {}
                slot_kinds: dict[str, tuple[str, ...]] = {}
                previous_relations: list[str] = []
                previous_tool = ""
                decision_index = 0
                symbolic_mode = False
                for call in plan.calls:
                    trace_step = trace_by_call[call.call_id]
                    if (
                        str(trace_step.get("status") or "") != "success"
                        or str(trace_step.get("tool") or "") != call.tool
                    ):
                        counts["validation_trace_mismatch"] += 1
                        break
                    trace_input_count = int(trace_step.get("input_count") or 0)
                    trace_output_count = int(trace_step.get("output_count") or 0)
                    source_ids = [] if symbolic_mode else _source_ids(call, bindings)
                    source_type_hints = tuple(
                        sorted(
                            {
                                type_id
                                for input_name in call.inputs
                                for type_id in slot_type_hints.get(input_name, ())
                            }
                        )
                    )
                    matched: RelationOption | None = None
                    if is_decision_call(call):
                        decision_index += 1
                        predicted_slots = predicted_slots_for_step(
                            predictions, decision_index, question
                        )
                        if is_relation_decision_call(call):
                            if symbolic_mode:
                                relation_options = _merge_schema_options(
                                    store, (), source_type_hints
                                )
                            else:
                                relation_options = _observe_options(
                                    store,
                                    call,
                                    source_ids,
                                    None,
                                    source_type_hints,
                                )
                            matched = _matching_option(call, relation_options)
                        else:
                            relation_options = ()
                        source_types = tuple(
                            sorted(
                                set(source_type_hints)
                                | {
                                    option.source_type
                                    for option in relation_options
                                    if option.source_type
                                }
                            )
                        )
                        prefixes = tuple(
                            sorted(
                                {
                                    relation.split(".", 1)[0]
                                    for option in relation_options
                                    for relation in option.relation_path
                                }
                            )
                        )
                        teacher_state = AgentStateSignature(
                            pattern=predictions[0].pattern if predictions else "unknown",
                            slot_id=predicted_slots[0][1].slot_id,
                            slot_role=predicted_slots[0][1].role,
                            slot_phrase=predicted_slots[0][1].phrase,
                            operator=predicted_slots[0][1].operator,
                            value_type=predicted_slots[0][1].value_type,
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
                                options=relation_options,
                                source_types=source_types,
                            ),
                        )
                        state = state_with_predicted_slot(
                            teacher_state, predictions, predicted_slots
                        )
                        step_hits = retriever.retrieve_steps(
                            question,
                            state,
                            top_k=export_options.step_memory_top_k,
                            candidate_pool=export_options.candidate_pool,
                            dataset_filter=(),
                            exclude_parent_ids=(),
                        )
                        gold = _joint_action(plan, call, matched)
                        group_counts = _write_ranking_group(
                            export_options=export_options,
                            group_sink=group_sink,
                            all_sink=all_sink,
                            train_sink=train_sink,
                            validation_sink=validation_sink,
                            partition="validation",
                            dataset=dataset,
                            parent=parent,
                            plan_fingerprint=str(row.get("plan_fingerprint") or ""),
                            plan_episode_id="",
                            step_episode_id="",
                            step_index=decision_index,
                            stored_question=stored_question,
                            state=state,
                            slots=predicted_slots,
                            options_values=relation_options,
                            step_hits=step_hits,
                            gold=gold,
                        )
                        counts.update(group_counts)
                        datasets[dataset] += 1
                        counts["validation_groups"] += 1
                        if (
                            export_options.progress_every > 0
                            and counts["validation_groups"]
                            % export_options.progress_every
                            == 0
                        ):
                            LOGGER.info(
                                "[ranking.validation] groups=%d candidate_miss=%d "
                                "candidates=%d skipped_unsuccessful=%d invalid=%d",
                                counts["validation_groups"],
                                counts["candidate_generation_miss"],
                                counts["candidates_validation"],
                                counts["validation_unsuccessful_execution"],
                                counts["validation_invalid_source"],
                            )
                        previous_relations.extend(gold.relation_path)
                        previous_tool = gold.tool
                    skip_materialization = symbolic_mode or bool(
                        trace_output_count > 10_000
                    )
                    if skip_materialization:
                        output_rows: list[dict[str, Any]] = []
                        symbolic_mode = True
                        counts["validation_symbolic_calls"] += 1
                    else:
                        output_rows = executor._run_call(call, bindings)
                        if len(output_rows) != trace_output_count:
                            counts["validation_replay_mismatch"] += 1
                            break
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
                    source_kinds = tuple(
                        sorted(
                            {
                                kind
                                for input_name in call.inputs
                                for kind in slot_kinds.get(input_name, ())
                            }
                        )
                    )
                    slot_kinds[call.output] = _output_kinds(
                        call, matched, source_kinds
                    )


def export_action_ranking_data(options: RankingExportOptions) -> dict[str, Any]:
    manifest = Path(options.manifest).expanduser().resolve()
    policy_db = Path(options.policy_memory).expanduser().resolve()
    execution_paths = tuple(Path(value).expanduser().resolve() for value in options.executions)
    validation_paths = tuple(
        Path(value).expanduser().resolve() for value in options.validation_executions
    )
    output_dir = Path(options.output_dir).expanduser().resolve()
    for path in (manifest, policy_db, *execution_paths, *validation_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not execution_paths:
        raise ValueError("at least one --execution is required")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    partial_dir = output_dir.with_name(output_dir.name + ".partial")
    if partial_dir.exists():
        raise FileExistsError(partial_dir)
    partial_dir.mkdir(parents=True)

    allowed = _execution_rows(execution_paths)
    counts: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    started = time.perf_counter()
    group_sink = _ParquetSink(partial_dir / "groups.parquet")
    all_sink = _ParquetSink(partial_dir / "candidates_all.parquet")
    train_sink = _ParquetSink(partial_dir / "candidates_train.parquet")
    validation_sink = _ParquetSink(partial_dir / "candidates_validation.parquet")
    try:
        with PolicyMemoryRetriever.open(policy_db) as retriever:
            connection = retriever.connection
            metadata = retriever.metadata()
            if metadata.get("schema_version") != "2":
                raise ValueError(
                    f"policy memory schema_version={metadata.get('schema_version')!r}; rebuild policy_v1 with schema 2"
                )
            topic_cache: dict[
                tuple[str, str], dict[str, tuple[dict[str, Any], ...]]
            ] = {}
            last_prediction_key: tuple[str, str, str] | None = None
            last_prediction: tuple[
                QuerySketch, list[QuerySketch], list[dict[str, Any]]
            ] | None = None
            plans = connection.execute(
                "SELECT * FROM plan_episode ORDER BY dataset,parent_sample_id,plan_fingerprint"
            )
            stop = False
            for plan_row in plans:
                key = (
                    str(plan_row["dataset"]),
                    str(plan_row["parent_sample_id"]),
                    str(plan_row["plan_fingerprint"]),
                )
                execution_row = allowed.get(key)
                if execution_row is None:
                    counts["not_in_requested_executions"] += 1
                    continue
                partition = "train"
                stored_question = str(plan_row["delexicalized_question"])
                parent = str(plan_row["parent_sample_id"])
                dataset = str(plan_row["dataset"])
                split = str(execution_row.get("split") or plan_row["split"])
                cache_key = (dataset, split)
                if cache_key not in topic_cache:
                    topic_cache[cache_key] = _public_topic_lookup(
                        manifest, dataset, split
                    )
                topics = topic_cache[cache_key].get(parent, ())
                question = str(execution_row.get("question") or stored_question)
                prediction_key = (dataset, parent, question)
                predicted = (
                    last_prediction
                    if prediction_key == last_prediction_key
                    else None
                )
                if predicted is None:
                    retrieval_started = time.perf_counter()
                    predicted = _predicted_sketches(
                        question,
                        topics,
                        retriever,
                        top_k=options.plan_top_k,
                        candidate_pool=options.candidate_pool,
                        dataset_filter=(),
                        exclude_parent_ids=(parent,),
                    )
                    counts["plan_retrieval_milliseconds"] += int(
                        (time.perf_counter() - retrieval_started) * 1000
                    )
                    last_prediction_key = prediction_key
                    last_prediction = predicted
                else:
                    counts["plan_retrieval_cache_hits"] += 1
                _, predictions, _ = predicted
                step_rows = connection.execute(
                    "SELECT * FROM step_episode WHERE plan_episode_id=? ORDER BY step_index",
                    (str(plan_row["episode_id"]),),
                ).fetchall()
                for step_row in step_rows:
                    teacher_state = AgentStateSignature.from_dict(
                        json.loads(str(step_row["state_json"]))
                    )
                    step_index = int(step_row["step_index"])
                    slots = predicted_slots_for_step(predictions, step_index, question)
                    state = state_with_predicted_slot(teacher_state, predictions, slots)
                    option_started = time.perf_counter()
                    options_values = _load_options(connection, int(step_row["step_pk"]))
                    counts["option_load_milliseconds"] += int(
                        (time.perf_counter() - option_started) * 1000
                    )
                    retrieval_started = time.perf_counter()
                    step_hits = retriever.retrieve_steps(
                        question,
                        state,
                        top_k=options.step_memory_top_k,
                        candidate_pool=options.candidate_pool,
                        dataset_filter=(),
                        exclude_parent_ids=(parent,),
                    )
                    counts["step_retrieval_milliseconds"] += int(
                        (time.perf_counter() - retrieval_started) * 1000
                    )
                    gold = JointAction.from_dict(json.loads(str(step_row["action_json"])))
                    group_counts = _write_ranking_group(
                        export_options=options,
                        group_sink=group_sink,
                        all_sink=all_sink,
                        train_sink=train_sink,
                        validation_sink=validation_sink,
                        partition=partition,
                        dataset=dataset,
                        parent=parent,
                        plan_fingerprint=str(plan_row["plan_fingerprint"]),
                        plan_episode_id=str(plan_row["episode_id"]),
                        step_episode_id=str(step_row["episode_id"]),
                        step_index=step_index,
                        stored_question=stored_question,
                        state=state,
                        slots=slots,
                        options_values=options_values,
                        step_hits=step_hits,
                        gold=gold,
                    )
                    counts.update(group_counts)
                    datasets[dataset] += 1
                    if options.limit is not None and counts["groups"] >= options.limit:
                        stop = True
                        break
                    if options.progress_every > 0 and counts["groups"] % options.progress_every == 0:
                        elapsed = time.perf_counter() - started
                        LOGGER.info(
                            "[ranking.export] groups=%d candidate_miss=%d candidates=%d "
                            "feature_candidates=%d audit_only=%d rate=%.1f_candidates/s "
                            "elapsed=%.1fs",
                            counts["groups"],
                            counts["candidate_generation_miss"],
                            counts["candidates_all"],
                            counts["feature_candidates"],
                            counts["audit_only_candidates"],
                            counts["candidates_all"] / elapsed if elapsed else 0.0,
                            elapsed,
                        )
                if stop:
                    break
            if validation_paths and not stop:
                runtime_value = str(metadata.get("runtime_db") or "")
                if not runtime_value:
                    raise ValueError(
                        "policy memory metadata does not identify its runtime database"
                    )
                runtime_db = Path(runtime_value).expanduser().resolve()
                if not runtime_db.is_file():
                    raise FileNotFoundError(runtime_db)
                _export_validation_groups(
                    export_options=options,
                    manifest=manifest,
                    runtime_db=runtime_db,
                    validation_paths=validation_paths,
                    retriever=retriever,
                    group_sink=group_sink,
                    all_sink=all_sink,
                    train_sink=train_sink,
                    validation_sink=validation_sink,
                    counts=counts,
                    datasets=datasets,
                )
    finally:
        group_sink.close()
        all_sink.close()
        train_sink.close()
        validation_sink.close()

    report = {
        "schema_version": "2",
        "policy_memory": str(policy_db),
        "manifest": str(manifest),
        "executions": [str(path) for path in execution_paths],
        "validation_executions": [str(path) for path in validation_paths],
        "input_hashes": {
            str(path): _file_sha256(path) for path in (*execution_paths, *validation_paths)
        },
        "counts": dict(counts),
        "dataset_groups": dict(sorted(datasets.items())),
        "candidate_generation_coverage": (
            1.0 - counts["candidate_generation_miss"] / counts["groups"]
            if counts["groups"]
            else 0.0
        ),
        "sampling": {
            "max_ordinary_negatives": options.max_ordinary_negatives,
            "hard_negative_top_k": 64,
            "seed": options.seed,
        },
        "artifact_views": {
            "candidates_all.parquet": "compact complete action audit without model features",
            "candidates_train.parquet": "sampled training candidates with full model features",
            "candidates_validation.parquet": "complete eligible validation candidates with full model features",
        },
        "phase_seconds": {
            "plan_retrieval": round(
                counts["plan_retrieval_milliseconds"] / 1000.0, 3
            ),
            "step_retrieval": round(
                counts["step_retrieval_milliseconds"] / 1000.0, 3
            ),
            "option_load": round(
                counts["option_load_milliseconds"] / 1000.0, 3
            ),
            "enumeration": round(counts["enumeration_milliseconds"] / 1000.0, 3),
            "selection": round(counts["selection_milliseconds"] / 1000.0, 3),
            "feature_and_write": round(
                counts["feature_write_milliseconds"] / 1000.0, 3
            ),
        },
        "feature_schema": feature_schema(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (partial_dir / "feature_schema.json").write_text(
        json.dumps(feature_schema(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (partial_dir / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    partial_dir.replace(output_dir)
    return report



def export_action_ranking_validation(
    options: RankingValidationExportOptions,
) -> dict[str, Any]:
    """Rebuild validation ranking artifacts without replaying train groups."""

    manifest = Path(options.manifest).expanduser().resolve()
    policy_db = Path(options.policy_memory).expanduser().resolve()
    validation_paths = tuple(
        Path(value).expanduser().resolve()
        for value in options.validation_executions
    )
    output_dir = Path(options.output_dir).expanduser().resolve()
    for source_path in (manifest, policy_db, *validation_paths):
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
    if not validation_paths:
        raise ValueError("at least one --validation-execution is required")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    partial_dir = output_dir.with_name(output_dir.name + ".partial")
    if partial_dir.exists():
        raise FileExistsError(partial_dir)
    partial_dir.mkdir(parents=True)

    export_options = RankingExportOptions(
        manifest=str(manifest),
        policy_memory=str(policy_db),
        executions=(),
        validation_executions=tuple(str(item) for item in validation_paths),
        output_dir=str(output_dir),
        plan_top_k=options.plan_top_k,
        candidate_pool=options.candidate_pool,
        step_memory_top_k=options.step_memory_top_k,
        max_ordinary_negatives=0,
        seed=options.seed,
        progress_every=options.progress_every,
        limit=options.limit,
    )
    counts: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    started = time.perf_counter()
    group_sink = _ParquetSink(partial_dir / "groups.parquet")
    all_sink = _ParquetSink(partial_dir / "candidates_all.parquet")
    train_sink = _ParquetSink(partial_dir / "candidates_train.parquet")
    validation_sink = _ParquetSink(
        partial_dir / "candidates_validation.parquet"
    )
    try:
        with PolicyMemoryRetriever.open(policy_db) as retriever:
            metadata = retriever.metadata()
            if metadata.get("schema_version") != "2":
                raise ValueError(
                    "validation recovery requires policy memory schema 2"
                )
            runtime_value = str(metadata.get("runtime_db") or "")
            runtime_db = Path(runtime_value).expanduser().resolve()
            if not runtime_db.is_file():
                raise FileNotFoundError(runtime_db)
            _export_validation_groups(
                export_options=export_options,
                manifest=manifest,
                runtime_db=runtime_db,
                validation_paths=validation_paths,
                retriever=retriever,
                group_sink=group_sink,
                all_sink=all_sink,
                train_sink=train_sink,
                validation_sink=validation_sink,
                counts=counts,
                datasets=datasets,
            )
    finally:
        group_sink.close()
        all_sink.close()
        train_sink.close()
        validation_sink.close()

    if not (partial_dir / "candidates_validation.parquet").is_file():
        raise ValueError("validation export produced no eligible candidates")
    report = {
        "schema_version": "2",
        "mode": "validation_only_recovery",
        "policy_memory": str(policy_db),
        "manifest": str(manifest),
        "validation_executions": [str(item) for item in validation_paths],
        "input_hashes": {
            str(item): _file_sha256(item) for item in validation_paths
        },
        "counts": dict(counts),
        "dataset_groups": dict(sorted(datasets.items())),
        "candidate_generation_coverage": (
            1.0 - counts["candidate_generation_miss"] / counts["groups"]
            if counts["groups"]
            else 0.0
        ),
        "feature_schema": feature_schema(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (partial_dir / "feature_schema.json").write_text(
        json.dumps(feature_schema(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (partial_dir / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    partial_dir.replace(output_dir)
    return report


__all__ = [
    "export_action_ranking_data",
    "export_action_ranking_validation",
]
