from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterable

from ..agent.models import RelationOption
from ..agent.policy import (
    cardinality_bucket,
    compile_plan_query_sketch,
    directions_for_call,
    is_decision_call,
    is_relation_decision_call,
    planner_safe_sketch,
    relation_path_for_call,
    slot_role_for_call,
)
from ..executor import ToolPlanExecutor
from ..memory.builder import _iter_jsonl
from ..models import ToolCall, ToolPlan
from ..store import CompactFreebaseStore
from ..store.compact import normalize_text
from .models import (
    AgentStateSignature,
    JointAction,
    PlanMemoryEpisode,
    PolicyMemoryBuildOptions,
    PostconditionSummary,
    StepMemoryEpisode,
)


LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "2"

_DATE_VALUE_RE = re.compile(r"^-?\d{4}(?:-\d{2}(?:-\d{2})?)?(?:T.*)?$")


def _hash_id(prefix: str, *values: str) -> str:
    return prefix + hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()[:24]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trusted_rows(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return {
            (
                str(row["dataset"]),
                str(row["parent_sample_id"]),
                str(row["plan_fingerprint"]),
            ): dict(row)
            for row in connection.execute(
                "SELECT episode_id,dataset,split,sample_id,parent_sample_id,question,"
                "normalized_question,delexicalized_question,planner_json,plan_fingerprint "
                "FROM episode ORDER BY episode_pk"
            )
        }
    finally:
        connection.close()


def _memory_metadata(path: Path) -> dict[str, str]:
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return {
            str(row["key"]): str(row["value"])
            for row in connection.execute(
                "SELECT key,value FROM metadata ORDER BY key"
            )
        }
    finally:
        connection.close()


def _source_ids(call: ToolCall, slots: dict[str, list[dict[str, Any]]]) -> list[str]:
    if not call.inputs:
        return []
    source_variable = str(
        call.arguments.get("source_variable")
        or call.arguments.get("variable")
        or call.arguments.get("head_variable")
        or ""
    )
    values: list[str] = []
    for input_name in call.inputs:
        for row in slots.get(input_name, []):
            if source_variable and row.get(source_variable):
                values.append(str(row[source_variable]))
    return list(dict.fromkeys(values))


def _source_kinds(call: ToolCall, slots: dict[str, list[dict[str, Any]]]) -> tuple[str, ...]:
    kinds: set[str] = set()
    for input_name in call.inputs:
        for row in slots.get(input_name, []):
            for key, value in row.items():
                if str(key).startswith("_") or value is None or value == "":
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    kinds.add("number")
                    continue
                text = str(value)
                if text.startswith(("m.", "g.")):
                    kinds.add("entity")
                elif _DATE_VALUE_RE.match(text):
                    kinds.add("date")
                else:
                    kinds.add("literal")
    return tuple(sorted(kinds))


def _output_kinds(
    call: ToolCall,
    matched: RelationOption | None,
    source_kinds: tuple[str, ...],
) -> tuple[str, ...]:
    if matched is not None and matched.output_kind:
        return (matched.output_kind,)
    if call.tool == "seed_entity":
        return ("entity",)
    if call.tool in {"seed_literal", "expand_literal", "count"}:
        return ("literal",)
    if call.tool in {
        "filter_by_entity",
        "filter_by_literal",
        "filter_by_time",
        "filter_by_type",
        "filter_not_equal_variable",
        "project",
        "union",
        "join",
    }:
        return source_kinds
    return source_kinds


def _trace_sample_types(
    store: CompactFreebaseStore, trace_step: dict[str, Any]
) -> tuple[str, ...]:
    entity_ids = sorted(
        {
            str(value)
            for sample in trace_step.get("samples", ())
            if isinstance(sample, dict)
            for key, value in sample.items()
            if not str(key).startswith("_")
            and str(value).startswith(("m.", "g."))
        }
    )
    if not entity_ids:
        return ()
    return tuple(
        sorted(
            {
                str(row["type_id"])
                for row in store.get_entity_types(entity_ids).binding_rows
                if row.get("type_id")
            }
        )
    )


def _trace_by_call(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    execution = row.get("execution")
    if not isinstance(execution, dict) or execution.get("status") != "success":
        raise ValueError("trusted policy source must contain a successful execution")
    trace = execution.get("trace")
    if not isinstance(trace, list) or not trace:
        raise ValueError("trusted policy source has no execution trace")
    result: dict[str, dict[str, Any]] = {}
    for value in trace:
        if not isinstance(value, dict):
            raise ValueError("execution trace contains a non-object step")
        call_id = str(value.get("call_id") or "")
        if not call_id or call_id == "__anchor_optimizer__":
            continue
        if call_id in result:
            raise ValueError(f"duplicate execution trace call: {call_id}")
        result[call_id] = value
    return result


def _mediator_source(store: CompactFreebaseStore, source_types: tuple[str, ...]) -> bool:
    if not source_types:
        return False
    placeholders = ",".join("?" for _ in source_types)
    row = store.connection.execute(
        f"SELECT 1 FROM truth.type_schema WHERE type_key IN ({placeholders}) "
        "AND is_mediator=1 LIMIT 1",
        source_types,
    ).fetchone()
    return row is not None


def _decision_stage(
    store: CompactFreebaseStore,
    *,
    relation_decision: bool,
    options: tuple[RelationOption, ...],
    source_types: tuple[str, ...],
) -> str:
    if not relation_decision:
        return "structural"
    if options and all(
        option.provenance == "schema_optional_option" for option in options
    ):
        return "schema_optional"
    if _mediator_source(store, source_types):
        return "cvt_field"
    output_kinds = {option.output_kind for option in options}
    if output_kinds == {"cvt"}:
        return "cvt_entry"
    if output_kinds == {"literal"}:
        return "literal"
    return "direct"


def _schema_options_for_global_call(
    store: CompactFreebaseStore, call: ToolCall
) -> tuple[RelationOption, ...]:
    required_type = str(call.arguments.get("required_type") or call.arguments.get("type_id") or "")
    if not required_type or call.tool not in {"seed_literal", "argmax_by_type", "argmin_by_type"}:
        return ()
    return _schema_literal_options_for_type(store, required_type)


def _schema_direct_literal_options(
    store: CompactFreebaseStore, compatible_types: tuple[str, ...]
) -> tuple[RelationOption, ...]:
    placeholders = ",".join("?" for _ in compatible_types)
    rows = store.connection.execute(
        "SELECT rs.relation,rs.name,rs.schema_type_key,rs.expected_type_key,"
        "COALESCE(st.literal_edge_count,0) literal_edge_count "
        "FROM truth.relation_schema rs LEFT JOIN relation_stats st "
        "ON st.relation_id=rs.relation_id "
        f"WHERE rs.schema_type_key IN ({placeholders}) "
        "AND COALESCE(st.literal_edge_count,0)>0 "
        "ORDER BY rs.relation",
        compatible_types,
    ).fetchall()
    return tuple(
        RelationOption(
            option_id=RelationOption.make_id(
                (str(row["relation"]),),
                ("forward",),
                "literal",
                _schema_value_type(str(row["expected_type_key"] or "")),
            ),
            relation_path=(str(row["relation"]),),
            directions=("forward",),
            relation_names=(str(row["name"] or row["relation"]),),
            output_kind="literal",
            source_type=str(row["schema_type_key"] or ""),
            target_type=str(row["expected_type_key"] or ""),
            value_type=_schema_value_type(str(row["expected_type_key"] or "")),
            edge_count=int(row["literal_edge_count"]),
            provenance="schema_global_option",
        )
        for row in rows
    )


def _observe_options(
    store: CompactFreebaseStore,
    call: ToolCall,
    source_ids: list[str],
    observation_cache: "_ObservationCache | None" = None,
    source_type_hints: tuple[str, ...] = (),
) -> tuple[RelationOption, ...]:
    if source_ids:
        observed = (
            observation_cache.observe(store, source_ids, source_type_hints)
            if observation_cache is not None
            else _observe_live_options(store, source_ids)
        )
    else:
        observed = _schema_options_for_global_call(store, call)
    effective_types = tuple(
        sorted(
            set(source_type_hints)
            | {option.source_type for option in observed if option.source_type}
        )
    )
    return _merge_schema_options(store, observed, effective_types)


def _observe_live_options(
    store: CompactFreebaseStore, source_ids: list[str]
) -> tuple[RelationOption, ...]:
    existing = sorted(store.existing_entity_ids(source_ids))
    if not existing:
        return ()
    return tuple(
        RelationOption.from_dict(row)
        for row in store.observe_relation_options(
            existing, include_cvt_paths=False
        ).binding_rows
    )


def _schema_value_type(expected_type: str) -> str:
    value = expected_type.casefold()
    if any(token in value for token in ("date", "time", "year")):
        return "date"
    if any(token in value for token in ("int", "float", "number", "decimal")):
        return "number"
    return "string"


def _schema_compatible_types(
    store: CompactFreebaseStore,
    source_types: tuple[str, ...],
    *,
    include_empirical_supertypes: bool = False,
) -> tuple[str, ...]:
    """Return schema domains that are valid for every source-type instance.

    Freebase's explicit ``type_parent`` relation is incomplete for several
    GrailQA types.  The compact truth database still preserves the original
    multi-type memberships, so a type shared by every instance is a safe
    schema-level implication for relation observation.  This is used only to
    enumerate candidates; it does not create ontology facts.
    """

    requested = tuple(sorted({value for value in source_types if value}))
    if not requested:
        return ()
    cache = getattr(store, "_policy_schema_compatible_type_cache", None)
    if cache is None:
        cache = {}
        setattr(store, "_policy_schema_compatible_type_cache", cache)
    key = (requested, bool(include_empirical_supertypes))
    cached = cache.get(key)
    if cached is not None:
        return cached

    compatible: set[str] = set(requested)
    for type_key in requested:
        rows = store.connection.execute(
            "WITH RECURSIVE accepted(type_id,type_key) AS ("
            "SELECT type_id,type_key FROM truth.type_schema WHERE type_key=? "
            "UNION "
            "SELECT parent.type_id,parent.type_key FROM accepted a "
            "JOIN truth.type_parent tp ON tp.child_type_id=a.type_id "
            "JOIN truth.type_schema parent ON parent.type_id=tp.parent_type_id) "
            "SELECT type_key FROM accepted",
            (type_key,),
        ).fetchall()
        compatible.update(str(row["type_key"]) for row in rows)
        if not include_empirical_supertypes:
            continue
        rows = store.connection.execute(
            "WITH required AS ("
            "SELECT type_id FROM truth.type_schema WHERE type_key=?), "
            "first_instance AS ("
            "SELECT MIN(et.node_id) node_id FROM truth.entity_type et "
            "JOIN required r ON r.type_id=et.type_id), "
            "candidates AS ("
            "SELECT et.type_id FROM truth.entity_type et "
            "JOIN first_instance first ON first.node_id=et.node_id) "
            "SELECT related.type_key FROM candidates candidate "
            "JOIN truth.type_schema related ON related.type_id=candidate.type_id "
            "WHERE NOT EXISTS ("
            "SELECT 1 FROM truth.entity_type base "
            "JOIN required r ON r.type_id=base.type_id "
            "WHERE NOT EXISTS ("
            "SELECT 1 FROM truth.entity_type member "
            "WHERE member.node_id=base.node_id "
            "AND member.type_id=candidate.type_id))",
            (type_key,),
        ).fetchall()
        compatible.update(str(row["type_key"]) for row in rows)
    result = tuple(sorted(compatible))
    cache[key] = result
    return result


def _schema_literal_options_for_type(
    store: CompactFreebaseStore, required_type: str
) -> tuple[RelationOption, ...]:
    compatible_types = _schema_compatible_types(
        store,
        (required_type,),
        include_empirical_supertypes=True,
    )
    if not compatible_types:
        return ()
    options = list(_schema_direct_literal_options(store, compatible_types))
    placeholders = ",".join("?" for _ in compatible_types)
    rows = store.connection.execute(
        "SELECT first.relation first_relation,first.name first_name,"
        "first.schema_type_key source_type,first.expected_type_key cvt_type,"
        "second.relation second_relation,second.name second_name,"
        "second.expected_type_key value_type,"
        "COALESCE(first_stats.entity_edge_count,0) first_edges,"
        "COALESCE(second_stats.literal_edge_count,0) second_edges "
        "FROM truth.relation_schema first "
        "JOIN truth.type_schema mediator "
        "ON mediator.type_key=first.expected_type_key AND mediator.is_mediator=1 "
        "JOIN truth.relation_schema second "
        "ON second.schema_type_key=mediator.type_key "
        "LEFT JOIN relation_stats first_stats "
        "ON first_stats.relation_id=first.relation_id "
        "LEFT JOIN relation_stats second_stats "
        "ON second_stats.relation_id=second.relation_id "
        f"WHERE first.schema_type_key IN ({placeholders}) "
        "AND COALESCE(first_stats.entity_edge_count,0)>0 "
        "AND COALESCE(second_stats.literal_edge_count,0)>0 "
        "ORDER BY first.relation,second.relation",
        compatible_types,
    ).fetchall()
    for row in rows:
        relation_path = (
            str(row["first_relation"]),
            str(row["second_relation"]),
        )
        value_type = _schema_value_type(str(row["value_type"] or ""))
        options.append(
            RelationOption(
                option_id=RelationOption.make_id(
                    relation_path,
                    ("forward", "forward"),
                    "literal",
                    value_type,
                ),
                relation_path=relation_path,
                directions=("forward", "forward"),
                relation_names=(
                    str(row["first_name"] or row["first_relation"]),
                    str(row["second_name"] or row["second_relation"]),
                ),
                output_kind="literal",
                source_type=str(row["source_type"] or ""),
                target_type=str(row["value_type"] or ""),
                value_type=value_type,
                has_cvt=True,
                edge_count=min(int(row["first_edges"]), int(row["second_edges"])),
                provenance="schema_global_option",
            )
        )
    return tuple(
        sorted(
            {option.option_id: option for option in options}.values(),
            key=lambda option: option.option_id,
        )
    )


def _schema_options_for_source_types(
    store: CompactFreebaseStore,
    source_types: tuple[str, ...],
    *,
    include_empirical_supertypes: bool = False,
) -> tuple[RelationOption, ...]:
    values = _schema_compatible_types(
        store,
        source_types,
        include_empirical_supertypes=include_empirical_supertypes,
    )
    if not values:
        return ()
    placeholders = ",".join("?" for _ in values)
    rows = store.connection.execute(
        "SELECT rs.relation,rs.name,rs.schema_type_key,rs.expected_type_key,"
        "COALESCE(st.entity_edge_count,0) entity_edge_count,"
        "COALESCE(st.literal_edge_count,0) literal_edge_count,"
        "COALESCE(source_schema.is_mediator,0) source_is_mediator,"
        "COALESCE(target_schema.is_mediator,0) target_is_mediator "
        "FROM truth.relation_schema rs "
        "LEFT JOIN relation_stats st ON st.relation_id=rs.relation_id "
        "LEFT JOIN truth.type_schema source_schema "
        "ON source_schema.type_key=rs.schema_type_key "
        "LEFT JOIN truth.type_schema target_schema "
        "ON target_schema.type_key=rs.expected_type_key "
        f"WHERE rs.schema_type_key IN ({placeholders}) "
        f"OR rs.expected_type_key IN ({placeholders}) "
        "ORDER BY rs.relation",
        (*values, *values),
    ).fetchall()
    options: list[RelationOption] = []
    for row in rows:
        relation = str(row["relation"])
        name = str(row["name"] or relation)
        schema_type = str(row["schema_type_key"] or "")
        expected_type = str(row["expected_type_key"] or "")
        entity_count = int(row["entity_edge_count"])
        literal_count = int(row["literal_edge_count"])
        if schema_type in values and entity_count:
            output_kind = "cvt" if bool(row["target_is_mediator"]) else "entity"
            options.append(
                RelationOption(
                    option_id=RelationOption.make_id(
                        (relation,), ("forward",), output_kind
                    ),
                    relation_path=(relation,),
                    directions=("forward",),
                    relation_names=(name,),
                    output_kind=output_kind,
                    source_type=schema_type,
                    target_type=expected_type,
                    edge_count=entity_count,
                    provenance="schema_large_set_option",
                )
            )
        if schema_type in values and literal_count:
            value_type = _schema_value_type(expected_type)
            options.append(
                RelationOption(
                    option_id=RelationOption.make_id(
                        (relation,), ("forward",), "literal", value_type
                    ),
                    relation_path=(relation,),
                    directions=("forward",),
                    relation_names=(name,),
                    output_kind="literal",
                    source_type=schema_type,
                    target_type=expected_type,
                    value_type=value_type,
                    edge_count=literal_count,
                    provenance="schema_large_set_option",
                )
            )
        if expected_type in values and entity_count:
            output_kind = "cvt" if bool(row["source_is_mediator"]) else "entity"
            options.append(
                RelationOption(
                    option_id=RelationOption.make_id(
                        (relation,), ("reverse",), output_kind
                    ),
                    relation_path=(relation,),
                    directions=("reverse",),
                    relation_names=(name,),
                    output_kind=output_kind,
                    source_type=expected_type,
                    target_type=schema_type,
                    edge_count=entity_count,
                    provenance="schema_large_set_option",
                )
            )
    return tuple(
        sorted(
            {option.option_id: option for option in options}.values(),
            key=lambda option: option.option_id,
        )
    )


def _merge_schema_options(
    store: CompactFreebaseStore,
    observed: tuple[RelationOption, ...],
    source_types: tuple[str, ...],
) -> tuple[RelationOption, ...]:
    values = {
        (option.relation_path, option.directions, option.output_kind): option
        for option in observed
    }
    for option in _schema_options_for_source_types(store, source_types):
        key = (option.relation_path, option.directions, option.output_kind)
        values.setdefault(
            key,
            replace(
                option,
                source_count=0,
                source_coverage=0.0,
                edge_count=0,
                provenance="schema_optional_option",
            ),
        )
    return tuple(sorted(values.values(), key=lambda option: option.option_id))


class _ObservationCache:
    def __init__(self, max_size: int, live_max_sources: int) -> None:
        self.max_size = max(0, int(max_size))
        self.live_max_sources = max(0, int(live_max_sources))
        self.values: OrderedDict[str, tuple[RelationOption, ...]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.schema_fallbacks = 0

    def observe(
        self,
        store: CompactFreebaseStore,
        source_ids: list[str],
        source_type_hints: tuple[str, ...] = (),
    ) -> tuple[RelationOption, ...]:
        if (
            self.live_max_sources
            and len(source_ids) > self.live_max_sources
            and source_type_hints
        ):
            key = "schema:" + hashlib.sha256(
                "\0".join(sorted(set(source_type_hints))).encode("utf-8")
            ).hexdigest()
            cached = self.values.get(key)
            if cached is not None:
                self.hits += 1
                self.values.move_to_end(key)
                return cached
            self.misses += 1
            self.schema_fallbacks += 1
            observed = _schema_options_for_source_types(
                store,
                source_type_hints,
                include_empirical_supertypes=True,
            )
            if observed and self.max_size:
                self.values[key] = observed
                self.values.move_to_end(key)
            return observed
        normalized = tuple(sorted(set(source_ids)))
        key = hashlib.sha256("\0".join(normalized).encode("utf-8")).hexdigest()
        cached = self.values.get(key)
        if cached is not None:
            self.hits += 1
            self.values.move_to_end(key)
            return cached
        self.misses += 1
        observed = _observe_live_options(store, list(normalized))
        if self.max_size:
            self.values[key] = observed
            self.values.move_to_end(key)
            while len(self.values) > self.max_size:
                self.values.popitem(last=False)
        return observed


def _matching_option(
    call: ToolCall, options: Iterable[RelationOption]
) -> RelationOption | None:
    path = relation_path_for_call(call)
    directions = directions_for_call(call)
    return next(
        (
            option
            for option in options
            if option.relation_path == path and option.directions == directions
        ),
        None,
    )


def _canonical_tool(call: ToolCall, option: RelationOption | None) -> str:
    if call.tool == "expand_auto":
        return "expand_literal" if option and option.output_kind == "literal" else "expand_forward"
    if call.tool == "join":
        return "intersect"
    return call.tool


def _joint_action(
    plan: ToolPlan, call: ToolCall, option: RelationOption | None
) -> JointAction:
    return JointAction(
        tool=_canonical_tool(call, option),
        slot_role=slot_role_for_call(plan, call),
        relation_path=relation_path_for_call(call),
        directions=directions_for_call(call),
        operator=str(call.operator or ""),
        value_type=str(call.value_type or ""),
        output_kind=option.output_kind if option else "",
        target_type=(
            option.target_type
            if option
            else str(call.arguments.get("type_id") or call.arguments.get("required_type") or "")
        ),
        allow_missing=bool(call.arguments.get("allow_missing", False)),
    )


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS build_progress(
          source_path TEXT NOT NULL,line_number INTEGER NOT NULL,status TEXT NOT NULL,
          PRIMARY KEY(source_path,line_number)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS plan_episode(
          plan_pk INTEGER PRIMARY KEY,
          episode_id TEXT NOT NULL UNIQUE,
          trusted_episode_id TEXT NOT NULL,
          dataset TEXT NOT NULL,split TEXT NOT NULL,sample_id TEXT NOT NULL,
          parent_sample_id TEXT NOT NULL,question TEXT NOT NULL,
          normalized_question TEXT NOT NULL,delexicalized_question TEXT NOT NULL,
          plan_fingerprint TEXT NOT NULL,pattern TEXT NOT NULL,sketch_json TEXT NOT NULL,
          UNIQUE(dataset,parent_sample_id,plan_fingerprint)
        );
        CREATE TABLE IF NOT EXISTS step_episode(
          step_pk INTEGER PRIMARY KEY,
          episode_id TEXT NOT NULL UNIQUE,
          plan_episode_id TEXT NOT NULL,trusted_episode_id TEXT NOT NULL,
          dataset TEXT NOT NULL,parent_sample_id TEXT NOT NULL,
          question TEXT NOT NULL,delexicalized_question TEXT NOT NULL,
          step_index INTEGER NOT NULL,state_id TEXT NOT NULL,slot_role TEXT NOT NULL,
          operator TEXT NOT NULL,value_type TEXT NOT NULL,cardinality_bucket TEXT NOT NULL,
          input_arity INTEGER NOT NULL,source_kinds TEXT NOT NULL,
          previous_tool TEXT NOT NULL,decision_stage TEXT NOT NULL,
          state_json TEXT NOT NULL,slot_json TEXT NOT NULL,action_id TEXT NOT NULL,
          action_json TEXT NOT NULL,postcondition_json TEXT NOT NULL,
          observed_option_count INTEGER NOT NULL,gold_option_provenance TEXT NOT NULL,
          UNIQUE(plan_episode_id,step_index)
        );
        CREATE TABLE IF NOT EXISTS relation_option(
          option_pk INTEGER PRIMARY KEY,option_id TEXT NOT NULL UNIQUE,
          relation_path TEXT NOT NULL,directions TEXT NOT NULL,output_kind TEXT NOT NULL,
          value_type TEXT NOT NULL,option_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS state_option(
          step_pk INTEGER NOT NULL,option_pk INTEGER NOT NULL,
          provenance TEXT NOT NULL,source_count INTEGER NOT NULL,
          source_coverage REAL NOT NULL,edge_count INTEGER NOT NULL,is_gold INTEGER NOT NULL,
          PRIMARY KEY(step_pk,option_pk)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS step_source_type(
          step_pk INTEGER NOT NULL,type_id TEXT NOT NULL,
          PRIMARY KEY(step_pk,type_id)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS step_previous_relation(
          step_pk INTEGER NOT NULL,relation TEXT NOT NULL,
          PRIMARY KEY(step_pk,relation)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS idx_plan_parent ON plan_episode(dataset,parent_sample_id);
        CREATE INDEX IF NOT EXISTS idx_plan_pattern ON plan_episode(pattern,plan_pk);
        CREATE INDEX IF NOT EXISTS idx_step_role ON step_episode(slot_role,step_pk);
        CREATE INDEX IF NOT EXISTS idx_step_operator ON step_episode(operator,step_pk);
        CREATE INDEX IF NOT EXISTS idx_step_state ON step_episode(state_id,step_pk);
        CREATE INDEX IF NOT EXISTS idx_step_stage ON step_episode(decision_stage,step_pk);
        CREATE INDEX IF NOT EXISTS idx_state_option_option ON state_option(option_pk,step_pk);
        CREATE INDEX IF NOT EXISTS idx_step_source_type ON step_source_type(type_id,step_pk);
        CREATE INDEX IF NOT EXISTS idx_step_previous_relation ON step_previous_relation(relation,step_pk);
        """
    )


def _normalize_option(option: RelationOption) -> RelationOption:
    return RelationOption(
        option_id=RelationOption.make_id(
            option.relation_path, option.directions, option.output_kind, option.value_type
        ),
        relation_path=option.relation_path,
        directions=option.directions,
        relation_names=option.relation_names,
        output_kind=option.output_kind,
        source_type=option.source_type,
        target_type=option.target_type,
        value_type=option.value_type,
        has_cvt=option.has_cvt,
        provenance="schema_option",
    )


def _insert_plan(connection: sqlite3.Connection, episode: PlanMemoryEpisode) -> int:
    cursor = connection.execute(
        "INSERT INTO plan_episode(episode_id,trusted_episode_id,dataset,split,sample_id,"
        "parent_sample_id,question,normalized_question,delexicalized_question,"
        "plan_fingerprint,pattern,sketch_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            episode.episode_id,
            episode.trusted_episode_id,
            episode.dataset,
            episode.split,
            episode.sample_id,
            episode.parent_sample_id,
            episode.question,
            episode.normalized_question,
            episode.delexicalized_question,
            episode.plan_fingerprint,
            episode.sketch.pattern,
            json.dumps(episode.sketch.to_dict(), ensure_ascii=False, separators=(",", ":")),
        ),
    )
    return int(cursor.lastrowid)


def _insert_step(
    connection: sqlite3.Connection,
    episode: StepMemoryEpisode,
    options: tuple[RelationOption, ...],
) -> None:
    cursor = connection.execute(
        "INSERT INTO step_episode(episode_id,plan_episode_id,trusted_episode_id,dataset,"
        "parent_sample_id,question,delexicalized_question,step_index,state_id,slot_role,"
        "operator,value_type,cardinality_bucket,input_arity,source_kinds,previous_tool,"
        "decision_stage,state_json,slot_json,action_id,action_json,postcondition_json,"
        "observed_option_count,gold_option_provenance) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            episode.episode_id,
            episode.plan_episode_id,
            episode.trusted_episode_id,
            episode.dataset,
            episode.parent_sample_id,
            episode.question,
            episode.delexicalized_question,
            episode.step_index,
            episode.state.state_id,
            episode.state.slot_role,
            episode.state.operator,
            episode.state.value_type,
            episode.state.cardinality_bucket,
            episode.state.input_arity,
            json.dumps(episode.state.source_kinds, separators=(",", ":")),
            episode.state.previous_tool,
            episode.state.decision_stage,
            json.dumps(episode.state.to_dict(), ensure_ascii=False, separators=(",", ":")),
            json.dumps(episode.slot.to_dict(), ensure_ascii=False, separators=(",", ":")),
            episode.action.action_id,
            json.dumps(episode.action.to_dict(), ensure_ascii=False, separators=(",", ":")),
            json.dumps(episode.postcondition.to_dict(), ensure_ascii=False, separators=(",", ":")),
            episode.observed_option_count,
            episode.gold_option_provenance,
        ),
    )
    step_pk = int(cursor.lastrowid)
    connection.executemany(
        "INSERT OR IGNORE INTO step_source_type VALUES (?,?)",
        ((step_pk, value) for value in episode.state.source_types),
    )
    connection.executemany(
        "INSERT OR IGNORE INTO step_previous_relation VALUES (?,?)",
        ((step_pk, value) for value in episode.state.previous_relations),
    )
    for option in options:
        normalized = _normalize_option(option)
        connection.execute(
            "INSERT OR IGNORE INTO relation_option(option_id,relation_path,directions,"
            "output_kind,value_type,option_json) VALUES (?,?,?,?,?,?)",
            (
                normalized.option_id,
                json.dumps(normalized.relation_path, separators=(",", ":")),
                json.dumps(normalized.directions, separators=(",", ":")),
                normalized.output_kind,
                normalized.value_type,
                json.dumps(normalized.to_dict(), ensure_ascii=False, separators=(",", ":")),
            ),
        )
        option_pk = int(
            connection.execute(
                "SELECT option_pk FROM relation_option WHERE option_id=?",
                (normalized.option_id,),
            ).fetchone()[0]
        )
        is_gold = int(
            normalized.relation_path == episode.action.relation_path
            and normalized.directions == episode.action.directions
        )
        connection.execute(
            "INSERT INTO state_option(step_pk,option_pk,provenance,source_count,"
            "source_coverage,edge_count,is_gold) VALUES (?,?,?,?,?,?,?)",
            (
                step_pk,
                option_pk,
                option.provenance,
                option.source_count,
                option.source_coverage,
                option.edge_count,
                is_gold,
            ),
        )


def _build_fts(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        DROP TABLE IF EXISTS plan_fts;
        DROP TABLE IF EXISTS step_fts;
        CREATE VIRTUAL TABLE plan_fts USING fts5(
          episode_id UNINDEXED,question,delexicalized_question,
          tokenize='unicode61 remove_diacritics 2'
        );
        CREATE VIRTUAL TABLE step_fts USING fts5(
          episode_id UNINDEXED,question,delexicalized_question,slot_phrase,
          relation_terms,tokenize='unicode61 remove_diacritics 2'
        );
        INSERT INTO plan_fts
          SELECT episode_id,normalized_question,delexicalized_question FROM plan_episode;
        INSERT INTO step_fts
          SELECT episode_id,lower(question),delexicalized_question,
                 json_extract(state_json,'$.slot_phrase'),
                 replace(replace(json_extract(action_json,'$.relation_path'),'[',''),']','')
          FROM step_episode;
        """
    )
    connection.execute("INSERT INTO plan_fts(plan_fts) VALUES ('optimize')")
    connection.execute("INSERT INTO step_fts(step_fts) VALUES ('optimize')")


def _export_jsonl(connection: sqlite3.Connection, output: Path, table: str) -> None:
    partial = output.with_name(output.name + ".partial")
    json_column = "sketch_json" if table == "plan_episode" else "action_json"
    with partial.open("w", encoding="utf-8") as handle:
        for row in connection.execute(f"SELECT * FROM {table} ORDER BY {table.split('_')[0]}_pk"):
            value = dict(row)
            for key in (
                "sketch_json",
                "state_json",
                "slot_json",
                "action_json",
                "postcondition_json",
            ):
                if key in value:
                    value[key.removesuffix("_json")] = json.loads(value.pop(key))
            if "source_kinds" in value and isinstance(value["source_kinds"], str):
                value["source_kinds"] = json.loads(value["source_kinds"])
            handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    partial.replace(output)


def build_policy_memory(options: PolicyMemoryBuildOptions) -> dict[str, Any]:
    trusted_memory = Path(options.trusted_memory).expanduser().resolve()
    runtime_db = Path(options.runtime_db).expanduser().resolve()
    execution_paths = tuple(Path(value).expanduser().resolve() for value in options.executions)
    output_dir = Path(options.output_dir).expanduser().resolve()
    for path in (trusted_memory, runtime_db, *execution_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not execution_paths:
        raise ValueError("at least one --execution is required")
    final_db = output_dir / "policy_memory.sqlite"
    final_report = output_dir / "build_report.json"
    if final_db.exists() and final_report.exists() and options.resume:
        existing_report = json.loads(final_report.read_text(encoding="utf-8"))
        requested_executions = [str(path) for path in execution_paths]
        if (
            str(existing_report.get("trusted_memory") or "") != str(trusted_memory)
            or str(existing_report.get("runtime_db") or "") != str(runtime_db)
            or list(existing_report.get("executions") or ()) != requested_executions
        ):
            raise ValueError(
                "--resume inputs do not match the published policy memory provenance"
            )
        return existing_report
    if final_db.exists() or final_report.exists():
        raise FileExistsError(
            f"policy memory already exists at {output_dir}; choose a new versioned output directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    partial_db = output_dir / "policy_memory.sqlite.partial"
    if partial_db.exists() and not options.resume:
        partial_db.unlink()

    trusted_metadata = _memory_metadata(trusted_memory)
    trusted_runtime = str(trusted_metadata.get("runtime_db") or "")
    if trusted_runtime and Path(trusted_runtime).expanduser().resolve() != runtime_db:
        raise ValueError(
            "policy replay runtime differs from the runtime recorded by trusted memory"
        )
    trusted_execution_hashes = json.loads(
        trusted_metadata.get("execution_hashes") or "{}"
    )
    selected_execution_hashes = {
        str(path): str(trusted_execution_hashes.get(str(path)) or _file_sha256(path))
        for path in execution_paths
    }
    trusted = _trusted_rows(trusted_memory)
    connection = sqlite3.connect(partial_db)
    connection.row_factory = sqlite3.Row
    _create_schema(connection)
    if options.resume:
        connection.execute("DELETE FROM build_progress WHERE status='replay_error'")
        connection.commit()
    completed = {
        (str(row[0]), int(row[1]))
        for row in connection.execute("SELECT source_path,line_number FROM build_progress")
    }
    counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    counts["processed"] = int(
        connection.execute("SELECT COUNT(*) FROM build_progress").fetchone()[0]
    )
    counts["accepted_plans"] = int(
        connection.execute("SELECT COUNT(*) FROM plan_episode").fetchone()[0]
    )
    counts["trusted_input_plans"] = counts["accepted_plans"]
    counts["steps"] = int(
        connection.execute("SELECT COUNT(*) FROM step_episode").fetchone()[0]
    )
    for row in connection.execute(
        "SELECT status,COUNT(*) count FROM build_progress GROUP BY status"
    ):
        if str(row["status"]) != "accepted":
            counts[str(row["status"])] += int(row["count"])
    for row in connection.execute(
        "SELECT dataset,COUNT(*) count FROM plan_episode GROUP BY dataset"
    ):
        dataset_counts[str(row["dataset"])] = int(row["count"])
    started = time.perf_counter()
    observation_cache = _ObservationCache(
        options.observation_cache_size,
        options.live_observation_max_sources,
    )
    try:
        with CompactFreebaseStore(runtime_db) as store:
            executor = ToolPlanExecutor(store, timeout_ms=options.timeout_ms)
            for source_path in execution_paths:
                source_key = str(source_path)
                for line_number, row in _iter_jsonl(source_path):
                    if (source_key, line_number) in completed:
                        counts["resumed_rows"] += 1
                        continue
                    counts["processed"] += 1
                    parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
                    key = (
                        str(row.get("dataset") or ""),
                        parent_id,
                        str(row.get("plan_fingerprint") or ""),
                    )
                    trusted_row = trusted.get(key)
                    if trusted_row is None:
                        counts["not_trusted"] += 1
                        connection.execute(
                            "INSERT INTO build_progress VALUES (?,?,?)",
                            (source_key, line_number, "not_trusted"),
                        )
                        if counts["processed"] % 100 == 0:
                            connection.commit()
                        continue
                    existing_plan = connection.execute(
                        "SELECT 1 FROM plan_episode WHERE dataset=? AND parent_sample_id=? "
                        "AND plan_fingerprint=?",
                        key,
                    ).fetchone()
                    if existing_plan is not None:
                        connection.execute(
                            "INSERT OR REPLACE INTO build_progress VALUES (?,?,?)",
                            (source_key, line_number, "accepted"),
                        )
                        connection.commit()
                        counts["resumed_existing_plans"] += 1
                        continue
                    counts["trusted_input_plans"] += 1
                    plan_value = row.get("tool_plan")
                    if not isinstance(plan_value, dict):
                        counts["missing_plan"] += 1
                        connection.execute(
                            "INSERT INTO build_progress VALUES (?,?,?)",
                            (source_key, line_number, "missing_plan"),
                        )
                        continue
                    source_plan = ToolPlan.from_dict(plan_value)
                    plan, optimization_trace = executor._optimize_anchor_order(source_plan)
                    trace_by_call = _trace_by_call(row)
                    trace_has_optimizer = any(
                        str(value.get("call_id") or "") == "__anchor_optimizer__"
                        for value in row["execution"].get("trace", ())
                        if isinstance(value, dict)
                    )
                    if trace_has_optimizer != (optimization_trace is not None):
                        raise ValueError(
                            "anchor optimizer result differs from the trusted execution trace"
                        )
                    if set(trace_by_call) != {call.call_id for call in plan.calls}:
                        raise ValueError(
                            "optimized ToolPlan calls do not match the trusted execution trace"
                        )
                    planner = json.loads(str(trusted_row["planner_json"]))
                    sketch = compile_plan_query_sketch(
                        plan,
                        anchors=tuple(planner.get("anchors", ())),
                    )
                    sketch = planner_safe_sketch(
                        sketch, str(trusted_row["delexicalized_question"])
                    )
                    plan_episode_id = _hash_id(
                        "plan_", key[0], key[1], key[2]
                    )
                    delexicalized_question = str(
                        trusted_row["delexicalized_question"]
                    )
                    plan_episode = PlanMemoryEpisode(
                        episode_id=plan_episode_id,
                        trusted_episode_id=str(trusted_row["episode_id"]),
                        dataset=key[0],
                        split=str(row.get("split") or ""),
                        sample_id=str(row.get("sample_id") or ""),
                        parent_sample_id=parent_id,
                        question=delexicalized_question,
                        normalized_question=normalize_text(delexicalized_question),
                        delexicalized_question=delexicalized_question,
                        plan_fingerprint=key[2],
                        sketch=sketch,
                    )
                    try:
                        connection.execute("SAVEPOINT policy_plan")
                        _insert_plan(connection, plan_episode)
                        slots: dict[str, list[dict[str, Any]]] = {}
                        slot_type_hints: dict[str, tuple[str, ...]] = {}
                        slot_kinds: dict[str, tuple[str, ...]] = {}
                        previous_relations: list[str] = []
                        previous_tool = ""
                        decision_index = 0
                        sketch_slots = iter(sketch.slots)
                        symbolic_mode = False
                        symbolic_calls = 0
                        for call in plan.calls:
                            trace_step = trace_by_call[call.call_id]
                            if str(trace_step.get("status") or "") != "success":
                                raise ValueError(
                                    f"trusted trace call is not successful: {call.call_id}"
                                )
                            if str(trace_step.get("tool") or "") != call.tool:
                                raise ValueError(
                                    f"trusted trace tool mismatch for {call.call_id}"
                                )
                            trace_input_count = int(trace_step.get("input_count") or 0)
                            trace_output_count = int(trace_step.get("output_count") or 0)
                            decision = is_decision_call(call)
                            relation_decision = is_relation_decision_call(call)
                            observed: tuple[RelationOption, ...] = ()
                            matched: RelationOption | None = None
                            source_ids = [] if symbolic_mode else _source_ids(call, slots)
                            source_type_hints = tuple(
                                sorted(
                                    {
                                        type_id
                                        for input_name in call.inputs
                                        for type_id in slot_type_hints.get(input_name, ())
                                    }
                                )
                            )
                            if decision:
                                slot = next(sketch_slots)
                                decision_index += 1
                                if relation_decision:
                                    if symbolic_mode:
                                        observed = _merge_schema_options(
                                            store, (), source_type_hints
                                        )
                                    else:
                                        observed = _observe_options(
                                            store,
                                            call,
                                            source_ids,
                                            observation_cache,
                                            source_type_hints,
                                        )
                                    matched = _matching_option(call, observed)
                                source_types = tuple(
                                    sorted(
                                        set(source_type_hints)
                                        | {
                                            option.source_type
                                            for option in observed
                                            if option.source_type
                                        }
                                    )
                                )
                                prefixes = tuple(
                                    sorted(
                                        {
                                            relation.split(".", 1)[0]
                                            for option in observed
                                            for relation in option.relation_path
                                        }
                                    )
                                )
                                state = AgentStateSignature(
                                    pattern=sketch.pattern,
                                    slot_id=slot.slot_id,
                                    slot_role=slot.role,
                                    slot_phrase=plan_episode.delexicalized_question,
                                    operator=slot.operator,
                                    value_type=slot.value_type,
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
                                        else _source_kinds(call, slots)
                                    ),
                                    previous_tool=previous_tool,
                                    decision_stage=_decision_stage(
                                        store,
                                        relation_decision=relation_decision,
                                        options=observed,
                                        source_types=source_types,
                                    ),
                                )
                                action = _joint_action(plan, call, matched)
                            skip_materialization = symbolic_mode or bool(
                                options.live_observation_max_sources
                                and trace_output_count
                                > options.live_observation_max_sources
                            )
                            if skip_materialization:
                                output_rows = []
                                symbolic_mode = True
                                symbolic_calls += 1
                            else:
                                output_rows = executor._run_call(call, slots)
                                if len(output_rows) != trace_output_count:
                                    raise ValueError(
                                        f"replay cardinality mismatch for {call.call_id}: "
                                        f"expected {trace_output_count}, got {len(output_rows)}"
                                    )
                            slots[call.output] = output_rows
                            output_type_hints: set[str] = set()
                            if decision and matched is not None and matched.target_type:
                                output_type_hints.add(matched.target_type)
                            if not output_type_hints:
                                output_type_hints.update(source_type_hints)
                            if call.tool == "seed_entity":
                                seed_ids = sorted(
                                    {
                                        str(value)
                                        for row in output_rows
                                        for value in row.values()
                                        if str(value).startswith(("m.", "g."))
                                    }
                                )
                                if seed_ids:
                                    output_type_hints.update(
                                        str(row["type_id"])
                                        for row in store.get_entity_types(seed_ids).binding_rows
                                    )
                            if not output_type_hints:
                                output_type_hints.update(
                                    _trace_sample_types(store, trace_step)
                                )
                            slot_type_hints[call.output] = tuple(sorted(output_type_hints))
                            current_source_kinds = tuple(
                                sorted(
                                    {
                                        kind
                                        for input_name in call.inputs
                                        for kind in slot_kinds.get(input_name, ())
                                    }
                                )
                            )
                            slot_kinds[call.output] = _output_kinds(
                                call, matched, current_source_kinds
                            )
                            if decision:
                                output_kind = matched.output_kind if matched else ""
                                postcondition = PostconditionSummary(
                                    status="success",
                                    input_cardinality=cardinality_bucket(trace_input_count),
                                    output_cardinality=cardinality_bucket(trace_output_count),
                                    output_kind=output_kind,
                                    target_type=matched.target_type if matched else action.target_type,
                                    constraint_proved=(
                                        slot.role == "constraint_relation"
                                        and trace_output_count > 0
                                    ),
                                )
                                provenance = (
                                    matched.provenance
                                    if matched is not None
                                    else "structural_action"
                                    if not relation_decision
                                    else "missing_option"
                                )
                                step_episode = StepMemoryEpisode(
                                    episode_id=_hash_id(
                                        "step_", plan_episode_id, str(decision_index), action.action_id
                                    ),
                                    plan_episode_id=plan_episode_id,
                                    trusted_episode_id=plan_episode.trusted_episode_id,
                                    dataset=plan_episode.dataset,
                                    parent_sample_id=parent_id,
                                    question=plan_episode.question,
                                    delexicalized_question=plan_episode.delexicalized_question,
                                    step_index=decision_index,
                                    state=state,
                                    slot=slot,
                                    action=action,
                                    postcondition=postcondition,
                                    observed_option_count=len(observed),
                                    gold_option_provenance=provenance,
                                )
                                _insert_step(connection, step_episode, observed)
                                counts["steps"] += 1
                                counts[f"step_tool_{action.tool}"] += 1
                                counts[f"gold_option_{provenance}"] += 1
                                previous_relations.extend(action.relation_path)
                                previous_tool = action.tool
                        if symbolic_calls:
                            counts["symbolic_trace_reused_plans"] += 1
                            counts["symbolic_trace_reused_calls"] += symbolic_calls
                        connection.execute(
                            "INSERT INTO build_progress VALUES (?,?,?)",
                            (source_key, line_number, "accepted"),
                        )
                        connection.execute("RELEASE policy_plan")
                        counts["accepted_plans"] += 1
                        dataset_counts[plan_episode.dataset] += 1
                    except Exception as exc:
                        connection.execute("ROLLBACK TO policy_plan")
                        connection.execute("RELEASE policy_plan")
                        counts["replay_errors"] += 1
                        connection.execute(
                            "INSERT INTO build_progress VALUES (?,?,?)",
                            (source_key, line_number, "replay_error"),
                        )
                        if counts["replay_errors"] <= 20:
                            LOGGER.error(
                                "[policy.build] replay failed sample=%s error=%s",
                                plan.sample_id,
                                exc,
                            )
                    if counts["processed"] % 100 == 0:
                        connection.commit()
                    if options.progress_every > 0 and counts["processed"] % options.progress_every == 0:
                        LOGGER.info(
                            "[policy.build] processed=%d accepted=%d steps=%d replay_errors=%d elapsed=%.1fs",
                            counts["processed"],
                            counts["accepted_plans"],
                            counts["steps"],
                            counts["replay_errors"],
                            time.perf_counter() - started,
                        )
        connection.commit()
        if counts["replay_errors"]:
            raise ValueError(
                f"trusted replay invariant failed for {counts['replay_errors']} plans; partial build retained"
            )
        _build_fts(connection)
        connection.execute("DELETE FROM metadata")
        connection.executemany(
            "INSERT INTO metadata VALUES (?,?)",
            (
                ("schema_version", SCHEMA_VERSION),
                ("trusted_memory", str(trusted_memory)),
                ("runtime_db", str(runtime_db)),
                ("accepted_plans", str(counts["accepted_plans"])),
                ("step_count", str(counts["steps"])),
                ("dataset_distribution", json.dumps(dict(dataset_counts), sort_keys=True)),
                ("trusted_schema_version", trusted_metadata.get("schema_version", "")),
                ("trusted_manifest_sha256", trusted_metadata.get("manifest_sha256", "")),
                ("execution_hashes", json.dumps(selected_execution_hashes, sort_keys=True)),
                (
                    "symbolic_trace_reuse",
                    json.dumps(
                        {
                            "threshold": options.live_observation_max_sources,
                            "plans": counts["symbolic_trace_reused_plans"],
                            "calls": counts["symbolic_trace_reused_calls"],
                        },
                        sort_keys=True,
                    ),
                ),
            ),
        )
        connection.execute("ANALYZE")
        integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
        if integrity != "ok":
            raise ValueError(f"policy memory integrity check failed: {integrity}")
        connection.commit()
        _export_jsonl(connection, output_dir / "plan_episodes.jsonl", "plan_episode")
        _export_jsonl(connection, output_dir / "step_episodes.jsonl", "step_episode")
        report = {
            "schema_version": SCHEMA_VERSION,
            "trusted_memory": str(trusted_memory),
            "runtime_db": str(runtime_db),
            "executions": [str(path) for path in execution_paths],
            "input_fingerprints": {
                "trusted_schema_version": trusted_metadata.get("schema_version", ""),
                "trusted_manifest_sha256": trusted_metadata.get("manifest_sha256", ""),
                "execution_sha256": selected_execution_hashes,
            },
            "counts": {key: int(value) for key, value in sorted(counts.items())},
            "dataset_distribution": dict(sorted(dataset_counts.items())),
            "accepted_replay_rate": (
                counts["accepted_plans"] / counts["trusted_input_plans"]
                if counts["trusted_input_plans"]
                else 0.0
            ),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "observation_cache": {
                "max_size": observation_cache.max_size,
                "live_max_sources": observation_cache.live_max_sources,
                "entries": len(observation_cache.values),
                "hits": observation_cache.hits,
                "misses": observation_cache.misses,
                "schema_fallbacks": observation_cache.schema_fallbacks,
                "hit_rate": (
                    observation_cache.hits
                    / (observation_cache.hits + observation_cache.misses)
                    if observation_cache.hits + observation_cache.misses
                    else 0.0
                ),
            },
            "verified_trace_reuse": {
                "enabled": bool(options.live_observation_max_sources),
                "materialization_threshold": options.live_observation_max_sources,
                "plans": int(counts["symbolic_trace_reused_plans"]),
                "calls": int(counts["symbolic_trace_reused_calls"]),
                "semantics": (
                    "After a trusted successful call exceeds the threshold, cardinalities "
                    "and postconditions come from the verified execution trace while relation "
                    "options are enumerated from live runtime schema metadata."
                ),
            },
        }
        report_partial = output_dir / "build_report.json.partial"
        report_partial.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        connection.close()
        partial_db.replace(final_db)
        report_partial.replace(final_report)
        return report
    except Exception:
        connection.commit()
        connection.close()
        raise


__all__ = ["build_policy_memory"]
