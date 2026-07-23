from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
from typing import Iterable

from ..models import ToolCall, ToolPlan
from .models import QuerySketch, RelationSlot


METADATA_RELATIONS = frozenset(
    {
        "type.object.name",
        "common.topic.alias",
    }
)

_STATE_MACHINE_TOOLS = frozenset({"seed_entity", "project", "end"})
_TECHNICAL_FILTERS = frozenset(
    {"filter_not_equal", "filter_not_equal_variable", "filter_in"}
)


def cardinality_bucket(value: int) -> str:
    number = max(0, int(value))
    if number == 0:
        return "0"
    if number == 1:
        return "1"
    if number <= 10:
        return "2-10"
    if number <= 100:
        return "11-100"
    if number <= 1_000:
        return "101-1000"
    if number <= 10_000:
        return "1001-10000"
    return "10001+"


def relation_path_for_call(call: ToolCall) -> tuple[str, ...]:
    if call.relation_path:
        return tuple(call.relation_path)
    if call.tool == "filter_edge" and call.arguments.get("relation"):
        return (str(call.arguments["relation"]),)
    return ()


def directions_for_call(call: ToolCall) -> tuple[str, ...]:
    relations = relation_path_for_call(call)
    if call.directions:
        return tuple(call.directions)
    if call.tool == "expand_reverse":
        return tuple("reverse" for _ in relations)
    return tuple("forward" for _ in relations)


def is_metadata_projection_call(call: ToolCall) -> bool:
    path = relation_path_for_call(call)
    return bool(path) and all(relation in METADATA_RELATIONS for relation in path)


def is_decision_call(call: ToolCall) -> bool:
    if call.tool in _STATE_MACHINE_TOOLS or call.tool in _TECHNICAL_FILTERS:
        return False
    if is_metadata_projection_call(call):
        return False
    return True


def is_relation_decision_call(call: ToolCall) -> bool:
    return is_decision_call(call) and bool(relation_path_for_call(call))


def _consumers(plan: ToolPlan) -> dict[str, tuple[ToolCall, ...]]:
    result: dict[str, list[ToolCall]] = {}
    for call in plan.calls:
        for input_name in call.inputs:
            result.setdefault(input_name, []).append(call)
    return {key: tuple(value) for key, value in result.items()}


def slot_role_for_call(plan: ToolPlan, call: ToolCall) -> str:
    consumers = _consumers(plan).get(call.output, ())
    if call.tool in {"argmax", "argmin", "argmax_by_type", "argmin_by_type"}:
        return "attribute_relation"
    if any(
        consumer.tool in {"argmax", "argmin"}
        for consumer in consumers
    ):
        return "attribute_relation"
    if call.tool in {
        "filter_by_entity",
        "filter_by_literal",
        "filter_by_time",
        "filter_by_time_variable",
        "filter_by_type",
        "filter_edge",
        "compare",
        "group_count_filter",
        "seed_literal",
    }:
        return "constraint_relation"
    if call.operator or call.value:
        return "constraint_relation"
    if call.tool in {"join", "intersect"}:
        return "intersection"
    if call.tool == "union":
        return "union"
    if call.tool == "count":
        return "aggregate"
    if call.tool in {"seed_type"}:
        return "set_relation"

    later_calls = plan.calls[plan.calls.index(call) + 1 :]
    has_later_decision = any(is_decision_call(candidate) for candidate in later_calls)
    return "set_relation" if has_later_decision else "projection_relation"


def _pattern_for_plan(plan: ToolPlan) -> str:
    tools = [call.tool for call in plan.calls]
    if any(tool in {"argmax", "argmax_by_type"} for tool in tools):
        return "argmax"
    if any(tool in {"argmin", "argmin_by_type"} for tool in tools):
        return "argmin"
    if "group_count_filter" in tools:
        return "group_count_filter"
    if "count" in tools or (plan.query_graph and plan.query_graph.aggregation.casefold() == "count"):
        return "count"
    if "union" in tools or (plan.query_graph and plan.query_graph.union_groups):
        return "union"
    if any(tool in {"join", "intersect"} for tool in tools):
        return "intersection"
    decisions = [call for call in plan.calls if is_decision_call(call)]
    has_filter = any(slot_role_for_call(plan, call) == "constraint_relation" for call in decisions)
    has_set = any(slot_role_for_call(plan, call) == "set_relation" for call in decisions)
    if has_filter and has_set:
        return "set_then_filter"
    if has_filter:
        return "constraint_filter"
    return "chain"


def _operation_for_call(call: ToolCall) -> str:
    if call.tool in {"argmax", "argmax_by_type"}:
        return "argmax"
    if call.tool in {"argmin", "argmin_by_type"}:
        return "argmin"
    if call.tool == "join":
        return "intersect"
    if call.tool in {"union", "count", "group_count_filter", "filter_by_type", "compare"}:
        return call.tool
    if call.tool == "seed_literal":
        return "filter_by_literal"
    if call.tool == "expand_literal":
        return "filter_by_literal" if call.operator or call.value else "expand_literal"
    if call.tool in {"expand_forward", "expand_reverse", "expand_auto", "follow_relation_path"}:
        return "expand"
    if call.tool == "filter_edge":
        return "filter_by_entity"
    if call.tool.startswith("filter_by_"):
        return call.tool
    return call.tool


def compile_plan_query_sketch(
    plan: ToolPlan,
    *,
    anchors: Iterable[dict[str, object]] = (),
    analyzer: str = "gold_tool_plan_v1",
) -> QuerySketch:
    """Compile a relation-free policy label from a verified ToolPlan."""
    decision_calls = [call for call in plan.calls if is_decision_call(call)]
    calls_by_id = {call.call_id: call for call in plan.calls}
    slot_by_call: dict[str, str] = {}
    slots: list[RelationSlot] = []
    operators: list[str] = []
    value_types: list[str] = []
    phrase = " ".join(str(plan.question).split())
    for index, call in enumerate(decision_calls, 1):
        role = slot_role_for_call(plan, call)
        slot_id = f"step_{index}"
        slot_by_call[call.call_id] = slot_id
        dependency_ids: list[str] = []
        pending = list(call.depends_on)
        visited: set[str] = set()
        while pending:
            dependency = pending.pop(0)
            if dependency in visited:
                continue
            visited.add(dependency)
            if dependency in slot_by_call:
                dependency_ids.append(slot_by_call[dependency])
                continue
            parent = calls_by_id.get(dependency)
            if parent is not None:
                pending.extend(parent.depends_on)
        dependencies = tuple(dict.fromkeys(dependency_ids))
        operation = _operation_for_call(call)
        slot_operator = str(call.operator or "")
        if not slot_operator and operation not in {"", "expand"}:
            slot_operator = operation
        if operation:
            operators.append(operation)
        if call.operator:
            operators.append(call.operator)
        value_type = str(call.value_type or "")
        if value_type:
            value_types.append(value_type)
        slots.append(
            RelationSlot(
                slot_id=slot_id,
                role=role,
                phrase=phrase,
                source=call.inputs[0] if call.inputs else "topic_entities",
                target=call.output,
                operator=slot_operator,
                value="$VALUE" if call.value else "",
                value_type=value_type,
                target_type=str(call.arguments.get("type_id") or ""),
                depends_on=dependencies,
                direction=directions_for_call(call)[0] if relation_path_for_call(call) else "",
            )
        )

    answer_kind = "literal" if _pattern_for_plan(plan) == "count" else "entity"
    answer_type = ""
    if plan.query_graph:
        answer_nodes = set(plan.query_graph.answer_slots)
        node_by_id = {node.node_id: node for node in plan.query_graph.nodes}
        answer_node_values = [
            node_by_id[node_id]
            for node_id in plan.query_graph.answer_slots
            if node_id in node_by_id
        ]
        literal_answer = next(
            (
                node
                for node in answer_node_values
                if node.kind in {"literal", "value"}
                or (node.value_type and node.kind not in {"entity", "type"})
            ),
            None,
        )
        if literal_answer is not None:
            answer_kind = "literal"
            answer_type = literal_answer.value_type
        for constraint in plan.query_graph.type_constraints:
            if constraint.source in answer_nodes and constraint.value:
                answer_type = constraint.value
                break
    literal_values = tuple(
        {"value": "$VALUE", "value_type": value_type}
        for value_type in dict.fromkeys(value_types)
    )
    pattern = _pattern_for_plan(plan)
    return QuerySketch(
        question=plan.question,
        pattern=pattern,
        answer_kind=answer_kind,
        answer_type=answer_type,
        anchors=tuple(dict(item) for item in anchors),
        slots=tuple(slots),
        operators=tuple(dict.fromkeys(operators)),
        literal_values=literal_values,
        aggregation="count" if pattern == "count" else "",
        ordering="desc" if pattern == "argmax" else "asc" if pattern == "argmin" else "",
        analyzer=analyzer,
        confidence=1.0,
        diagnostics={"relation_free": True, "source": "verified_tool_plan"},
    )


def planner_safe_sketch(sketch: QuerySketch, delexicalized_question: str) -> QuerySketch:
    """Remove instance-specific text from a sketch exposed as planner memory."""
    question = " ".join(str(delexicalized_question).split())
    return replace(
        sketch,
        question=question,
        slots=tuple(replace(slot, phrase=question) for slot in sketch.slots),
        diagnostics={**sketch.diagnostics, "planner_safe": True},
    )


def sketch_signature(sketch: QuerySketch) -> str:
    role_counts = Counter(slot.role for slot in sketch.slots)
    roles_by_id = {slot.slot_id: slot.role for slot in sketch.slots}
    dependency_edges = sorted(
        (roles_by_id.get(dependency, "unknown"), slot.role)
        for slot in sketch.slots
        for dependency in slot.depends_on
    )
    payload = {
        "pattern": sketch.pattern,
        "answer_kind": sketch.answer_kind,
        "answer_type": sketch.answer_type,
        "slot_roles": sorted(role_counts.items()),
        "slot_sequence": [slot.role for slot in sketch.slots],
        "operators": sorted(set(sketch.operators)),
        "value_types": sorted(
            value
            for value in (
                *(slot.value_type for slot in sketch.slots),
                *(item.get("value_type", "") for item in sketch.literal_values),
            )
            if value
        ),
        "dependency_edges": dependency_edges,
        "aggregation": sketch.aggregation,
        "ordering": sketch.ordering,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


__all__ = [
    "METADATA_RELATIONS",
    "cardinality_bucket",
    "compile_plan_query_sketch",
    "directions_for_call",
    "is_decision_call",
    "is_metadata_projection_call",
    "is_relation_decision_call",
    "planner_safe_sketch",
    "relation_path_for_call",
    "sketch_signature",
    "slot_role_for_call",
]
