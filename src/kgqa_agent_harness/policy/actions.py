from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import json

from ..agent.models import QuerySketch, RelationOption, RelationSlot
from .models import AgentStateSignature, JointAction, JointActionCandidate


_COMPARATORS = ("", "=", "<", "<=", ">", ">=")
_VALUE_KINDS = {"literal", "number", "date"}


def normalize_value_type(value: str) -> str:
    normalized = str(value or "").casefold().rsplit("#", 1)[-1]
    normalized = normalized.removeprefix("xsd:")
    if normalized in {"date", "datetime", "gyear", "gyearmonth", "time", "year"}:
        return "date"
    if normalized in {
        "byte",
        "decimal",
        "double",
        "float",
        "int",
        "integer",
        "long",
        "negativeinteger",
        "nonnegativeinteger",
        "nonpositiveinteger",
        "number",
        "positiveinteger",
        "short",
        "unsignedbyte",
        "unsignedint",
        "unsignedlong",
        "unsignedshort",
    }:
        return "number"
    if normalized in {"rawstring", "string", "text", "type.rawstring", "type.text"}:
        return "string"
    return normalized


def joint_action_matches(left: JointAction, right: JointAction) -> bool:
    return (
        left.tool == right.tool
        and left.relation_path == right.relation_path
        and left.directions == right.directions
        and (not right.operator or left.operator == right.operator)
        and (
            not right.value_type
            or normalize_value_type(left.value_type)
            == normalize_value_type(right.value_type)
        )
        and (not right.target_type or left.target_type == right.target_type)
    )


def _semantic_role(tool: str, fallback: str) -> str:
    if tool in {"filter_by_entity", "filter_by_time", "filter_by_type", "filter_edge"}:
        return "constraint_relation"
    if tool in {"argmax", "argmin", "argmax_by_type", "argmin_by_type"}:
        return "attribute_relation"
    if tool == "count":
        return "aggregate"
    if tool == "intersect":
        return "intersection"
    if tool == "union":
        return "union"
    return fallback or "set_relation"


def _directional_expand(option: RelationOption) -> str:
    return "expand_reverse" if option.directions[:1] == ("reverse",) else "expand_forward"


class JointActionEnumerator:
    """Enumerate type-compatible actions without consulting a gold ToolCall."""

    def enumerate(
        self,
        state: AgentStateSignature,
        slots: Iterable[tuple[int, RelationSlot]],
        relation_options: Iterable[RelationOption],
        *,
        memory_actions: Iterable[JointAction] = (),
    ) -> tuple[JointActionCandidate, ...]:
        ranked_slots = tuple(slots)
        if not ranked_slots:
            ranked_slots = (
                (
                    0,
                    RelationSlot(
                        slot_id="unknown",
                        role="",
                        phrase=state.slot_phrase,
                        operator="",
                        value_type="",
                    ),
                ),
            )
        options = tuple(relation_options)
        memory_values = tuple(memory_actions)
        candidates: list[JointActionCandidate] = []
        seen: set[tuple[object, ...]] = set()

        def append(
            tool: str,
            slot: RelationSlot,
            sketch_rank: int,
            option: RelationOption | None = None,
            *,
            operator: str = "",
            target_type: str = "",
        ) -> None:
            action = JointAction(
                tool=tool,
                slot_role=_semantic_role(tool, slot.role),
                relation_path=option.relation_path if option else (),
                directions=option.directions if option else (),
                operator=operator,
                value_type=(option.value_type or slot.value_type) if option else slot.value_type,
                output_kind=option.output_kind if option else "",
                target_type=target_type or (option.target_type if option else slot.target_type),
                allow_missing=bool(
                    option
                    and option.provenance
                    in {"schema_optional_option", "schema_memory_option"}
                ),
            )
            key = (
                action.tool,
                action.relation_path,
                action.directions,
                action.operator,
                action.value_type,
                action.output_kind,
                action.target_type,
                action.allow_missing,
            )
            if key in seen:
                return
            seen.add(key)
            candidates.append(
                JointActionCandidate(
                    action=action,
                    relation_option=option,
                    slot=slot,
                    sketch_rank=sketch_rank,
                )
            )

        for option in options:
            for sketch_rank, slot in ranked_slots:
                if state.input_arity == 0 and option.output_kind == "literal":
                    append("seed_literal", slot, sketch_rank, option)
                    append("argmax_by_type", slot, sketch_rank, option)
                    append("argmin_by_type", slot, sketch_rank, option)
                    continue
                if option.output_kind == "cvt":
                    append(_directional_expand(option), slot, sketch_rank, option)
                    continue
                if option.output_kind == "literal":
                    for comparator in _COMPARATORS:
                        append(
                            "expand_literal", slot, sketch_rank, option, operator=comparator
                        )
                        normalized_type = normalize_value_type(
                            option.value_type or slot.value_type
                        )
                        if normalized_type == "date":
                            append(
                                "filter_by_time",
                                slot,
                                sketch_rank,
                                option,
                                operator=comparator,
                            )
                    continue
                append(_directional_expand(option), slot, sketch_rank, option)
                append("filter_by_entity", slot, sketch_rank, option, operator="=")
                append("filter_edge", slot, sketch_rank, option, operator="=")

        target_types = {
            slot.target_type for _, slot in ranked_slots if slot.target_type
        }
        target_types.update(
            action.target_type for action in memory_values if action.target_type
        )
        for sketch_rank, slot in ranked_slots:
            if state.input_arity >= 2:
                append("intersect", slot, sketch_rank)
                append("union", slot, sketch_rank)
                append("compare", slot, sketch_rank, operator=slot.operator)
                append("filter_by_time_variable", slot, sketch_rank, operator=slot.operator)
            if state.input_arity >= 1:
                append("count", slot, sketch_rank)
                append("group_count_filter", slot, sketch_rank, operator=slot.operator)
            if state.input_arity >= 1 and set(state.source_kinds) & _VALUE_KINDS:
                append("argmax", slot, sketch_rank)
                append("argmin", slot, sketch_rank)
            for target_type in sorted(target_types):
                append(
                    "filter_by_type",
                    slot,
                    sketch_rank,
                    target_type=target_type,
                )
        return tuple(candidates)


def predicted_slots_for_step(
    predictions: Iterable[QuerySketch], step_index: int, question: str
) -> tuple[tuple[int, RelationSlot], ...]:
    values: list[tuple[int, RelationSlot]] = []
    seen: set[str] = set()
    prediction_values = tuple(predictions)
    for rank, sketch in enumerate(prediction_values):
        if step_index <= 0 or step_index > len(sketch.slots):
            continue
        slot = sketch.slots[step_index - 1]
        signature = json.dumps(
            {
                "role": slot.role,
                "phrase": slot.phrase,
                "operator": slot.operator,
                "value_type": slot.value_type,
                "target_type": slot.target_type,
                "direction": slot.direction,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        if signature in seen:
            continue
        seen.add(signature)
        values.append((rank, slot))
    if values:
        return tuple(values)
    return (
        (
            len(prediction_values),
            RelationSlot(slot_id=f"predicted_{step_index}", role="", phrase=question),
        ),
    )


def state_with_predicted_slot(
    teacher_state: AgentStateSignature,
    predictions: Iterable[QuerySketch],
    slots: tuple[tuple[int, RelationSlot], ...],
) -> AgentStateSignature:
    prediction_values = tuple(predictions)
    slot = slots[0][1]
    return replace(
        teacher_state,
        pattern=prediction_values[0].pattern if prediction_values else "unknown",
        slot_id=slot.slot_id,
        slot_role=slot.role,
        slot_phrase=slot.phrase,
        operator=slot.operator,
        value_type=slot.value_type,
    )


__all__ = [
    "JointActionEnumerator",
    "joint_action_matches",
    "normalize_value_type",
    "predicted_slots_for_step",
    "state_with_predicted_slot",
]
