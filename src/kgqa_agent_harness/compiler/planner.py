from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Any, Iterable

from ..literal_types import is_indexable_literal
from ..models import QueryConstraint, QueryEdge, QueryGraph, QueryNode, ToolCall, ToolPlan
from .base import CompileError


_PRIMITIVE_TYPES = {
    "type.boolean", "type.datetime", "type.enumeration", "type.float",
    "type.int", "type.key", "type.rawstring", "type.text", "type.uri",
}


def _constraints_by_source(values: Iterable[QueryConstraint]) -> dict[str, list[QueryConstraint]]:
    result: dict[str, list[QueryConstraint]] = defaultdict(list)
    for value in values: result[value.source].append(value)
    return result


def _compile_branch(
    graph: QueryGraph,
    edges: list[QueryEdge],
    prefix: str,
    anchor_scores: dict[str, int] | None = None,
) -> tuple[list[ToolCall], str]:
    nodes: dict[str, QueryNode] = {node.node_id: node for node in graph.nodes}
    type_constraints = _constraints_by_source(graph.type_constraints)
    literal_constraints = _constraints_by_source(graph.literal_constraints)
    temporal_constraints = _constraints_by_source(graph.temporal_constraints)
    include_subtypes = bool(graph.metadata.get("include_subtypes", False))
    calls: list[ToolCall] = []; call_index = 0
    consumed_orderings: set[str] = set()
    producer_by_output: dict[str, str] = {}

    def add(tool: str, inputs: tuple[str, ...], arguments: dict[str, Any], **kwargs: Any) -> str:
        nonlocal call_index
        call_id = f"{prefix}call_{call_index}"; output = f"{prefix}slot_{call_index}"
        calls.append(ToolCall(call_id=call_id, tool=tool, inputs=inputs, output=output,
                              arguments=arguments,
                              depends_on=tuple(producer_by_output[value] for value in inputs if value in producer_by_output),
                              **kwargs))
        producer_by_output[output] = call_id
        call_index += 1
        return output

    branch_terms = {term for edge in edges for term in (edge.head, edge.tail)}
    applied_types: set[str] = set()
    remaining = list(edges)
    anchors = [
        node
        for node in graph.nodes
        if node.kind == "entity" and node.node_id in graph.anchors and node.node_id in branch_terms
    ]
    if anchor_scores:
        anchors.sort(key=lambda node: (anchor_scores.get(node.node_id, 2**63 - 1), node.node_id))
    if anchors:
        start = anchors[0]; current_slot = add("seed_entity", (), {"variable": start.node_id, "value": start.value}); bound = {start.node_id}
    else:
        literal_seed: tuple[QueryEdge, QueryNode, QueryConstraint | None, str, str] | None = None
        for edge in edges:
            tail_node = nodes[edge.tail]
            if not (
                tail_node.kind == "literal"
                or "constraint_value" in tail_node.roles
                or "attribute_value" in tail_node.roles
            ):
                continue
            value_constraint = next(
                iter(
                    literal_constraints.get(edge.tail, [])
                    + temporal_constraints.get(edge.tail, [])
                ),
                None,
            )
            # GrailQA represents an ORDER BY attribute with a typed literal
            # placeholder such as ``0^^xsd:int``. It is not an equality
            # constraint and must never seed ``relation = 0``.
            if value_constraint is None:
                continue
            literal_value = value_constraint.value
            operator = value_constraint.operator
            value_type = value_constraint.value_type or tail_node.value_type
            if is_indexable_literal(literal_value, value_type, operator):
                literal_seed = (edge, tail_node, value_constraint, literal_value, value_type)
                break
        if literal_seed is not None:
            edge, tail_node, value_constraint, literal_value, value_type = literal_seed
            type_constraint = next(
                (
                    item
                    for item in type_constraints.get(edge.head, [])
                    if item.value not in _PRIMITIVE_TYPES
                ),
                None,
            )
            current_slot = add(
                "seed_literal",
                (),
                {
                    "source_variable": edge.head,
                    "target_variable": edge.tail,
                    "required_type": type_constraint.value if type_constraint else "",
                    "include_subtypes": include_subtypes,
                },
                relation_path=(edge.relation,),
                operator=value_constraint.operator if value_constraint else "=",
                value=literal_value,
                value_type=value_type,
            )
            bound = {edge.head, edge.tail}
            remaining.remove(edge)
            if type_constraint is not None:
                applied_types.add(type_constraint.constraint_id)
        else:
            seed_variable = next((slot for slot in graph.answer_slots if slot in type_constraints), None) or next(iter(type_constraints), None)
            if seed_variable is None: raise CompileError("query graph has no entity, literal, or type seed")
            constraint = type_constraints[seed_variable][0]
            ranked_path: tuple[Any, list[QueryEdge]] | None = None
            if len(edges) in {1, 2}:
                for ordering in graph.ordering:
                    for first_edge in remaining:
                        if first_edge.head != seed_variable:
                            continue
                        if first_edge.tail == ordering.variable:
                            ranked_path = (ordering, [first_edge])
                            break
                        second_edge = next(
                            (
                                edge
                                for edge in remaining
                                if edge.head == first_edge.tail
                                and edge.tail == ordering.variable
                            ),
                            None,
                        )
                        if second_edge is not None:
                            ranked_path = (ordering, [first_edge, second_edge])
                            break
                    if ranked_path is not None:
                        break
            if ranked_path is not None:
                ordering, path_edges = ranked_path
                if len(path_edges) != len(edges):
                    ranked_path = None
            if ranked_path is not None:
                ordering, path_edges = ranked_path
                intermediate_variable = path_edges[0].tail if len(path_edges) == 2 else ""
                intermediate_type = next(
                    (
                        item.value
                        for item in type_constraints.get(intermediate_variable, [])
                        if item.value not in _PRIMITIVE_TYPES
                    ),
                    "",
                )
                current_slot = add(
                    "argmax_by_type" if ordering.direction == "DESC" else "argmin_by_type",
                    (),
                    {
                        "source_variable": seed_variable,
                        "type_id": constraint.value,
                        "include_subtypes": include_subtypes,
                        "value_variable": ordering.variable,
                        "limit": graph.limit or 1,
                        "offset": graph.offset,
                        "all_ties": graph.limit is None
                        and str(graph.metadata.get("function", "")) in {"argmax", "argmin"},
                        "intermediate_variable": intermediate_variable,
                        "intermediate_type": intermediate_type,
                        **({"order_cast": ordering.cast} if ordering.cast else {}),
                    },
                    relation_path=tuple(edge.relation for edge in path_edges),
                    value_type=ordering.value_type,
                )
                bound = {
                    seed_variable,
                    ordering.variable,
                    *(edge.tail for edge in path_edges[:-1]),
                }
                for edge in path_edges:
                    remaining.remove(edge)
                for item in type_constraints.get(intermediate_variable, []):
                    applied_types.add(item.constraint_id)
                consumed_orderings.add(ordering.variable)
            else:
                current_slot = add("seed_type", (), {"variable": seed_variable, "type_id": constraint.value, "include_subtypes": include_subtypes}); bound = {seed_variable}
            applied_types.add(constraint.constraint_id)
    term_degree: dict[str, int] = defaultdict(int)
    for graph_edge in edges:
        term_degree[graph_edge.head] += 1
        term_degree[graph_edge.tail] += 1

    def apply_type(variable: str, slot: str) -> str:
        for constraint in type_constraints.get(variable, []):
            if constraint.constraint_id in applied_types: continue
            if constraint.value in _PRIMITIVE_TYPES:
                applied_types.add(constraint.constraint_id)
                continue
            slot = add("filter_by_type", (slot,), {"variable": variable, "type_id": constraint.value, "include_subtypes": include_subtypes})
            applied_types.add(constraint.constraint_id)
        return slot

    for variable in list(bound): current_slot = apply_type(variable, current_slot)
    while remaining:
        progressed = False
        for edge in list(remaining):
            head_bound = edge.head in bound; tail_bound = edge.tail in bound
            if not head_bound and not tail_bound: continue
            head_node = nodes[edge.head]; tail_node = nodes[edge.tail]
            if head_bound and tail_bound:
                current_slot = add("filter_edge", (current_slot,), {"head_variable": edge.head, "tail_variable": edge.tail, "relation": edge.relation})
            elif head_bound:
                if tail_node.kind == "entity":
                    current_slot = add("filter_by_entity", (current_slot,), {"source_variable": edge.head, "target_variable": edge.tail, "target_value": tail_node.value, "direction": "forward"}, relation_path=(edge.relation,), directions=("forward",)); bound.add(edge.tail)
                elif tail_node.kind == "literal" or "constraint_value" in tail_node.roles or "attribute_value" in tail_node.roles:
                    constraint = next(
                        (
                            value
                            for value in (
                                literal_constraints.get(edge.tail, [])
                                + temporal_constraints.get(edge.tail, [])
                            )
                            if value.kind in {"literal", "temporal"}
                        ),
                        None,
                    )
                    literal_value = (
                        tail_node.value
                        if tail_node.kind == "literal" and "attribute_value" not in tail_node.roles
                        else ""
                    )
                    literal_language = "en" if tail_node.node_id.endswith("@en") else ""
                    current_slot = add("expand_literal", (current_slot,), {"source_variable": edge.head, "target_variable": edge.tail, "literal_value": literal_value, "literal_exact": tail_node.kind == "literal", "literal_language": literal_language, "allow_missing": constraint.allow_missing if constraint else False}, relation_path=(edge.relation,), operator=constraint.operator if constraint else "", value=constraint.value if constraint else "", value_type=constraint.value_type if constraint else tail_node.value_type); bound.add(edge.tail)
                else:
                    expansion_tool = (
                        "expand_auto"
                        if term_degree[edge.tail] == 1 and not tail_node.roles
                        else "expand_forward"
                    )
                    current_slot = add(expansion_tool, (current_slot,), {"source_variable": edge.head, "target_variable": edge.tail}, relation_path=(edge.relation,), directions=("forward",)); bound.add(edge.tail); current_slot = apply_type(edge.tail, current_slot)
            else:
                if head_node.kind == "entity":
                    current_slot = add("filter_by_entity", (current_slot,), {"source_variable": edge.tail, "target_variable": edge.head, "target_value": head_node.value, "direction": "reverse"}, relation_path=(edge.relation,), directions=("reverse",)); bound.add(edge.head)
                elif head_node.kind == "literal": raise CompileError("reverse literal edge is unsupported")
                else:
                    current_slot = add("expand_reverse", (current_slot,), {"source_variable": edge.tail, "target_variable": edge.head}, relation_path=(edge.relation,), directions=("reverse",)); bound.add(edge.head); current_slot = apply_type(edge.head, current_slot)
            remaining.remove(edge); progressed = True; break
        if not progressed:
            remaining_terms = {term for edge in remaining for term in (edge.head, edge.tail)}
            next_anchor = next(
                (
                    node
                    for node in graph.nodes
                    if node.kind == "entity"
                    and node.node_id in remaining_terms
                    and node.node_id not in bound
                ),
                None,
            )
            if next_anchor is not None:
                component_slot = add(
                    "seed_entity", (), {"variable": next_anchor.node_id, "value": next_anchor.value}
                )
                current_slot = add("join", (current_slot, component_slot), {})
                bound.add(next_anchor.node_id)
                current_slot = apply_type(next_anchor.node_id, current_slot)
                continue
            next_typed = next(
                (variable for variable in remaining_terms if variable in type_constraints and variable not in bound),
                None,
            )
            if next_typed is not None:
                constraint = type_constraints[next_typed][0]
                component_slot = add(
                    "seed_type",
                    (),
                    {
                        "variable": next_typed,
                        "type_id": constraint.value,
                        "include_subtypes": include_subtypes,
                    },
                )
                current_slot = add("join", (current_slot, component_slot), {})
                bound.add(next_typed)
                applied_types.add(constraint.constraint_id)
                current_slot = apply_type(next_typed, current_slot)
                continue
            raise CompileError("query graph contains a disconnected or unbound component", syntax=", ".join(edge.edge_id for edge in remaining))
    for constraint in graph.temporal_constraints:
        if constraint.source in bound and constraint.relation_path:
            if constraint.kind == "temporal_variable":
                if constraint.value not in bound:
                    raise CompileError(
                        f"temporal reference variable is unbound: {constraint.value}"
                    )
                current_slot = add(
                    "filter_by_time_variable",
                    (current_slot,),
                    {
                        "source_variable": constraint.source,
                        "reference_variable": constraint.value,
                        "allow_missing": constraint.allow_missing,
                    },
                    relation_path=constraint.relation_path,
                    operator=constraint.operator,
                    value_type=constraint.value_type,
                )
            else:
                current_slot = add("filter_by_time", (current_slot,), {"source_variable": constraint.source, "allow_missing": constraint.allow_missing}, relation_path=constraint.relation_path, operator=constraint.operator, value=constraint.value, value_type=constraint.value_type)
    for constraint in graph.literal_constraints:
        if constraint.kind == "not_equal_entity" and constraint.source in bound:
            current_slot = add("filter_not_equal", (current_slot,), {"variable": constraint.source, "value": constraint.value})
        elif constraint.kind == "not_equal_variable" and constraint.source in bound and constraint.value in bound:
            current_slot = add("filter_not_equal_variable", (current_slot,), {"left_variable": constraint.source, "right_variable": constraint.value})
        elif constraint.kind == "variable_comparison" and constraint.source in bound:
            current_slot = add("compare", (current_slot,), {"left_variable": constraint.source, "right_variable": constraint.value}, operator=constraint.operator)
        elif constraint.kind == "entity_membership" and constraint.source in bound:
            current_slot = add(
                "filter_in",
                (current_slot,),
                {
                    "variable": constraint.source,
                    "values": list(constraint.values or (constraint.value,)),
                },
            )
    for constraint in graph.having_constraints:
        group_variables = list(constraint.values or tuple(graph.group_by))
        if constraint.source not in bound:
            raise CompileError(f"HAVING count variable is unbound: {constraint.source}")
        if any(variable not in bound for variable in group_variables):
            raise CompileError("HAVING group variable is unbound")
        current_slot = add(
            "group_count_filter",
            (current_slot,),
            {
                "group_variables": group_variables,
                "count_variable": constraint.source,
                "distinct": constraint.value_type == "distinct",
            },
            operator=constraint.operator,
            value=constraint.value,
            value_type="integer",
        )
    for ordering in graph.ordering:
        if ordering.variable in consumed_orderings:
            continue
        if ordering.variable not in bound: raise CompileError(f"ordering variable is unbound: {ordering.variable}")
        ranking_arguments = {
            "value_variable": ordering.variable,
            "limit": graph.limit or 1,
            "offset": graph.offset,
            "all_ties": graph.limit is None
            and str(graph.metadata.get("function", "")) in {"argmax", "argmin"},
        }
        if ordering.cast:
            ranking_arguments["order_cast"] = ordering.cast
        current_slot = add(
            "argmax" if ordering.direction == "DESC" else "argmin",
            (current_slot,),
            ranking_arguments,
            value_type=ordering.value_type,
        )
    current_slot = add("project", (current_slot,), {"answer_variables": graph.answer_slots, "distinct": graph.distinct})
    if graph.aggregation == "count": current_slot = add("count", (current_slot,), {"answer_variables": graph.answer_slots})
    return calls, current_slot


def compile_query_graph_to_tool_plan(
    graph: QueryGraph,
    *,
    anchor_scores: dict[str, int] | None = None,
) -> ToolPlan:
    if not graph.answer_slots: raise CompileError("query graph has no answer slots")
    main_edges = [edge for edge in graph.edges if edge.group == "main"]; calls: list[ToolCall] = []; outputs: list[str] = []
    if graph.union_groups:
        branch_graph = replace(graph, ordering=[], aggregation="", limit=None)
        for index, group in enumerate(graph.union_groups):
            branch_calls, output = _compile_branch(
                branch_graph,
                main_edges + [edge for edge in graph.edges if edge.group == group],
                f"branch_{index}_",
                anchor_scores,
            )
            calls.extend(branch_calls); outputs.append(output)
        calls.append(ToolCall(call_id="union_call", tool="union", inputs=tuple(outputs), output="union_slot", depends_on=tuple(call.call_id for call in calls if call.output in outputs)))
        current_output = "union_slot"
        for index, ordering in enumerate(graph.ordering):
            call_id = f"union_order_{index}"
            output = f"union_order_slot_{index}"
            ranking_arguments = {
                "value_variable": ordering.variable,
                "limit": graph.limit or 1,
                "offset": graph.offset,
                "all_ties": graph.limit is None
                and str(graph.metadata.get("function", "")) in {"argmax", "argmin"},
            }
            if ordering.cast:
                ranking_arguments["order_cast"] = ordering.cast
            calls.append(
                ToolCall(
                    call_id=call_id,
                    tool="argmax" if ordering.direction == "DESC" else "argmin",
                    inputs=(current_output,),
                    output=output,
                    arguments=ranking_arguments,
                    value_type=ordering.value_type,
                    depends_on=(calls[-1].call_id,),
                )
            )
            current_output = output
        if graph.ordering:
            calls.append(
                ToolCall(
                    call_id="union_project",
                    tool="project",
                    inputs=(current_output,),
                    output="union_project_slot",
                    arguments={"answer_variables": graph.answer_slots, "distinct": graph.distinct},
                    depends_on=(calls[-1].call_id,),
                )
            )
            current_output = "union_project_slot"
        if graph.aggregation == "count":
            calls.append(
                ToolCall(
                    call_id="union_count",
                    tool="count",
                    inputs=(current_output,),
                    output="union_count_slot",
                    arguments={"answer_variables": graph.answer_slots},
                    depends_on=(calls[-1].call_id,),
                )
            )
    else:
        branch_calls, output = _compile_branch(graph, main_edges, "", anchor_scores); calls.extend(branch_calls); outputs.append(output)
    return ToolPlan(dataset=graph.dataset, split=graph.split, sample_id=graph.sample_id, question=graph.question,
                    calls=calls, projection=graph.answer_slots, distinct=graph.distinct, query_graph=graph, metadata=dict(graph.metadata))
