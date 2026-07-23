from __future__ import annotations

import itertools

from ..models import DatasetRecord, FormalQuery, QueryConstraint, QueryEdge, QueryGraph, QueryNode, QueryOrdering
from .base import CompileError


_COMPARISON = {"<", "<=", ">", ">="}


def compile_grail_graph_query(record: DatasetRecord, formal: FormalQuery) -> QueryGraph:
    graph = dict(formal.value)
    raw_nodes = list(graph.get("nodes", [])); raw_edges = list(graph.get("edges", []))
    if not raw_nodes:
        raise CompileError("empty GrailQA graph_query")
    node_ids: dict[int, str] = {}; nodes: list[QueryNode] = []; answers: list[str] = []; anchors: list[str] = []
    type_constraints: list[QueryConstraint] = []; literal_constraints: list[QueryConstraint] = []; ordering: list[QueryOrdering] = []
    for raw in raw_nodes:
        nid = int(raw["nid"]); node_type = str(raw.get("node_type", ""))
        if node_type == "entity":
            node_id = str(raw["id"]); anchors.append(node_id)
            nodes.append(QueryNode(node_id=node_id, kind="entity", value=node_id, label=str(raw.get("friendly_name", "")), roles=("anchor",)))
        elif node_type == "literal":
            node_id = f"literal_{nid}"; raw_value = str(raw.get("id", "")); value, _, datatype = raw_value.partition("^^")
            function = str(raw.get("function", "none")); roles = ("attribute_value",) if function in {"argmax", "argmin"} else ("constraint_value",)
            value_type = (
                str(raw.get("class", ""))
                if function in {"argmax", "argmin"}
                else datatype or str(raw.get("class", ""))
            )
            nodes.append(QueryNode(node_id=node_id, kind="literal", value=value, value_type=value_type, label=str(raw.get("friendly_name", "")), roles=roles))
        else:
            node_id = f"?n{nid}"; roles = ("answer",) if int(raw.get("question_node", 0)) == 1 else ()
            nodes.append(QueryNode(node_id=node_id, kind="variable", label=str(raw.get("friendly_name", "")), roles=roles))
            type_key = str(raw.get("class") or raw.get("id") or "")
            if type_key:
                type_constraints.append(QueryConstraint(constraint_id=f"type_{nid}", kind="type", source=node_id, operator="is_a", value=type_key))
            if roles: answers.append(node_id)
        node_ids[nid] = node_id
    edges = [QueryEdge(edge_id=f"edge_{index}", head=node_ids[int(edge["start"])], relation=str(edge["relation"]), tail=node_ids[int(edge["end"])]) for index, edge in enumerate(raw_edges)]
    if not answers:
        raise CompileError("GrailQA graph_query has no question node")
    raw_by_nid = {int(node["nid"]): node for node in raw_nodes}
    for index, edge in enumerate(raw_edges):
        target_raw = raw_by_nid[int(edge["end"])]
        if target_raw.get("node_type") != "literal": continue
        target = node_ids[int(edge["end"])]; node = next(item for item in nodes if item.node_id == target)
        function = str(target_raw.get("function", "none"))
        if function in _COMPARISON:
            literal_constraints.append(QueryConstraint(constraint_id=f"literal_{index}", kind="literal", source=target, operator=function, value=node.value, value_type=node.value_type))
        elif function in {"argmax", "argmin"}:
            ordering.append(
                QueryOrdering(
                    variable=target,
                    direction="DESC" if function == "argmax" else "ASC",
                    value_type=node.value_type,
                )
            )
        else:
            literal_constraints.append(
                QueryConstraint(
                    constraint_id=f"literal_{index}",
                    kind="literal",
                    source=target,
                    operator="=",
                    value=node.value,
                    value_type=node.value_type,
                )
            )
    function = str(formal.metadata.get("function", record.metadata.get("function", "none")))
    # GrailQA's generated SPARQL emits pairwise inequality filters for all
    # distinct non-literal graph nodes. Preserve that graph-slot identity.
    graph_terms = [node for node in nodes if node.kind != "literal"]
    for left, right in itertools.combinations(graph_terms, 2):
        if left.kind == "entity" and right.kind == "entity":
            continue
        if left.kind == "entity":
            left, right = right, left
        if right.kind == "entity":
            literal_constraints.append(
                QueryConstraint(
                    constraint_id=f"not_equal_{left.node_id}_{right.node_id}",
                    kind="not_equal_entity",
                    source=left.node_id,
                    operator="!=",
                    value=right.value,
                )
            )
        else:
            literal_constraints.append(
                QueryConstraint(
                    constraint_id=f"not_equal_{left.node_id}_{right.node_id}",
                    kind="not_equal_variable",
                    source=left.node_id,
                    operator="!=",
                    value=right.node_id,
                )
            )
    return QueryGraph(
        dataset=record.dataset, split=record.split, sample_id=formal.query_id or record.sample_id,
        question=record.question, nodes=nodes, edges=edges, answer_slots=answers, anchors=anchors,
        type_constraints=type_constraints, literal_constraints=literal_constraints, ordering=ordering,
        aggregation="count" if function == "count" else "", limit=None,
        source_formal_kind=formal.kind, source_formal=graph,
        metadata={
            "parent_sample_id": record.sample_id,
            "s_expression_cross_check": formal.metadata.get("s_expression", ""),
            "function": function,
            # GrailQA classes are ontology classes rather than strict
            # type.object.type equality slots; benchmark execution expects
            # descendants admitted through the Freebase type hierarchy.
            "include_subtypes": True,
        },
    )
