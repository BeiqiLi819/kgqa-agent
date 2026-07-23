from __future__ import annotations

import re

from ..models import DatasetRecord, FormalQuery, QueryConstraint, QueryEdge, QueryGraph, QueryNode, QueryOrdering
from .base import CompileError


_OPERATOR_MAP = {"Equal": "=", "LessOrEqual": "<=", "GreaterOrEqual": ">="}


def _chain_directions(sparql: str, anchor: str, relations: list[str]) -> list[str]:
    directions: list[str] = []
    current = anchor
    term = r"(?:ns:[A-Za-z0-9_.]+|\?[A-Za-z_]\w*)"
    for relation in relations:
        match = re.search(
            rf"({term})\s+ns:{re.escape(relation)}\s+({term})",
            sparql,
        )
        if not match:
            directions.append("forward")
            continue
        head = match.group(1).removeprefix("ns:")
        tail = match.group(2).removeprefix("ns:")
        if head == current:
            directions.append("forward")
            current = tail
        elif tail == current:
            directions.append("reverse")
            current = head
        else:
            directions.append("forward")
            current = tail
    return directions


def compile_webqsp_parse(record: DatasetRecord, formal: FormalQuery) -> QueryGraph:
    value = dict(formal.value)
    anchor = str(value.get("TopicEntityMid") or "")
    relations = [str(item) for item in value.get("InferentialChain") or []]
    sparql = str(value.get("Sparql", ""))
    if sparql.lstrip().startswith("#MANUAL SPARQL"):
        from .sparql import compile_sparql

        graph = compile_sparql(
            record,
            FormalQuery(
                kind="sparql",
                value=sparql,
                query_id=formal.query_id,
                metadata=dict(formal.metadata),
            ),
        )
        graph.source_formal_kind = "webqsp_manual_sparql"
        graph.metadata.update(
            {
                "parent_sample_id": record.sample_id,
                "gold_answers": formal.metadata.get("answers", []),
                "native_parse_fallback": "manual_sparql",
            }
        )
        return graph
    if anchor and not relations and sparql:
        from .sparql import compile_sparql

        graph = compile_sparql(
            record,
            FormalQuery(
                kind="sparql",
                value=sparql,
                query_id=formal.query_id,
                metadata=dict(formal.metadata),
            ),
        )
        graph.source_formal_kind = "webqsp_sparql_fallback"
        graph.metadata.update(
            {
                "parent_sample_id": record.sample_id,
                "gold_answers": formal.metadata.get("answers", []),
                "native_parse_fallback": "sparql",
            }
        )
        return graph
    if not anchor or not relations:
        raise CompileError("WebQSP parse has no executable anchor/relation chain")
    nodes = [QueryNode(node_id=anchor, kind="entity", value=anchor, roles=("anchor",))]
    edges: list[QueryEdge] = []
    chain_nodes: list[str] = []
    current = anchor
    directions = _chain_directions(str(value.get("Sparql", "")), anchor, relations)
    answer_is_literal = any(
        str(answer.get("kind", "")).casefold() == "literal"
        for answer in formal.metadata.get("answers", [])
    )
    for index, (relation, direction) in enumerate(zip(relations, directions)):
        target = "?x" if index == len(relations) - 1 else f"?v{index}"
        chain_nodes.append(target)
        roles = ("answer", "attribute_value") if target == "?x" and answer_is_literal else (("answer",) if target == "?x" else ())
        nodes.append(QueryNode(node_id=target, kind="variable", roles=roles))
        edges.append(
            QueryEdge(
                edge_id=f"edge_{index}",
                head=current if direction == "forward" else target,
                relation=relation,
                tail=target if direction == "forward" else current,
            )
        )
        current = target
    literal_constraints: list[QueryConstraint] = []
    temporal_constraints: list[QueryConstraint] = []
    literal_constraints.append(
        QueryConstraint(
            constraint_id="exclude_topic_entity",
            kind="not_equal_entity",
            source="?x",
            operator="!=",
            value=anchor,
        )
    )
    for index, constraint in enumerate(value.get("Constraints") or []):
        source_index = int(constraint.get("SourceNodeIndex", len(chain_nodes) - 1))
        if source_index < 0 or source_index >= len(chain_nodes):
            raise CompileError("WebQSP constraint references an invalid source node")
        source = chain_nodes[source_index]
        operator = _OPERATOR_MAP.get(str(constraint.get("Operator")))
        if not operator:
            raise CompileError(f"unsupported WebQSP operator: {constraint.get('Operator')}")
        relation = str(constraint.get("NodePredicate") or "")
        argument = str(constraint.get("Argument") or "")
        if str(constraint.get("ArgumentType", "")).casefold() == "entity":
            target = f"constraint_entity_{index}"
            nodes.append(QueryNode(node_id=target, kind="entity", value=argument, roles=("constraint",)))
            edges.append(QueryEdge(edge_id=f"constraint_edge_{index}", head=source, relation=relation, tail=target))
        else:
            target = f"?constraint_{index}"
            value_type = str(constraint.get("ValueType", ""))
            nodes.append(QueryNode(node_id=target, kind="variable", value_type=value_type, roles=("constraint_value",)))
            edges.append(QueryEdge(edge_id=f"constraint_edge_{index}", head=source, relation=relation, tail=target))
            spec = QueryConstraint(
                constraint_id=f"constraint_{index}", kind="temporal" if value_type.casefold() == "datetime" else "literal",
                source=target, operator=operator, value=argument, value_type=value_type, allow_missing=bool(value.get("Time")),
            )
            (temporal_constraints if spec.kind == "temporal" else literal_constraints).append(spec)
    ordering: list[QueryOrdering] = []
    order = value.get("Order")
    limit = None
    offset = 0
    if order:
        source_index = int(order.get("SourceNodeIndex", len(chain_nodes) - 1))
        source = chain_nodes[source_index]
        order_relation = str(order.get("NodePredicate") or "")
        if order_relation:
            target = "?order_value"
            nodes.append(QueryNode(node_id=target, kind="variable", value_type=str(order.get("ValueType", "")), roles=("attribute_value",)))
            edges.append(QueryEdge(edge_id="order_edge", head=source, relation=order_relation, tail=target))
        else:
            target = chain_nodes[-1]
        sparql = str(value.get("Sparql", ""))
        cast_match = re.search(
            r"ORDER\s+BY\s+(?:(?:ASC|DESC)\s*\()?\s*(xsd:\w+)\s*\(",
            sparql,
            re.I,
        )
        ordering.append(
            QueryOrdering(
                variable=target,
                direction="DESC"
                if str(order.get("SortOrder", "")).casefold() == "descending"
                else "ASC",
                value_type=str(order.get("ValueType", "")),
                cast=cast_match.group(1) if cast_match else "",
            )
        )
        limit = int(order.get("Count", 1))
        offset = int(order.get("Start", 0))
    return QueryGraph(
        dataset=record.dataset, split=record.split, sample_id=formal.query_id or record.sample_id,
        question=record.question, nodes=nodes, edges=edges, answer_slots=["?x"], anchors=[anchor],
        literal_constraints=literal_constraints, temporal_constraints=temporal_constraints,
        ordering=ordering, limit=limit, offset=offset, source_formal_kind=formal.kind, source_formal=value,
        metadata={"parent_sample_id": record.sample_id, "gold_answers": formal.metadata.get("answers", []),
                  "sparql_cross_check": value.get("Sparql", "")},
    )
