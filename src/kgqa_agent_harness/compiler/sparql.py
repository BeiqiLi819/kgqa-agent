from __future__ import annotations

from collections import defaultdict
import json
import re
from typing import Any

from lark import Lark, Transformer, UnexpectedInput

from ..models import DatasetRecord, FormalQuery, QueryConstraint, QueryEdge, QueryGraph, QueryNode, QueryOrdering
from .base import CompileError


_GRAPH_GRAMMAR = r"""
start: statement*
?statement: triple_stmt DOT? | group
group: LBRACE statement* RBRACE
triple_stmt: term predicate_object (SEMICOLON predicate_object)*
predicate_object: term term
?term: VAR | STRING | NUMBER | FULL_IRI | IRI
VAR: /\?[A-Za-z_][A-Za-z0-9_]*/
STRING: /\"(?:[^\"\\]|\\.)*\"(?:(?:\^\^[A-Za-z0-9_:.-]+)|(?:@[A-Za-z-]+))?/
NUMBER: /[-+]?\d+(?:\.\d+)?/
IRI: /(?:ns:)?[A-Za-z_][A-Za-z0-9_.]*/
FULL_IRI: /<[^<>"{}|^`\\\x00-\x20]+>/
DOT: "."
SEMICOLON: ";"
LBRACE: "{"
RBRACE: "}"
%import common.WS
%ignore WS
"""


class _TripleTransformer(Transformer):
    def predicate_object(self, items: list[Any]) -> tuple[str, str]:
        return str(items[0]), str(items[1])

    def triple_stmt(self, items: list[Any]) -> list[tuple[str, str, str]]:
        values = [item for item in items if str(item) != ";"]
        head = str(values[0])
        return [(head, predicate, tail) for predicate, tail in values[1:]]

    def statement(self, items: list[Any]) -> Any:
        return items[0] if items else []

    def group(self, items: list[Any]) -> list[Any]:
        return [item for item in items if str(item) not in {"{", "}"}]

    def start(self, items: list[Any]) -> list[tuple[str, str, str]]:
        triples: list[tuple[str, str, str]] = []

        def collect(value: Any) -> None:
            if isinstance(value, tuple) and len(value) == 3:
                triples.append(value)
            elif isinstance(value, list):
                for child in value:
                    collect(child)

        collect(items)
        return triples


_GRAPH_PARSER = Lark(_GRAPH_GRAMMAR, parser="lalr", transformer=_TripleTransformer())
_VAR_RE = re.compile(r"^\?[A-Za-z_][A-Za-z0-9_]*$")
_ENTITY_RE = re.compile(r"^(?:ns:)?([mg]\.[A-Za-z0-9_]+)$")
_SCHEMA_ENTITY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+$")
_EXTERNAL_IRI_RE = re.compile(r"^https?://\S+$")
_RELATION_RE = re.compile(r"^(?:ns:)?([A-Za-z_][A-Za-z0-9_.]*)$")


def _clean_term(value: str) -> str:
    value = str(value).strip()
    if value.startswith("<") and value.endswith(">"):
        return value[1:-1]
    return value[3:] if value.startswith("ns:") else value


def _strip_prefixes_and_comments(value: str) -> str:
    lines: list[str] = []
    for line in value.replace("\r\n", "\n").splitlines():
        if re.match(r"^\s*PREFIX\s+", line, re.I) or re.match(r"^\s*#", line):
            continue
        quote = False
        escaped = False
        output: list[str] = []
        for char in line:
            if quote:
                output.append(char)
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quote = False
            elif char == '"':
                quote = True
                output.append(char)
            elif char == "#":
                break
            else:
                output.append(char)
        lines.append("".join(output))
    return "\n".join(lines)


def _balanced(value: str, start: int, opening: str, closing: str) -> tuple[str, int]:
    depth = 0
    quote = False
    escaped = False
    for index in range(start, len(value)):
        char = value[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quote = False
            continue
        if char == '"':
            quote = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return value[start + 1 : index], index
    raise CompileError(f"unclosed {opening} block")


def _extract_filters(body: str) -> tuple[str, list[str]]:
    output = list(body)
    filters: list[str] = []
    covered = -1
    for match in re.finditer(r"\bFILTER\s*\(", body, re.I):
        if match.start() < covered:
            continue
        open_at = body.find("(", match.start())
        inner, end_at = _balanced(body, open_at, "(", ")")
        filters.append(inner)
        covered = end_at + 1
        for index in range(match.start(), end_at + 1):
            output[index] = " "
    return "".join(output), filters


def _extract_union(body: str) -> tuple[str, list[str]]:
    match = re.search(r"\bUNION\b", body, re.I)
    if not match:
        return body, []
    left_end = body.rfind("}", 0, match.start())
    right_start = body.find("{", match.end())
    if left_end < 0 or right_start < 0:
        raise CompileError("malformed UNION", syntax=body[:240])
    depth = 0
    left_start = -1
    for index in range(left_end, -1, -1):
        if body[index] == "}":
            depth += 1
        elif body[index] == "{":
            depth -= 1
            if depth == 0:
                left_start = index
                break
    if left_start < 0:
        raise CompileError("malformed UNION left group")
    right_body, right_end = _balanced(body, right_start, "{", "}")
    common = body[:left_start] + " " + body[right_end + 1 :]
    return common, [body[left_start + 1 : left_end], right_body]


def _parse_triples(value: str) -> list[tuple[str, str, str]]:
    cleaned = value.strip()
    if not cleaned:
        return []
    try:
        parsed = _GRAPH_PARSER.parse(cleaned)
    except UnexpectedInput as exc:
        raise CompileError("unsupported graph statement", syntax=exc.get_context(cleaned, span=80).strip()) from exc
    triples: list[tuple[str, str, str]] = []
    for head, relation, tail in parsed:
        if str(relation).startswith("?"):
            raise CompileError("variable predicates are unsupported", syntax=str(relation))
        relation_match = _RELATION_RE.fullmatch(str(relation))
        if relation_match is None or relation_match.group(1).startswith(("m.", "g.")):
            raise CompileError("invalid relation identifier", syntax=str(relation))
        triples.append((_clean_term(head), relation_match.group(1), _clean_term(tail)))
    return triples


def _literal_value(value: str) -> tuple[str, str]:
    value = str(value).strip()
    match = re.match(r'^"((?:[^"\\]|\\.)*)"(?:\^\^([A-Za-z0-9_:.-]+)|@[A-Za-z-]+)?$', value, re.S)
    if match:
        encoded = match.group(1)
        try:
            decoded = json.loads(f'"{encoded}"')
        except json.JSONDecodeError:
            decoded = encoded.replace(r'\"', '"').replace(r"\\", "\\")
        return decoded, str(match.group(2) or "string")
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value):
        return value, "number"
    return _clean_term(value), ""


def _parse_filter(raw: str, index: int) -> tuple[str, QueryConstraint | None]:
    if re.search(r"isLiteral|langMatches|\blang\s*\(", raw, re.I):
        return "ignored", None
    guard = re.fullmatch(
        r"\s*(\?[A-Za-z_]\w*)\s*!=\s*(\?[A-Za-z_]\w*|ns:[mg]\.[A-Za-z0-9_]+)\s*",
        raw,
    )
    if guard:
        return "projection_guard", QueryConstraint(
            constraint_id=f"projection_guard_{index}",
            kind="not_equal_variable" if guard.group(2).startswith("?") else "not_equal_entity",
            source=guard.group(1),
            operator="!=",
            value=_clean_term(guard.group(2)),
        )
    correlated_temporal = re.search(
        r"NOT\s+EXISTS\s*\{\s*(?P<source>\?\w+)\s+ns:(?P<relation>[\w.]+)\s+\?\w+\s*\}\s*\|\|\s*"
        r"EXISTS\s*\{\s*(?P=source)\s+ns:(?P=relation)\s+(?P<bound>\?\w+)\s*\.\s*"
        r"FILTER\s*\(\s*xsd:(?:dateTime|datetime|date)\s*\(\s*(?P=bound)\s*\)\s*-\s*"
        r"xsd:(?:dateTime|datetime|date)\s*\(\s*(?P<reference>\?\w+)\s*\)\s*"
        r"(?P<operator><=|>=|=|<|>)\s*0\s*\)",
        raw,
        re.I | re.S,
    )
    if correlated_temporal:
        return "temporal", QueryConstraint(
            constraint_id=f"temporal_variable_{index}",
            kind="temporal_variable",
            source=correlated_temporal.group("source"),
            operator=correlated_temporal.group("operator"),
            value=correlated_temporal.group("reference"),
            value_type="datetime",
            relation_path=(correlated_temporal.group("relation"),),
            allow_missing=True,
        )
    temporal = re.search(
        r"NOT\s+EXISTS\s*\{\s*(\?\w+)\s+ns:([\w.]+)\s+\?\w+\s*\}\s*\|\|\s*"
        r"EXISTS\s*\{\s*\1\s+ns:\2\s+(\?\w+)\s*\.\s*FILTER\s*\(\s*"
        r"(?:xsd:(?:dateTime|datetime|date)\s*\()?\s*\3\s*\)?\s*(<=|>=|=|<|>)\s*([^\)]+)",
        raw,
        re.I | re.S,
    )
    if temporal:
        value, value_type = _literal_value(temporal.group(5).strip())
        return "temporal", QueryConstraint(
            constraint_id=f"temporal_{index}", kind="temporal", source=temporal.group(1),
            operator=temporal.group(4), value=value, value_type=value_type or "datetime",
            relation_path=(temporal.group(2),), allow_missing=True,
        )
    date_difference = re.fullmatch(
        r"\s*xsd:(?:dateTime|datetime|date)\s*\(\s*(\?\w+)\s*\)\s*-\s*"
        r"xsd:(?:dateTime|datetime|date)\s*\(\s*(\?\w+)\s*\)\s*"
        r"(<=|>=|=|<|>)\s*0\s*",
        raw,
        re.I | re.S,
    )
    if date_difference:
        return "comparison", QueryConstraint(
            constraint_id=f"date_difference_{index}",
            kind="variable_comparison",
            source=date_difference.group(1),
            operator=date_difference.group(3),
            value=date_difference.group(2),
            value_type="datetime",
        )
    casted_comparison = re.fullmatch(
        r"\s*(?:xsd:[A-Za-z]+\s*\()?\s*(\?\w+)\s*\)?\s*"
        r"(<=|>=|!=|=|<|>)\s*"
        r"(?:xsd:[A-Za-z]+\s*\()?\s*(\?\w+)\s*\)?\s*",
        raw,
        re.I | re.S,
    )
    if casted_comparison:
        return "comparison", QueryConstraint(
            constraint_id=f"casted_comparison_{index}",
            kind="variable_comparison",
            source=casted_comparison.group(1),
            operator=casted_comparison.group(2),
            value=casted_comparison.group(3),
        )
    equality_parts = re.split(r"\s*\|\|\s*", raw.strip())
    entity_equalities = [
        re.fullmatch(
            r"\s*\(*\s*(\?[A-Za-z_]\w*)\s*=\s*(ns:[mg]\.[A-Za-z0-9_]+)\s*\)*\s*",
            part,
        )
        for part in equality_parts
    ]
    if entity_equalities and all(entity_equalities):
        variables = {match.group(1) for match in entity_equalities if match is not None}
        if len(variables) == 1:
            values = tuple(
                _clean_term(match.group(2))
                for match in entity_equalities
                if match is not None
            )
            return "entity_membership", QueryConstraint(
                constraint_id=f"entity_membership_{index}",
                kind="entity_membership",
                source=next(iter(variables)),
                operator="in",
                value=values[0],
                values=values,
            )
    simple = re.search(
        r"(?:str|xsd:(?:integer|float|double|decimal|dateTime|datetime|date))?\s*\(?(\?[A-Za-z_]\w*)\)?\s*"
        r"(<=|>=|!=|=|<|>)\s*(.+?)\s*$", raw, re.I | re.S,
    )
    if not simple:
        raise CompileError("unsupported FILTER expression", syntax=" ".join(raw.split())[:240])
    right = simple.group(3).strip()
    if _VAR_RE.fullmatch(right):
        return "comparison", QueryConstraint(
            constraint_id=f"comparison_{index}", kind="variable_comparison", source=simple.group(1),
            operator=simple.group(2), value=right,
        )
    value, value_type = _literal_value(right)
    return "literal", QueryConstraint(
        constraint_id=f"literal_{index}", kind="literal", source=simple.group(1),
        operator=simple.group(2), value=value, value_type=value_type,
    )


def compile_sparql(record: DatasetRecord, formal: FormalQuery) -> QueryGraph:
    source = str(formal.value or "")
    if re.search(r"ns:[^\s{}]+\|\|", source):
        raise CompileError("damaged relation identifier", status="dataset_invalid", syntax="||")
    text = _strip_prefixes_and_comments(source)
    select = re.search(r"SELECT\s+(DISTINCT\s+)?(.+?)\s+WHERE\s*\{", text, re.I | re.S)
    if not select:
        raise CompileError("expected SELECT ... WHERE")
    count_match = re.search(r"COUNT\s*\(\s*(?:DISTINCT\s+)?(\?\w+)\s*\)", select.group(2), re.I)
    answer_slots = [count_match.group(1)] if count_match else re.findall(r"\?[A-Za-z_]\w*", select.group(2))
    if not answer_slots:
        raise CompileError("answer variable not found")
    body, close_at = _balanced(text, text.find("{", select.end() - 1), "{", "}")
    suffix = text[close_at + 1 :]
    body_without_filters, raw_filters = _extract_filters(body)
    body_without_filters = re.sub(r"(?m)^\s*\.\s*$", "", body_without_filters)
    common, union_bodies = _extract_union(body_without_filters)
    grouped_triples = [(*triple, "main") for triple in _parse_triples(common)]
    for branch_index, branch in enumerate(union_bodies):
        grouped_triples.extend((*triple, f"union_{branch_index}") for triple in _parse_triples(branch))
    if not grouped_triples:
        raise CompileError("query has no triple patterns")
    literal_constraints: list[QueryConstraint] = []
    temporal_constraints: list[QueryConstraint] = []
    for index, raw in enumerate(raw_filters):
        kind, constraint = _parse_filter(raw, index)
        if constraint is None:
            continue
        (temporal_constraints if kind == "temporal" else literal_constraints).append(constraint)
    ordering: list[QueryOrdering] = []
    order_match = re.search(
        r"ORDER\s+BY\s+(?:(ASC|DESC)\s*\()?\s*(?:(xsd:\w+)\s*\()?\s*(\?\w+)",
        suffix,
        re.I,
    )
    if order_match:
        ordering.append(
            QueryOrdering(
                variable=order_match.group(3),
                direction=(order_match.group(1) or "ASC").upper(),
                cast=order_match.group(2) or "",
            )
        )
    group_match = re.search(
        r"\bGROUP\s+BY\s+(.+?)(?=\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|\bOFFSET\b|$)",
        suffix,
        re.I | re.S,
    )
    group_by = re.findall(r"\?[A-Za-z_]\w*", group_match.group(1)) if group_match else []
    having_constraints: list[QueryConstraint] = []
    for index, having_match in enumerate(
        re.finditer(
            r"\bHAVING\s*\(?\s*COUNT\s*\(\s*(DISTINCT\s+)?(\?[A-Za-z_]\w*)\s*\)"
            r"\s*(<=|>=|=|<|>)\s*(\d+)\s*\)?",
            suffix,
            re.I | re.S,
        )
    ):
        having_constraints.append(
            QueryConstraint(
                constraint_id=f"having_count_{index}",
                kind="group_count",
                source=having_match.group(2),
                operator=having_match.group(3),
                value=having_match.group(4),
                value_type="distinct" if having_match.group(1) else "count",
                values=tuple(group_by),
            )
        )
    limit_match = re.search(r"\bLIMIT\s+(\d+)", suffix, re.I)
    offset_match = re.search(r"\bOFFSET\s+(\d+)", suffix, re.I)
    roles: dict[str, set[str]] = defaultdict(set)
    for answer in answer_slots:
        roles[answer].add("answer")
    if any(
        str(answer.get("kind", "")).casefold() == "literal"
        for answer in formal.metadata.get("answers", [])
    ):
        for answer in answer_slots:
            roles[answer].add("attribute_value")
    for constraint in literal_constraints + temporal_constraints:
        if constraint.kind in {"literal", "variable_comparison"}:
            roles[constraint.source].add("constraint_value")
            if constraint.kind == "variable_comparison" and _VAR_RE.fullmatch(constraint.value):
                roles[constraint.value].add("constraint_value")
        elif constraint.kind == "temporal":
            roles[constraint.source].add("constraint_source" if constraint.relation_path else "constraint_value")
        elif constraint.kind == "temporal_variable":
            roles[constraint.source].add("constraint_source")
            roles[constraint.value].add("constraint_value")
    for item in ordering:
        roles[item.variable].add("attribute_value")
    type_constraints: list[QueryConstraint] = []
    executable_triples: list[tuple[str, str, str, str]] = []
    type_terms: set[str] = set()
    for index, (head, relation, tail, group) in enumerate(grouped_triples):
        if relation == "type.object.type" and not _VAR_RE.fullmatch(tail) and not _ENTITY_RE.fullmatch(tail):
            type_constraints.append(
                QueryConstraint(
                    constraint_id=f"type_{index}",
                    kind="type",
                    source=head,
                    operator="is_a",
                    value=tail,
                )
            )
            type_terms.add(tail)
        else:
            executable_triples.append((head, relation, tail, group))
    grouped_triples = executable_triples
    terms = {term for head, _, tail, _ in grouped_triples for term in (head, tail)}
    terms.update(constraint.source for constraint in type_constraints)
    nodes: list[QueryNode] = []
    anchors: list[str] = []
    for term in sorted(terms):
        entity = _ENTITY_RE.fullmatch(term)
        if _VAR_RE.fullmatch(term):
            nodes.append(QueryNode(node_id=term, kind="variable", roles=tuple(sorted(roles[term]))))
        elif entity:
            value = entity.group(1); anchors.append(value)
            nodes.append(QueryNode(node_id=value, kind="entity", value=value, roles=("anchor",)))
        elif _EXTERNAL_IRI_RE.fullmatch(term):
            anchors.append(term)
            nodes.append(QueryNode(node_id=term, kind="entity", value=term, roles=("anchor",)))
        elif _SCHEMA_ENTITY_RE.fullmatch(term):
            # Freebase schema/type constants can be ordinary edge targets, for
            # example `?x kg.object_profile.prominent_type location.location`.
            # They are graph nodes rather than unquoted string literals.
            anchors.append(term)
            nodes.append(QueryNode(node_id=term, kind="entity", value=term, roles=("anchor",)))
        else:
            value, value_type = _literal_value(term)
            nodes.append(QueryNode(node_id=term, kind="literal", value=value, value_type=value_type))
    edges = [QueryEdge(edge_id=f"edge_{index}", head=head, relation=relation, tail=tail, group=group)
             for index, (head, relation, tail, group) in enumerate(grouped_triples)]
    return QueryGraph(
        dataset=record.dataset, split=record.split, sample_id=formal.query_id or record.sample_id,
        question=record.question, nodes=nodes, edges=edges, answer_slots=answer_slots,
        anchors=list(dict.fromkeys(anchors)), literal_constraints=literal_constraints,
        temporal_constraints=temporal_constraints, type_constraints=type_constraints,
        union_groups=[f"union_{index}" for index in range(len(union_bodies))], ordering=ordering,
        aggregation="count" if count_match else "", group_by=group_by,
        having_constraints=having_constraints,
        limit=int(limit_match.group(1)) if limit_match else None,
        offset=int(offset_match.group(1)) if offset_match else 0,
        distinct=bool(select.group(1)), source_formal_kind=formal.kind, source_formal=source,
        metadata={"parent_sample_id": record.sample_id},
    )
