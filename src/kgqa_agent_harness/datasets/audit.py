from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from ..models import FormalQuery


_ENTITY_RE = re.compile(r"(?:ns:|http://rdf\.freebase\.com/ns/)([mg]\.[A-Za-z0-9_]+)")
_PREDICATE_RE = re.compile(
    r"(?:\?[A-Za-z_]\w*|(?:ns:)?[mg]\.[A-Za-z0-9_]+)\s+"
    r"(?:ns:|http://rdf\.freebase\.com/ns/)([A-Za-z_][A-Za-z0-9_.]*)\s+"
)
_LITERAL_RE = re.compile(r'"((?:[^"\\]|\\.)*)"(?:\^\^[A-Za-z0-9_:.-]+|@[A-Za-z-]+)?')
_EMPTY_SENTINELS = {"", "none", "null"}


def _relation_value(value: Any) -> str | None:
    relation = str(value or "").strip()
    return None if relation.casefold() in _EMPTY_SENTINELS else relation


@dataclass
class FormalSymbols:
    entities: set[str] = field(default_factory=set)
    relations: set[str] = field(default_factory=set)
    types: set[str] = field(default_factory=set)
    literals: set[str] = field(default_factory=set)
    operators: set[str] = field(default_factory=set)
    manual_relations: set[str] = field(default_factory=set)

    def merge(self, other: "FormalSymbols") -> None:
        for name in ("entities", "relations", "types", "literals", "operators", "manual_relations"):
            getattr(self, name).update(getattr(other, name))


def _sparql_symbols(value: str) -> FormalSymbols:
    result = FormalSymbols()
    result.entities.update(_ENTITY_RE.findall(value))
    relations = set(_PREDICATE_RE.findall(value))
    result.relations.update(relations)
    result.literals.update(match.group(1) for match in _LITERAL_RE.finditer(value))
    if re.search(r"ORDER\s+BY", value, re.I): result.operators.add("order")
    if re.search(r"COUNT\s*\(", value, re.I): result.operators.add("count")
    if re.search(r"\bUNION\b", value, re.I): result.operators.add("union")
    result.operators.update(re.findall(r"(?<![!<>])(?:<=|>=|!=|=|<|>)", value))
    if "#MANUAL SPARQL" in value:
        result.manual_relations.update(relations)
    return result


def extract_formal_symbols(dataset: Any) -> FormalSymbols:
    result = FormalSymbols()
    if isinstance(dataset, dict) and isinstance(dataset.get("Questions"), list):
        for question in dataset["Questions"]:
            for parse in question.get("Parses", []):
                result.merge(_sparql_symbols(str(parse.get("Sparql", ""))))
                result.entities.update(
                    value for value in [str(parse.get("TopicEntityMid", ""))] if value.startswith(("m.", "g."))
                )
                result.relations.update(
                    relation
                    for value in parse.get("InferentialChain") or []
                    if (relation := _relation_value(value)) is not None
                )
                for constraint in parse.get("Constraints") or []:
                    relation = _relation_value(constraint.get("NodePredicate"))
                    if relation:
                        result.relations.add(relation)
                    argument = str(constraint.get("Argument", ""))
                    if argument.startswith(("m.", "g.")): result.entities.add(argument)
                    elif argument: result.literals.add(argument)
                    if constraint.get("Operator"): result.operators.add(str(constraint["Operator"]))
        return result
    if not isinstance(dataset, list):
        return result
    for item in dataset:
        if item.get("graph_query"):
            graph = item["graph_query"]
            result.relations.update(
                relation
                for edge in graph.get("edges", [])
                if (relation := _relation_value(edge.get("relation"))) is not None
            )
            for node in graph.get("nodes", []):
                value = str(node.get("id", ""))
                if node.get("node_type") == "entity": result.entities.add(value)
                elif node.get("node_type") == "class": result.types.add(str(node.get("class") or value))
                elif node.get("node_type") == "literal": result.literals.add(value.split("^^", 1)[0])
            if item.get("function"): result.operators.add(str(item["function"]))
        elif item.get("sparql"):
            result.merge(_sparql_symbols(str(item["sparql"])))
    return result


def extract_formal_query_symbols(formal: FormalQuery) -> FormalSymbols:
    if formal.kind == "sparql":
        return _sparql_symbols(str(formal.value))
    result = FormalSymbols()
    if formal.kind == "webqsp_parse" and isinstance(formal.value, dict):
        value = formal.value
        result.merge(_sparql_symbols(str(value.get("Sparql", ""))))
        topic = str(value.get("TopicEntityMid", ""))
        if topic.startswith(("m.", "g.")):
            result.entities.add(topic)
        result.relations.update(
            relation
            for item in value.get("InferentialChain") or []
            if (relation := _relation_value(item)) is not None
        )
        for constraint in value.get("Constraints") or []:
            relation = _relation_value(constraint.get("NodePredicate"))
            if relation:
                result.relations.add(relation)
            argument = str(constraint.get("Argument", ""))
            if argument.startswith(("m.", "g.")):
                result.entities.add(argument)
            elif argument:
                result.literals.add(argument)
        return result
    if formal.kind == "grail_graph_query" and isinstance(formal.value, dict):
        for edge in formal.value.get("edges", []):
            relation = _relation_value(edge.get("relation"))
            if relation:
                result.relations.add(relation)
        for node in formal.value.get("nodes", []):
            value = str(node.get("id", ""))
            if node.get("node_type") == "entity":
                result.entities.add(value)
            elif node.get("node_type") == "class":
                result.types.add(str(node.get("class") or value))
            elif node.get("node_type") == "literal":
                result.literals.add(value.split("^^", 1)[0])
        return result
    return result
