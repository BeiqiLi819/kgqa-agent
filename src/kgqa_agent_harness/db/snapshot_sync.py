from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable

from ..snapshot_audit import _normalize_answer, _normalize_qlever_query
from .common import normalize_text
from .qlever_patch import _ensure_nodes, _ensure_relations, _literal_row, _post_sparql
from .retention import TYPE_PARENT_PREDICATES, TYPE_PREDICATE


LOGGER = logging.getLogger(__name__)
SYNC_CATEGORIES = {
    "local_missing_qlever_patchable",
    "local_db_divergence_qlever_matches_gold",
    "ordered_result_diff_qlever_matches_gold",
}
FREEBASE_NS = "http://rdf.freebase.com/ns/"
PRIMITIVE_TYPES = {
    "type.boolean", "type.datetime", "type.enumeration", "type.float",
    "type.int", "type.key", "type.rawstring", "type.text", "type.uri",
}


@dataclass(frozen=True)
class QLeverSnapshotSyncOptions:
    audit: Path
    executions: tuple[Path, ...]
    truth_db: Path
    runtime_db: Path
    staging_dir: Path
    endpoint: str = "https://qlever.dev/api/freebase"
    apply: bool = False
    timeout_seconds: int = 120
    retries: int = 5
    max_proof_rows: int = 20_000
    progress_every: int = 10
    limit: int | None = None
    reuse_fetched: Path | None = None


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc


def _execution_map(paths: tuple[Path, ...], required: set[tuple[str, str, str]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in paths:
        for row in _iter_jsonl(path):
            key = (str(row.get("dataset", "")), str(row.get("split", "")), str(row.get("sample_id", "")))
            if key in required:
                rows[key] = row
    return rows


def _resource(value: str) -> str:
    value = str(value)
    if value.startswith(FREEBASE_NS):
        value = value[len(FREEBASE_NS) :]
    if value.startswith(("m.", "g.")) or "." in value and not value.startswith(("http://", "https://")):
        return f"ns:{value}"
    if value.startswith(("http://", "https://")):
        return f"<{value}>"
    raise ValueError(f"not a resource: {value!r}")


def _binding_name(node_id: str, node_map: dict[str, dict[str, Any]]) -> str | None:
    if node_id.startswith("?"):
        return node_id
    roles = set(node_map.get(node_id, {}).get("roles", []))
    if roles.intersection({"attribute_value", "constraint_value"}):
        return f"?{node_id}"
    return None


def _node_term(node_id: str, node_map: dict[str, dict[str, Any]]) -> str:
    if variable := _binding_name(node_id, node_map):
        return variable
    # The canonical node id retains SPARQL language/datatype suffixes that the
    # normalized ``value`` field intentionally drops.
    if node_id.startswith(('"', "'")):
        return node_id
    node = node_map.get(node_id, {})
    value = str(node.get("value") or node_id)
    kind = str(node.get("kind", ""))
    if kind in {"entity", "type", "class"} or value.startswith(("m.", "g.", "http://", "https://")):
        return _resource(value)
    if value.startswith(('"', "'")):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _proof_query(query_graph: dict[str, Any], answers: set[str], max_rows: int) -> str:
    nodes = {str(node["node_id"]): node for node in query_graph.get("nodes", [])}
    answer_slots = [str(value) for value in query_graph.get("answer_slots", [])]
    if not answer_slots:
        raise ValueError("query graph has no answer slot")
    variables = sorted(
        {
            variable
            for edge in query_graph.get("edges", [])
            for value in (str(edge["head"]), str(edge["tail"]))
            if (variable := _binding_name(value, nodes))
        }
        | {value for value in answer_slots if value.startswith("?")}
        | {
            str(item.get("source", ""))
            for section in ("type_constraints", "literal_constraints", "temporal_constraints")
            for item in query_graph.get(section, [])
            if str(item.get("source", "")).startswith("?")
        }
    )
    if not variables:
        raise ValueError("query graph has no variables")
    lines: list[str] = []
    entity_answers = sorted(value for value in answers if value.startswith(("m.", "g.", "http://", "https://")))
    if len(answer_slots) == 1 and entity_answers:
        values = " ".join(_resource(value) for value in entity_answers)
        lines.append(f"VALUES {answer_slots[0]} {{ {values} }}")

    by_group: dict[str, list[str]] = {}
    for edge in query_graph.get("edges", []):
        statement = (
            f"{_node_term(str(edge['head']), nodes)} "
            f"ns:{edge['relation']} {_node_term(str(edge['tail']), nodes)} ."
        )
        by_group.setdefault(str(edge.get("group", "main")), []).append(statement)
    lines.extend(by_group.pop("main", []))
    union_groups = [str(value) for value in query_graph.get("union_groups", [])]
    if union_groups:
        branches = []
        for group in union_groups:
            statements = by_group.pop(group, [])
            if statements:
                branches.append("{\n    " + "\n    ".join(statements) + "\n  }")
        if branches:
            lines.append("\n  UNION\n  ".join(branches))
    for statements in by_group.values():
        lines.extend(statements)
    for constraint in query_graph.get("type_constraints", []):
        if str(constraint["value"]) in PRIMITIVE_TYPES:
            continue
        source = _node_term(str(constraint["source"]), nodes)
        lines.append(f"{source} ns:{TYPE_PREDICATE} {_resource(str(constraint['value']))} .")
    selected = " ".join(variables)
    body = "\n  ".join(lines)
    return _normalize_qlever_query(
        f"PREFIX ns: <{FREEBASE_NS}>\nSELECT DISTINCT {selected} WHERE {{\n  {body}\n}}\nLIMIT {max_rows + 1}"
    )


def _binding_value(binding: dict[str, Any]) -> str | dict[str, Any] | None:
    kind = str(binding.get("type", ""))
    value = str(binding.get("value", ""))
    if kind == "uri":
        return value[len(FREEBASE_NS) :] if value.startswith(FREEBASE_NS) else value
    literal = _literal_row(binding)
    return literal if literal is not None else None


def _constant_value(node_id: str, nodes: dict[str, dict[str, Any]]) -> str | dict[str, Any] | None:
    node = nodes.get(node_id, {})
    value = str(node.get("value") or node_id)
    kind = str(node.get("kind", ""))
    if kind in {"entity", "type", "class"} or value.startswith(("m.", "g.", "http://", "https://")):
        return value[len(FREEBASE_NS) :] if value.startswith(FREEBASE_NS) else value
    if kind == "literal" or value.startswith(('"', "'")):
        lexical = value
        if value.startswith(('"', "'")):
            lexical = value[1 : value.rfind(value[0])]
        cleaned = lexical.strip().replace(",", "")
        try:
            value_num = float(cleaned)
        except ValueError:
            value_num = None
        return {
            "value_text": lexical,
            "value_norm": normalize_text(lexical),
            "value_num": value_num,
            "value_date": cleaned[:10] if len(cleaned) >= 4 and cleaned[:4].lstrip("-").isdigit() else None,
            "datatype": str(node.get("value_type", "")),
            "language": "en" if node_id.endswith("@en") else "",
        }
    return value or None


def _row_value(node_id: str, row: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> str | dict[str, Any] | None:
    if variable := _binding_name(node_id, nodes):
        return _binding_value(row.get(variable[1:], {}))
    return _constant_value(node_id, nodes)


def _fact_key(fact: dict[str, Any]) -> str:
    return json.dumps(fact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _facts_from_qlever_rows(query_graph: dict[str, Any], rows: list[dict[str, Any]], answers: set[str]) -> list[dict[str, Any]]:
    nodes = {str(node["node_id"]): node for node in query_graph.get("nodes", [])}
    answer_slots = [str(value) for value in query_graph.get("answer_slots", [])]
    facts: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_answers = {
            _normalize_answer(str(value.get("value", "")))
            for slot in answer_slots
            if (value := row.get(slot.removeprefix("?"), {}))
        }
        if answers and not row_answers.intersection(answers):
            continue
        for edge in query_graph.get("edges", []):
            head = _row_value(str(edge["head"]), row, nodes)
            tail = _row_value(str(edge["tail"]), row, nodes)
            relation = str(edge["relation"])
            if not isinstance(head, str) or tail is None:
                continue
            if relation == TYPE_PREDICATE and isinstance(tail, str):
                fact = {"kind": "entity_type", "entity": head, "type": tail}
            elif relation in TYPE_PARENT_PREDICATES and isinstance(tail, str):
                fact = {"kind": "type_parent", "child": head, "parent": tail, "relation": relation}
            elif isinstance(tail, str):
                fact = {"kind": "entity_edge", "head": head, "relation": relation, "tail": tail}
            else:
                fact = {"kind": "literal_edge", "head": head, "relation": relation, **tail}
            facts[_fact_key(fact)] = fact
        for constraint in query_graph.get("type_constraints", []):
            if str(constraint["value"]) in PRIMITIVE_TYPES:
                continue
            source = _row_value(str(constraint["source"]), row, nodes)
            if isinstance(source, str):
                fact = {"kind": "entity_type", "entity": source, "type": str(constraint["value"])}
                facts[_fact_key(fact)] = fact
    return list(facts.values())


def _local_term(node_id: str, binding: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> str | dict[str, Any] | None:
    variable = _binding_name(node_id, nodes)
    if variable is None:
        return _constant_value(node_id, nodes)
    binding_key = node_id if node_id in binding else variable
    if binding_key not in binding:
        return None
    value = str(binding[binding_key])
    if value.startswith(("m.", "g.", "http://", "https://")):
        return value
    try:
        number = float(value.replace(",", ""))
    except ValueError:
        number = None
    return {
        "value_text": value,
        "value_norm": normalize_text(value),
        "value_num": number,
        "value_date": value[:10] if len(value) >= 4 and value[:4].lstrip("-").isdigit() else None,
        "datatype": "",
        "language": "",
    }


def _facts_for_local_answers(execution_row: dict[str, Any], answers: set[str]) -> list[dict[str, Any]]:
    plan = execution_row.get("tool_plan", {})
    graph = plan.get("query_graph", {})
    nodes = {str(node["node_id"]): node for node in graph.get("nodes", [])}
    answer_slots = [str(value) for value in graph.get("answer_slots", [])]
    facts: dict[str, dict[str, Any]] = {}
    for bundle in (execution_row.get("execution") or {}).get("proof_bundles", []):
        if _normalize_answer(str(bundle.get("answer", ""))) not in answers:
            continue
        for edge in bundle.get("edges", []):
            head = edge.get("head") or edge.get("source_id")
            tail = edge.get("tail") or edge.get("target_id")
            if not head or not tail or not edge.get("relation"):
                continue
            fact = {
                "kind": "entity_edge", "head": str(head),
                "relation": str(edge["relation"]), "tail": str(tail),
            }
            facts[_fact_key(fact)] = fact
        for attribute in bundle.get("attributes", []):
            relation = str(attribute.get("value_relation") or attribute.get("attribute_relation") or "")
            head = str(attribute.get("cvt_id") or attribute.get("source_id") or "")
            if not relation or not head:
                continue
            fact = {
                "kind": "literal_edge", "head": head, "relation": relation,
                "value_text": str(attribute.get("value_text", "")),
                "value_norm": str(attribute.get("value_norm", "")),
                "value_num": attribute.get("value_num"),
                "value_date": attribute.get("value_date"),
                "datatype": str(attribute.get("datatype", "")),
                "language": str(attribute.get("language", "")),
            }
            facts[_fact_key(fact)] = fact
    for binding in (execution_row.get("execution") or {}).get("bindings", []):
        row_answers = {_normalize_answer(str(binding.get(slot, ""))) for slot in answer_slots}
        if not row_answers.intersection(answers):
            continue
        for edge in graph.get("edges", []):
            head = _local_term(str(edge["head"]), binding, nodes)
            tail = _local_term(str(edge["tail"]), binding, nodes)
            relation = str(edge["relation"])
            if not isinstance(head, str) or tail is None:
                continue
            if relation == TYPE_PREDICATE and isinstance(tail, str):
                fact = {"kind": "entity_type", "entity": head, "type": tail}
            elif relation in TYPE_PARENT_PREDICATES and isinstance(tail, str):
                fact = {"kind": "type_parent", "child": head, "parent": tail, "relation": relation}
            elif isinstance(tail, str):
                fact = {"kind": "entity_edge", "head": head, "relation": relation, "tail": tail}
            else:
                fact = {"kind": "literal_edge", "head": head, "relation": relation, **tail}
            facts[_fact_key(fact)] = fact
        for constraint in graph.get("type_constraints", []):
            if str(constraint["value"]) in PRIMITIVE_TYPES:
                continue
            source = _local_term(str(constraint["source"]), binding, nodes)
            if isinstance(source, str):
                fact = {"kind": "entity_type", "entity": source, "type": str(constraint["value"])}
                facts[_fact_key(fact)] = fact
    return list(facts.values())


def _qlever_values(options: QLeverSnapshotSyncOptions, head: str, relation: str, cache: dict[tuple[str, str], list[str | dict[str, Any]]]) -> list[str | dict[str, Any]]:
    key = (head, relation)
    if key in cache:
        return cache[key]
    query = f"PREFIX ns: <{FREEBASE_NS}>\nSELECT DISTINCT ?value WHERE {{ {_resource(head)} ns:{relation} ?value . }}"
    rows = _post_sparql(options, query)
    values = [value for row in rows if (value := _binding_value(row.get("value", {}))) is not None]
    cache[key] = values
    return values


def _fact_exists_qlever(options: QLeverSnapshotSyncOptions, fact: dict[str, Any], cache: dict[tuple[str, str], list[str | dict[str, Any]]]) -> bool:
    kind = str(fact["kind"])
    if kind == "entity_edge":
        values = _qlever_values(options, str(fact["head"]), str(fact["relation"]), cache)
        return str(fact["tail"]) in values
    if kind == "literal_edge":
        values = _qlever_values(options, str(fact["head"]), str(fact["relation"]), cache)
        expected_text = str(fact["value_text"])
        expected_language = str(fact.get("language", ""))
        return any(
            isinstance(value, dict)
            and str(value["value_text"]) == expected_text
            and str(value.get("language", "")) == expected_language
            for value in values
        )
    if kind == "entity_type":
        values = _qlever_values(options, str(fact["entity"]), TYPE_PREDICATE, cache)
        return str(fact["type"]) in values
    if kind == "type_parent":
        values = _qlever_values(options, str(fact["child"]), str(fact["relation"]), cache)
        return str(fact["parent"]) in values
    raise ValueError(f"unknown fact kind: {kind}")


def _fetch_snapshot(options: QLeverSnapshotSyncOptions) -> dict[str, Any]:
    audit_rows = [
        row
        for row in _iter_jsonl(options.audit)
        if str(row.get("category")) in SYNC_CATEGORIES
        and not bool(row.get("qlever_semantics_modified", False))
        and bool(row.get("gold_answers", []))
    ]
    if options.limit is not None:
        audit_rows = audit_rows[: options.limit]
    required = {(str(row["dataset"]), str(row["split"]), str(row["sample_id"])) for row in audit_rows}
    executions = _execution_map(options.executions, required)
    additions: dict[str, dict[str, Any]] = {}
    removals: dict[str, dict[str, Any]] = {}
    sample_reports: list[dict[str, Any]] = []
    value_cache: dict[tuple[str, str], list[str | dict[str, Any]]] = {}
    started = time.perf_counter()
    for index, audit in enumerate(audit_rows, 1):
        key = (str(audit["dataset"]), str(audit["split"]), str(audit["sample_id"]))
        execution = executions.get(key)
        report: dict[str, Any] = {
            "dataset": key[0], "split": key[1], "sample_id": key[2],
            "category": audit.get("category"), "status": "success",
            "addition_count": 0, "removal_count": 0,
        }
        if execution is None or not execution.get("tool_plan", {}).get("query_graph"):
            report.update(status="unsupported", reason="execution or query graph unavailable")
            sample_reports.append(report)
            continue
        graph = execution["tool_plan"]["query_graph"]
        qlever_answers = {str(value) for value in audit.get("qlever_answers", [])}
        local_answers = {str(value) for value in audit.get("local_answers", [])}
        try:
            query = _proof_query(graph, qlever_answers, options.max_proof_rows)
            proof_rows = _post_sparql(options, query)
            if len(proof_rows) > options.max_proof_rows:
                raise RuntimeError(f"proof query exceeded max rows={options.max_proof_rows}")
            rows_for_facts = proof_rows
            if audit.get("category") != "ordered_result_diff_qlever_matches_gold":
                selected: dict[str, dict[str, Any]] = {}
                for proof_row in proof_rows:
                    for slot in graph.get("answer_slots", []):
                        binding = proof_row.get(str(slot).removeprefix("?"), {})
                        answer = _normalize_answer(str(binding.get("value", "")))
                        if answer and answer in qlever_answers and answer not in selected:
                            selected[answer] = proof_row
                rows_for_facts = list(selected.values())
            sample_additions = _facts_from_qlever_rows(graph, rows_for_facts, qlever_answers)
            represented = {
                _normalize_answer(str(row.get(slot.removeprefix("?"), {}).get("value", "")))
                for row in proof_rows
                for slot in graph.get("answer_slots", [])
                if row.get(str(slot).removeprefix("?"))
            }
            if qlever_answers and not qlever_answers <= represented:
                raise RuntimeError(f"proof query did not represent answers={sorted(qlever_answers-represented)}")
            for fact in sample_additions:
                additions[_fact_key(fact)] = fact
            stale_answers = local_answers - qlever_answers
            sample_removals = []
            for fact in _facts_for_local_answers(execution, stale_answers):
                if not _fact_exists_qlever(options, fact, value_cache):
                    removals[_fact_key(fact)] = fact
                    sample_removals.append(fact)
            report.update(
                addition_count=len(sample_additions), removal_count=len(sample_removals),
                proof_row_count=len(proof_rows), proof_query=query,
                unresolved_local_answer_count=len(stale_answers) if stale_answers and not sample_removals else 0,
            )
        except Exception as exc:
            report.update(status="failed", reason=str(exc))
        sample_reports.append(report)
        if options.progress_every > 0 and index % options.progress_every == 0:
            LOGGER.info(
                "[snapshot.sync.fetch] %d/%d additions=%d removals=%d failed=%d elapsed=%.1fs",
                index, len(audit_rows), len(additions), len(removals),
                sum(row["status"] != "success" for row in sample_reports), time.perf_counter() - started,
            )
    for key in set(additions).intersection(removals):
        removals.pop(key, None)
    return {
        "endpoint": options.endpoint,
        "audit": str(options.audit.resolve()),
        "categories": sorted(SYNC_CATEGORIES),
        "additions": list(additions.values()),
        "removals": list(removals.values()),
        "samples": sample_reports,
    }


def _ensure_types(connection: sqlite3.Connection, values: Iterable[str]) -> dict[str, int]:
    unique = sorted(set(str(value) for value in values if str(value)))
    if not unique:
        return {}
    existing = {
        str(key): int(type_id)
        for type_id, key in connection.execute(
            f"SELECT type_id,type_key FROM type_schema WHERE type_key IN ({','.join('?' for _ in unique)})", unique
        )
    }
    next_id = int(connection.execute("SELECT COALESCE(MAX(type_id),0)+1 FROM type_schema").fetchone()[0])
    for value in unique:
        if value not in existing:
            existing[value] = next_id
            connection.execute("INSERT INTO type_schema(type_id,type_key) VALUES (?,?)", (next_id, value))
            next_id += 1
    return existing


def _literal_match_clause(fact: dict[str, Any]) -> tuple[str, tuple[Any, ...]]:
    return (
        "head_id=? AND relation_id=? AND value_norm=?",
        (fact["head_id"], fact["relation_id"], normalize_text(str(fact["value_text"]))),
    )


def _fact_exists_local(connection: sqlite3.Connection, fact: dict[str, Any]) -> bool:
    kind = str(fact["kind"])
    if kind == "entity_edge":
        row = connection.execute(
            "SELECT 1 FROM entity_edge e "
            "JOIN node h ON h.node_id=e.head_id JOIN relation_schema r ON r.relation_id=e.relation_id "
            "JOIN node t ON t.node_id=e.tail_id "
            "WHERE h.node_key=? AND r.relation=? AND t.node_key=? LIMIT 1",
            (fact["head"], fact["relation"], fact["tail"]),
        ).fetchone()
    elif kind == "literal_edge":
        row = connection.execute(
            "SELECT 1 FROM literal_edge e "
            "JOIN node h ON h.node_id=e.head_id JOIN relation_schema r ON r.relation_id=e.relation_id "
            "WHERE h.node_key=? AND r.relation=? AND e.value_text=? AND e.language=? LIMIT 1",
            (fact["head"], fact["relation"], str(fact["value_text"]), str(fact.get("language", ""))),
        ).fetchone()
    elif kind == "entity_type":
        row = connection.execute(
            "SELECT 1 FROM entity_type et JOIN node n ON n.node_id=et.node_id "
            "JOIN type_schema t ON t.type_id=et.type_id "
            "WHERE n.node_key=? AND t.type_key=? LIMIT 1",
            (fact["entity"], fact["type"]),
        ).fetchone()
    elif kind == "type_parent":
        bit = TYPE_PARENT_PREDICATES[str(fact["relation"])]
        row = connection.execute(
            "SELECT 1 FROM type_parent tp JOIN type_schema child ON child.type_id=tp.child_type_id "
            "JOIN type_schema parent ON parent.type_id=tp.parent_type_id "
            "WHERE child.type_key=? AND parent.type_key=? AND (tp.source_mask&?)!=0 LIMIT 1",
            (fact["child"], fact["parent"], bit),
        ).fetchone()
    else:
        raise ValueError(f"unknown fact kind: {kind}")
    return row is not None


def _preview_local_delta(truth_db: Path, fetched: dict[str, Any]) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{truth_db.resolve()}?mode=ro", uri=True)
    try:
        additions = [fact for fact in fetched.get("additions", []) if not _fact_exists_local(connection, fact)]
        removals = [fact for fact in fetched.get("removals", []) if _fact_exists_local(connection, fact)]
    finally:
        connection.close()
    return {
        "addition_counts": dict(Counter(fact["kind"] for fact in additions)),
        "removal_counts": dict(Counter(fact["kind"] for fact in removals)),
        "additions": additions,
        "removals": removals,
    }


def _apply_snapshot(truth_db: Path, fetched: dict[str, Any], patch_id: str) -> dict[str, Any]:
    connection = sqlite3.connect(truth_db)
    connection.execute("PRAGMA busy_timeout=60000")
    additions = list(fetched.get("additions", []))
    removals = list(fetched.get("removals", []))
    node_keys = {
        str(value)
        for fact in [*additions, *removals]
        for value in (fact.get("head"), fact.get("tail"), fact.get("entity"))
        if value
    }
    relations = {
        str(fact["relation"])
        for fact in [*additions, *removals]
        if fact["kind"] in {"entity_edge", "literal_edge"}
    }
    type_keys = {
        str(value)
        for fact in [*additions, *removals]
        for value in (fact.get("type"), fact.get("child"), fact.get("parent"))
        if value
    }
    result: dict[str, Any] = {
        "inserted_entity_edge_ids": [], "inserted_literal_edge_ids": [],
        "deleted_entity_edges": [], "deleted_literal_edges": [],
        "inserted_entity_types": [], "deleted_entity_types": [],
        "inserted_type_parents": [], "deleted_type_parents": [],
        "touched_relations": sorted(relations),
    }
    entity_relation_deltas: Counter[int] = Counter()
    literal_relation_deltas: Counter[int] = Counter()
    try:
        connection.execute("BEGIN IMMEDIATE")
        node_map, _ = _ensure_nodes(connection, node_keys)
        relation_map, _ = _ensure_relations(connection, relations)
        type_map = _ensure_types(connection, type_keys)

        # Remove facts that QLever no longer contains, retaining complete rows for rollback.
        for fact in removals:
            kind = fact["kind"]
            if kind == "entity_edge" and fact["head"] in node_map and fact["tail"] in node_map:
                rows = connection.execute(
                    "SELECT edge_id,head_id,relation_id,tail_id FROM entity_edge WHERE head_id=? AND relation_id=? AND tail_id=?",
                    (node_map[fact["head"]], relation_map[fact["relation"]], node_map[fact["tail"]]),
                ).fetchall()
                result["deleted_entity_edges"].extend([list(row) for row in rows])
                entity_relation_deltas[relation_map[fact["relation"]]] -= len(rows)
                connection.executemany("DELETE FROM entity_edge WHERE edge_id=?", ((row[0],) for row in rows))
            elif kind == "literal_edge" and fact["head"] in node_map:
                rows = connection.execute(
                    "SELECT edge_id,head_id,relation_id,value_text,value_norm,value_num,value_date,datatype,language "
                    "FROM literal_edge WHERE head_id=? AND relation_id=? AND value_text=? AND language=?",
                    (node_map[fact["head"]], relation_map[fact["relation"]], str(fact["value_text"]), str(fact.get("language", ""))),
                ).fetchall()
                result["deleted_literal_edges"].extend([list(row) for row in rows])
                literal_relation_deltas[relation_map[fact["relation"]]] -= len(rows)
                connection.executemany("DELETE FROM literal_edge WHERE edge_id=?", ((row[0],) for row in rows))
            elif kind == "entity_type" and fact["entity"] in node_map:
                pair = (node_map[fact["entity"]], type_map[fact["type"]])
                if connection.execute("SELECT 1 FROM entity_type WHERE node_id=? AND type_id=?", pair).fetchone():
                    result["deleted_entity_types"].append(list(pair))
                    connection.execute("DELETE FROM entity_type WHERE node_id=? AND type_id=?", pair)
            elif kind == "type_parent":
                pair = (type_map[fact["child"]], type_map[fact["parent"]])
                bit = TYPE_PARENT_PREDICATES[fact["relation"]]
                row = connection.execute("SELECT source_mask FROM type_parent WHERE child_type_id=? AND parent_type_id=?", pair).fetchone()
                if row and int(row[0]) & bit:
                    result["deleted_type_parents"].append([*pair, int(row[0])])
                    remaining = int(row[0]) & ~bit
                    if remaining:
                        connection.execute("UPDATE type_parent SET source_mask=? WHERE child_type_id=? AND parent_type_id=?", (remaining, *pair))
                    else:
                        connection.execute("DELETE FROM type_parent WHERE child_type_id=? AND parent_type_id=?", pair)

        next_entity_edge = int(connection.execute("SELECT COALESCE(MAX(edge_id),0)+1 FROM entity_edge").fetchone()[0])
        next_literal_edge = int(connection.execute("SELECT COALESCE(MAX(edge_id),0)+1 FROM literal_edge").fetchone()[0])
        for fact in additions:
            kind = fact["kind"]
            if kind == "entity_edge":
                values = (node_map[fact["head"]], relation_map[fact["relation"]], node_map[fact["tail"]])
                if not connection.execute("SELECT 1 FROM entity_edge WHERE head_id=? AND relation_id=? AND tail_id=?", values).fetchone():
                    connection.execute("INSERT INTO entity_edge(edge_id,head_id,relation_id,tail_id) VALUES (?,?,?,?)", (next_entity_edge, *values))
                    result["inserted_entity_edge_ids"].append(next_entity_edge)
                    entity_relation_deltas[values[1]] += 1
                    next_entity_edge += 1
            elif kind == "literal_edge":
                values = (
                    node_map[fact["head"]], relation_map[fact["relation"]],
                    str(fact["value_text"]), str(fact.get("language", "")),
                )
                if not connection.execute("SELECT 1 FROM literal_edge WHERE head_id=? AND relation_id=? AND value_text=? AND language=?", values).fetchone():
                    connection.execute(
                        "INSERT INTO literal_edge(edge_id,head_id,relation_id,value_text,value_norm,value_num,value_date,datatype,language) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (next_literal_edge, values[0], values[1], fact["value_text"], fact.get("value_norm") or normalize_text(str(fact["value_text"])), fact.get("value_num"), fact.get("value_date"), fact.get("datatype", ""), values[3]),
                    )
                    result["inserted_literal_edge_ids"].append(next_literal_edge)
                    literal_relation_deltas[values[1]] += 1
                    next_literal_edge += 1
            elif kind == "entity_type":
                pair = (node_map[fact["entity"]], type_map[fact["type"]])
                before = connection.total_changes
                connection.execute("INSERT OR IGNORE INTO entity_type(node_id,type_id) VALUES (?,?)", pair)
                if connection.total_changes > before:
                    result["inserted_entity_types"].append(list(pair))
            elif kind == "type_parent":
                pair = (type_map[fact["child"]], type_map[fact["parent"]])
                bit = TYPE_PARENT_PREDICATES[fact["relation"]]
                before = connection.execute("SELECT source_mask FROM type_parent WHERE child_type_id=? AND parent_type_id=?", pair).fetchone()
                connection.execute(
                    "INSERT INTO type_parent(child_type_id,parent_type_id,source_mask) VALUES (?,?,?) "
                    "ON CONFLICT(child_type_id,parent_type_id) DO UPDATE SET source_mask=source_mask|excluded.source_mask",
                    (*pair, bit),
                )
                after = connection.execute("SELECT source_mask FROM type_parent WHERE child_type_id=? AND parent_type_id=?", pair).fetchone()
                if before != after:
                    result["inserted_type_parents"].append([*pair, int(after[0])])

        # New entity->CVT->literal proof paths need the runtime materializer marker.
        connection.execute(
            "INSERT OR IGNORE INTO cvt_node(node_id,source,confidence) "
            "SELECT DISTINCT e.tail_id,'qlever_snapshot',0.9 FROM entity_edge e "
            "WHERE EXISTS (SELECT 1 FROM literal_edge l WHERE l.head_id=e.tail_id) "
            "AND e.edge_id>=?",
            (min(result["inserted_entity_edge_ids"], default=2**63 - 1),),
        )
        # Relation-first COUNT scans are prohibitively expensive on the compact
        # truth tables. Keep statistics exact using the rows changed above.
        changed_relation_ids = set(entity_relation_deltas) | set(literal_relation_deltas)
        for relation_id in changed_relation_ids:
            row = connection.execute(
                "SELECT entity_edge_count,literal_edge_count FROM relation_stats WHERE relation_id=?",
                (relation_id,),
            ).fetchone()
            entity_count = max(0, int(row[0] if row else 0) + entity_relation_deltas[relation_id])
            literal_count = max(0, int(row[1] if row else 0) + literal_relation_deltas[relation_id])
            connection.execute(
                "INSERT INTO relation_stats(relation_id,entity_edge_count,literal_edge_count) VALUES (?,?,?) "
                "ON CONFLICT(relation_id) DO UPDATE SET "
                "entity_edge_count=excluded.entity_edge_count,literal_edge_count=excluded.literal_edge_count",
                (relation_id, entity_count, literal_count),
            )
        result["entity_relation_deltas"] = {
            str(relation_id): delta for relation_id, delta in entity_relation_deltas.items() if delta
        }
        result["literal_relation_deltas"] = {
            str(relation_id): delta for relation_id, delta in literal_relation_deltas.items() if delta
        }
        now = datetime.now(timezone.utc).isoformat()
        connection.execute("INSERT INTO build_manifest(key,value) VALUES ('qlever_snapshot_sync_last',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (patch_id,))
        connection.execute("INSERT INTO build_manifest(key,value) VALUES ('qlever_snapshot_sync_updated_at',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (now,))
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return result


def _sync_runtime(runtime_db: Path, truth_db: Path, applied: dict[str, Any]) -> None:
    connection = sqlite3.connect(runtime_db)
    try:
        source = connection.execute("SELECT value FROM metadata WHERE key='source_truth_db'").fetchone()
        if source is None or Path(str(source[0])).resolve() != truth_db.resolve():
            raise RuntimeError("runtime index does not reference the patched truth database")
        connection.execute("ATTACH DATABASE ? AS truth", (str(truth_db.resolve()),))
        connection.execute("BEGIN IMMEDIATE")
        deleted_entity = [int(row[0]) for row in applied["deleted_entity_edges"]]
        deleted_literal = [int(row[0]) for row in applied["deleted_literal_edges"]]
        if deleted_entity:
            connection.executemany("DELETE FROM cvt_literal WHERE attribute_edge_id=?", ((value,) for value in deleted_entity))
        if deleted_literal:
            connection.executemany("DELETE FROM cvt_literal WHERE value_edge_id=?", ((value,) for value in deleted_literal))
        added_entity = [int(value) for value in applied["inserted_entity_edge_ids"]]
        added_literal = [int(value) for value in applied["inserted_literal_edge_ids"]]
        if added_entity or added_literal:
            conditions = []
            params: list[int] = []
            if added_entity:
                conditions.append(f"attribute_edge.edge_id IN ({','.join('?' for _ in added_entity)})")
                params.extend(added_entity)
            if added_literal:
                conditions.append(f"value_edge.edge_id IN ({','.join('?' for _ in added_literal)})")
                params.extend(added_literal)
            connection.execute(
                "INSERT OR IGNORE INTO cvt_literal(attribute_edge_id,value_edge_id,source_id,attribute_relation_id,cvt_id,value_relation_id,value_norm,value_num,value_date) "
                "SELECT attribute_edge.edge_id,value_edge.edge_id,attribute_edge.head_id,attribute_edge.relation_id,attribute_edge.tail_id,value_edge.relation_id,value_edge.value_norm,value_edge.value_num,value_edge.value_date "
                "FROM truth.cvt_node cvt JOIN truth.entity_edge attribute_edge ON attribute_edge.tail_id=cvt.node_id "
                "JOIN truth.literal_edge value_edge ON value_edge.head_id=cvt.node_id WHERE " + " OR ".join(conditions),
                params,
            )
        for relation in applied["touched_relations"]:
            row = connection.execute(
                "SELECT s.relation_id,s.entity_edge_count,s.literal_edge_count FROM truth.relation_schema r "
                "JOIN truth.relation_stats s ON s.relation_id=r.relation_id WHERE r.relation=?", (relation,)
            ).fetchone()
            if row:
                connection.execute(
                    "INSERT INTO relation_stats(relation_id,entity_edge_count,literal_edge_count) VALUES (?,?,?) "
                    "ON CONFLICT(relation_id) DO UPDATE SET entity_edge_count=excluded.entity_edge_count,literal_edge_count=excluded.literal_edge_count",
                    row,
                )
        stat = truth_db.stat()
        signature = f"{truth_db.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        connection.execute("INSERT INTO metadata(key,value) VALUES ('source_signature',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (signature,))
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def sync_qlever_snapshot(options: QLeverSnapshotSyncOptions) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    patch_id = f"qlever_snapshot_{timestamp}"
    patch_dir = options.staging_dir / "qlever_snapshot_sync" / patch_id
    patch_dir.mkdir(parents=True, exist_ok=False)
    if options.reuse_fetched is not None:
        fetched = json.loads(options.reuse_fetched.read_text(encoding="utf-8"))
        LOGGER.info("[snapshot.sync] reusing reviewed fetch=%s", options.reuse_fetched)
    else:
        fetched = _fetch_snapshot(options)
    fetched_path = patch_dir / "fetched_snapshot.json"
    fetched_path.write_text(json.dumps(fetched, ensure_ascii=False, indent=2), encoding="utf-8")
    local_delta = _preview_local_delta(options.truth_db, fetched)
    local_delta_path = patch_dir / "local_delta_preview.json"
    local_delta_path.write_text(json.dumps(local_delta, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = Counter(fact["kind"] for fact in fetched.get("additions", []))
    removal_counts = Counter(fact["kind"] for fact in fetched.get("removals", []))
    result: dict[str, Any] = {
        "patch_id": patch_id,
        "patch_dir": str(patch_dir.resolve()),
        "fetched_snapshot": str(fetched_path.resolve()),
        "dry_run": not options.apply,
        "sample_count": len(fetched.get("samples", [])),
        "successful_samples": sum(row.get("status") == "success" for row in fetched.get("samples", [])),
        "failed_samples": sum(row.get("status") != "success" for row in fetched.get("samples", [])),
        "addition_counts": dict(counts),
        "removal_counts": dict(removal_counts),
        "local_delta_preview": str(local_delta_path.resolve()),
        "local_addition_counts": local_delta["addition_counts"],
        "local_removal_counts": local_delta["removal_counts"],
    }
    if options.apply:
        applied = _apply_snapshot(options.truth_db, fetched, patch_id)
        rollback_path = patch_dir / "rollback_delta.json"
        rollback_path.write_text(json.dumps(applied, ensure_ascii=False, indent=2), encoding="utf-8")
        _sync_runtime(options.runtime_db, options.truth_db, applied)
        result.update(
            runtime_synced=str(options.runtime_db.resolve()),
            rollback_delta=str(rollback_path.resolve()),
            inserted_entity_edges=len(applied["inserted_entity_edge_ids"]),
            inserted_literal_edges=len(applied["inserted_literal_edge_ids"]),
            deleted_entity_edges=len(applied["deleted_entity_edges"]),
            deleted_literal_edges=len(applied["deleted_literal_edges"]),
            inserted_entity_types=len(applied["inserted_entity_types"]),
            deleted_entity_types=len(applied["deleted_entity_types"]),
            inserted_type_parents=len(applied["inserted_type_parents"]),
            deleted_type_parents=len(applied["deleted_type_parents"]),
        )
    (patch_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
