from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterable

from ..datasets.registry import load_manifest
from ..store import CompactFreebaseStore
from ..store.compact import normalize_text
from ..workflows import _plan_fingerprint
from .models import MemoryEpisode, TrustedMemoryBuildOptions


LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "1"
_ENTITY_RE = re.compile(r"^[mg]\.[A-Za-z0-9_]+$")
_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^-?\d{1,4}(?:-\d{2}(?:-\d{2})?)?(?:[T ]\d{2}:\d{2}.*)?$")
_REMOVED_TEMPLATE_KEYS = {
    "answers",
    "bindings",
    "gold_answers",
    "metadata",
    "parent_sample_id",
    "proof_bundles",
    "samples",
    "source_formal",
    "source_formal_kind",
    "sparql_cross_check",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc


def _manifest_roles(manifest: Path) -> tuple[dict[tuple[str, str], str], dict[str, Any]]:
    payload = load_manifest(manifest)
    roles: dict[tuple[str, str], str] = {}
    for dataset, splits in payload.get("datasets", {}).items():
        for split, spec in splits.items():
            roles[(str(dataset), str(split))] = str(spec.get("role", ""))
    return roles, payload


def trusted_rejection_reason(
    row: dict[str, Any], roles: dict[tuple[str, str], str]
) -> str:
    dataset = str(row.get("dataset", ""))
    split = str(row.get("split", ""))
    if roles.get((dataset, split)) != "train":
        return "non_train_split"
    if str(row.get("status", "")) != "success":
        return "outer_status"
    execution = row.get("execution")
    if not isinstance(execution, dict) or str(execution.get("status", "")) != "success":
        return "execution_status"
    if not row.get("gold_answers") or str(row.get("gold_status", "available")) != "available":
        return "gold_unavailable"
    metrics = execution.get("metrics") or {}
    if float(metrics.get("exact_match", -1.0)) != 1.0:
        return "not_exact_match"
    plan = row.get("tool_plan")
    if not isinstance(plan, dict) or not plan.get("calls"):
        return "missing_tool_plan"
    trace = execution.get("trace")
    if not isinstance(trace, list) or not trace:
        return "incomplete_trace"
    if any(str(step.get("status", "")) != "success" for step in trace):
        return "failed_trace"
    persisted = str(row.get("plan_fingerprint", ""))
    if not persisted or persisted != _plan_fingerprint(row):
        return "plan_fingerprint_mismatch"
    return ""


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_strings(item)


def _entity_constants(plan: dict[str, Any]) -> list[str]:
    graph = plan.get("query_graph") or {}
    anchors = [str(value) for value in graph.get("anchors", []) if _ENTITY_RE.fullmatch(str(value))]
    discovered: list[str] = []
    for node in graph.get("nodes", []):
        value = str(node.get("value") or node.get("node_id") or "")
        if str(node.get("kind", "")) == "entity" and _ENTITY_RE.fullmatch(value):
            discovered.append(value)
    for value in _walk_strings(plan.get("calls", [])):
        if _ENTITY_RE.fullmatch(value):
            discovered.append(value)
    return list(dict.fromkeys([*anchors, *discovered]))


def _literal_constants(plan: dict[str, Any], entity_values: set[str]) -> list[tuple[str, str]]:
    graph = plan.get("query_graph") or {}
    values: list[tuple[str, str]] = []
    for node in graph.get("nodes", []):
        value = str(node.get("value", ""))
        kind = str(node.get("kind", ""))
        if value and kind == "literal" and value not in entity_values:
            values.append((value, str(node.get("value_type", "")) or "literal"))
    constraints = [
        *graph.get("literal_constraints", []),
        *graph.get("temporal_constraints", []),
        *graph.get("having_constraints", []),
    ]
    for constraint in constraints:
        kind = str(constraint.get("kind", ""))
        value = str(constraint.get("value", ""))
        value_type = str(constraint.get("value_type", ""))
        if (
            value
            and value not in entity_values
            and not value.startswith("?")
            and "variable" not in kind
            and "entity" not in kind
        ):
            values.append((value, value_type or ("date" if "time" in kind else "literal")))
        for item in constraint.get("values", []):
            item_value = str(item)
            if item_value and item_value not in entity_values:
                values.append((item_value, value_type or "literal"))
    for call in plan.get("calls", []):
        tool = str(call.get("tool", ""))
        value = str(call.get("value", ""))
        value_type = str(call.get("value_type", ""))
        if value and value not in entity_values and (
            "literal" in tool or "time" in tool or tool in {"argmin", "argmax", "group_count_filter"}
        ):
            values.append((value, value_type or "literal"))
        for key, item in (call.get("arguments") or {}).items():
            item_value = str(item)
            if key in {"value", "lower", "upper", "start", "end"} and item_value:
                if item_value not in entity_values and not item_value.startswith("?"):
                    inferred = value_type or (
                        "number" if _NUMERIC_RE.fullmatch(item_value) else "date" if _DATE_RE.fullmatch(item_value) else "literal"
                    )
                    values.append((item_value, inferred))
    return list(dict.fromkeys(values))


def _replace_mentions(text: str, replacements: dict[str, str]) -> str:
    result = str(text)
    for source in sorted((value for value in replacements if value), key=len, reverse=True):
        phrase_tokens = re.findall(r"[0-9A-Za-z]+", source)
        if len(phrase_tokens) > 1:
            flexible = r"[\W_]+".join(re.escape(token) for token in phrase_tokens)
            result, replaced = re.subn(
                rf"(?<!\w){flexible}(?!\w)",
                replacements[source],
                result,
                flags=re.IGNORECASE,
            )
            if replaced:
                continue
        escaped = re.escape(source)
        if source[0].isalnum() or source[0] == "_":
            escaped = rf"(?<!\w){escaped}"
        if source[-1].isalnum() or source[-1] == "_":
            escaped = rf"{escaped}(?!\w)"
        result = re.sub(escaped, replacements[source], result, flags=re.IGNORECASE)
    return " ".join(result.split())


def _sanitize_template(
    value: Any,
    replacements: dict[str, str],
    delexicalized_question: str,
) -> Any:
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if key in _REMOVED_TEMPLATE_KEYS:
                continue
            if key == "question":
                output[key] = delexicalized_question
            elif key == "sample_id":
                output[key] = "$MEMORY"
            else:
                output[key] = _sanitize_template(item, replacements, delexicalized_question)
        return output
    if isinstance(value, list):
        return [_sanitize_template(item, replacements, delexicalized_question) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_template(item, replacements, delexicalized_question) for item in value)
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def _cardinality_bucket(value: Any) -> str:
    number = max(0, int(value or 0))
    if number == 0:
        return "0"
    if number == 1:
        return "1"
    if number <= 10:
        return "2-10"
    if number <= 100:
        return "11-100"
    if number <= 1000:
        return "101-1000"
    return "1001+"


def _trace_summary(execution: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "call_id": str(step.get("call_id", "")),
            "tool": str(step.get("tool", "")),
            "status": str(step.get("status", "")),
            "input_count": _cardinality_bucket(step.get("input_count")),
            "output_count": _cardinality_bucket(step.get("output_count")),
        }
        for step in execution.get("trace", [])
    )


def _proof_template(execution: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    templates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for bundle in execution.get("proof_bundles", []):
        edges = [
            {
                "relation": str(edge.get("relation", "")),
                "direction": str(edge.get("direction", "forward")),
            }
            for edge in bundle.get("edges", [])
            if edge.get("relation")
        ]
        attributes: list[dict[str, Any]] = []
        for attribute in bundle.get("attributes", []):
            relations = attribute.get("relation_path") or attribute.get("relations") or []
            if isinstance(relations, str):
                relations = [relations]
            attributes.append(
                {
                    "relation_path": [str(item) for item in relations],
                    "value_type": str(attribute.get("value_type") or attribute.get("datatype") or ""),
                }
            )
        template = {"answer": "$ANSWER", "edges": edges, "attributes": attributes}
        signature = json.dumps(template, sort_keys=True, separators=(",", ":"))
        if signature not in seen:
            seen.add(signature)
            templates.append(template)
    return tuple(templates)


def _graph_paths(graph: dict[str, Any]) -> list[dict[str, Any]]:
    adjacency: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for edge in graph.get("edges", []):
        head = str(edge.get("head", ""))
        tail = str(edge.get("tail", ""))
        relation = str(edge.get("relation", ""))
        if not head or not tail or not relation:
            continue
        adjacency[head].append((tail, relation, "forward"))
        adjacency[tail].append((head, relation, "reverse"))
    outputs: list[dict[str, Any]] = []
    for anchor in graph.get("anchors", []):
        for answer in graph.get("answer_slots", []):
            queue = deque([(str(anchor), (), (), frozenset({str(anchor)}))])
            found_depth: int | None = None
            found = 0
            while queue and found < 16:
                node, relations, directions, visited = queue.popleft()
                if found_depth is not None and len(relations) > found_depth:
                    break
                if node == str(answer) and relations:
                    outputs.append(
                        {
                            "role": "answer",
                            "relations": list(relations),
                            "directions": list(directions),
                        }
                    )
                    found_depth = len(relations)
                    found += 1
                    continue
                if len(relations) >= 12:
                    continue
                for target, relation, direction in adjacency.get(node, []):
                    if target in visited:
                        continue
                    queue.append(
                        (
                            target,
                            (*relations, relation),
                            (*directions, direction),
                            visited | {target},
                        )
                    )
    return outputs


def _relation_paths(plan: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    paths = _graph_paths(plan.get("query_graph") or {})
    for call in plan.get("calls", []):
        relations = [str(value) for value in call.get("relation_path", []) if value]
        if not relations:
            continue
        role = "constraint" if str(call.get("tool", "")).startswith("filter") else "operation"
        candidate = {
            "role": role,
            "tool": str(call.get("tool", "")),
            "relations": relations,
            "directions": [str(value) for value in call.get("directions", [])],
        }
        comparable = (candidate["role"], tuple(relations), tuple(candidate["directions"]))
        if all(
            (str(existing.get("role", "")), tuple(existing.get("relations", [])), tuple(existing.get("directions", [])))
            != comparable
            for existing in paths
        ):
            paths.append(candidate)
    return tuple(paths)


def _pattern(plan: dict[str, Any]) -> str:
    graph = plan.get("query_graph") or {}
    tools = [str(call.get("tool", "")) for call in plan.get("calls", [])]
    if "argmax" in tools:
        return "argmax"
    if "argmin" in tools:
        return "argmin"
    if "group_count_filter" in tools:
        return "group_count_filter"
    if "count" in tools or str(graph.get("aggregation", "")).casefold() == "count":
        return "count"
    if "union" in tools or graph.get("union_groups"):
        return "union"
    if "intersect" in tools:
        return "intersection"
    filters = [tool for tool in tools if tool.startswith("filter_") and tool not in {"filter_not_equal", "filter_not_equal_variable"}]
    expands = [tool for tool in tools if tool.startswith("expand_") or tool == "follow_relation_path"]
    if filters and expands:
        return "set_then_filter"
    if filters:
        return "constraint_filter"
    return "chain"


def _operators(plan: dict[str, Any]) -> tuple[str, ...]:
    structural_tools = {
        "argmax",
        "argmin",
        "count",
        "filter_by_entity",
        "filter_by_literal",
        "filter_by_time",
        "filter_by_type",
        "group_count_filter",
        "intersect",
        "union",
    }
    values = [
        str(call.get("tool", ""))
        for call in plan.get("calls", [])
        if str(call.get("tool", "")) in structural_tools
    ]
    for call in plan.get("calls", []):
        if call.get("operator") and str(call.get("tool", "")) not in {
            "filter_not_equal", "filter_not_equal_variable"
        }:
            values.append(str(call["operator"]))
    graph = plan.get("query_graph") or {}
    for group in ("literal_constraints", "temporal_constraints", "having_constraints"):
        values.extend(str(item.get("operator", "")) for item in graph.get(group, []) if item.get("operator"))
    if graph.get("aggregation"):
        values.append(str(graph["aggregation"]))
    return tuple(dict.fromkeys(values))


def _type_features(
    plan: dict[str, Any],
    entity_ids: list[str],
    entity_types: dict[str, tuple[str, ...]],
    relation_metadata: dict[str, dict[str, Any]],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    graph = plan.get("query_graph") or {}
    anchors = [str(value) for value in graph.get("anchors", [])]
    anchor_types = tuple(sorted({value for entity in anchors for value in entity_types.get(entity, ())}))
    answers = {str(value) for value in graph.get("answer_slots", [])}
    answer_types: set[str] = set()
    for constraint in graph.get("type_constraints", []):
        if str(constraint.get("source", "")) in answers and constraint.get("value"):
            answer_types.add(str(constraint["value"]))
    for edge in graph.get("edges", []):
        metadata = relation_metadata.get(str(edge.get("relation", "")), {})
        if str(edge.get("tail", "")) in answers and metadata.get("expected_type_key"):
            answer_types.add(str(metadata["expected_type_key"]))
        if str(edge.get("head", "")) in answers and metadata.get("schema_type_key"):
            answer_types.add(str(metadata["schema_type_key"]))
    value_types: set[str] = set()
    for group in ("literal_constraints", "temporal_constraints", "having_constraints"):
        for constraint in graph.get(group, []):
            if constraint.get("value_type"):
                value_types.add(str(constraint["value_type"]))
    for order in graph.get("ordering", []):
        if order.get("value_type"):
            value_types.add(str(order["value_type"]))
    for call in plan.get("calls", []):
        if call.get("value_type"):
            value_types.add(str(call["value_type"]))
    return anchor_types, tuple(sorted(answer_types)), tuple(sorted(value_types))


def _planner_example(episode: MemoryEpisode) -> dict[str, Any]:
    return {
        "episode_id": episode.episode_id,
        "dataset": episode.dataset,
        "question_template": episode.delexicalized_question,
        "pattern": episode.pattern,
        "operators": list(episode.operators),
        "anchors": list(episode.anchors),
        "anchor_types": list(episode.anchor_types),
        "answer_types": list(episode.answer_types),
        "value_types": list(episode.value_types),
        "relation_paths": list(episode.relation_paths),
        "tool_sequence": list(episode.tool_sequence),
        "tool_plan_template": episode.tool_plan_template,
        "trace_summary": list(episode.trace_summary),
        "proof_template": list(episode.proof_template),
    }


def _runtime_identity(store: CompactFreebaseStore) -> dict[str, str]:
    rows = store.connection.execute(
        "SELECT key,value FROM metadata WHERE key IN "
        "('schema_version','source_signature','completed_at','storage_model') ORDER BY key"
    ).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}


def _create_memory_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE episode(
          episode_pk INTEGER PRIMARY KEY,
          episode_id TEXT NOT NULL UNIQUE,
          dataset TEXT NOT NULL,
          split TEXT NOT NULL,
          sample_id TEXT NOT NULL,
          parent_sample_id TEXT NOT NULL,
          question TEXT NOT NULL,
          normalized_question TEXT NOT NULL,
          delexicalized_question TEXT NOT NULL,
          pattern TEXT NOT NULL,
          max_hops INTEGER NOT NULL,
          has_cvt INTEGER NOT NULL,
          planner_json TEXT NOT NULL,
          plan_fingerprint TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE memory_fts USING fts5(
          episode_id UNINDEXED,
          original_question,
          delexicalized_question,
          relation_terms,
          tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TABLE episode_operator(
          episode_pk INTEGER NOT NULL,
          operator TEXT NOT NULL,
          PRIMARY KEY(episode_pk,operator)
        ) WITHOUT ROWID;
        CREATE TABLE episode_type(
          episode_pk INTEGER NOT NULL,
          type_id TEXT NOT NULL,
          type_role TEXT NOT NULL,
          PRIMARY KEY(episode_pk,type_id,type_role)
        ) WITHOUT ROWID;
        CREATE TABLE episode_relation(
          episode_pk INTEGER NOT NULL,
          relation TEXT NOT NULL,
          relation_prefix TEXT NOT NULL,
          PRIMARY KEY(episode_pk,relation)
        ) WITHOUT ROWID;
        CREATE INDEX idx_episode_dataset ON episode(dataset,episode_pk);
        CREATE INDEX idx_episode_parent ON episode(parent_sample_id,episode_pk);
        CREATE INDEX idx_episode_pattern ON episode(pattern,episode_pk);
        CREATE INDEX idx_episode_operator_value ON episode_operator(operator,episode_pk);
        CREATE INDEX idx_episode_type_value ON episode_type(type_id,episode_pk);
        CREATE INDEX idx_episode_relation_value ON episode_relation(relation,episode_pk);
        CREATE INDEX idx_episode_relation_prefix ON episode_relation(relation_prefix,episode_pk);
        """
    )


def _insert_episode(connection: sqlite3.Connection, episode: MemoryEpisode) -> None:
    planner = _planner_example(episode)
    cursor = connection.execute(
        "INSERT INTO episode(episode_id,dataset,split,sample_id,parent_sample_id,question,"
        "normalized_question,delexicalized_question,pattern,max_hops,has_cvt,planner_json,"
        "plan_fingerprint) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            episode.episode_id,
            episode.dataset,
            episode.split,
            episode.sample_id,
            episode.parent_sample_id,
            episode.question,
            episode.normalized_question,
            episode.delexicalized_question,
            episode.pattern,
            episode.max_hops,
            int(episode.has_cvt),
            json.dumps(planner, ensure_ascii=False, separators=(",", ":")),
            episode.plan_fingerprint,
        ),
    )
    episode_pk = int(cursor.lastrowid)
    relations = list(
        dict.fromkeys(
            relation
            for path in episode.relation_paths
            for relation in path.get("relations", [])
            if relation
        )
    )
    relation_terms = " ".join(
        [*relations, *(relation.replace(".", " ").replace("_", " ") for relation in relations)]
    )
    connection.execute(
        "INSERT INTO memory_fts(episode_id,original_question,delexicalized_question,relation_terms) "
        "VALUES (?,?,?,?)",
        (
            episode.episode_id,
            episode.normalized_question,
            normalize_text(episode.delexicalized_question),
            relation_terms,
        ),
    )
    connection.executemany(
        "INSERT INTO episode_operator VALUES (?,?)",
        ((episode_pk, value) for value in episode.operators),
    )
    type_rows = [
        *((episode_pk, value, "anchor") for value in episode.anchor_types),
        *((episode_pk, value, "answer") for value in episode.answer_types),
        *((episode_pk, value, "value") for value in episode.value_types),
    ]
    connection.executemany("INSERT OR IGNORE INTO episode_type VALUES (?,?,?)", type_rows)
    connection.executemany(
        "INSERT INTO episode_relation VALUES (?,?,?)",
        ((episode_pk, relation, relation.split(".", 1)[0]) for relation in relations),
    )


class _EpisodeFactory:
    def __init__(self, store: CompactFreebaseStore, runtime_identity: dict[str, str]) -> None:
        self.store = store
        self.runtime_identity = runtime_identity
        self.type_cache: dict[str, tuple[str, ...]] = {}
        self.relation_cache: dict[str, dict[str, Any]] = {}
        self.mediator_types = {
            str(row[0])
            for row in store.connection.execute(
                "SELECT type_key FROM truth.type_schema WHERE is_mediator=1"
            )
        }

    def _entity_types(self, entity_ids: list[str]) -> dict[str, tuple[str, ...]]:
        missing = [value for value in entity_ids if value not in self.type_cache]
        if missing:
            grouped: dict[str, list[str]] = defaultdict(list)
            for row in self.store.get_entity_types(missing).binding_rows:
                grouped[str(row["source_id"])].append(str(row["type_id"]))
            for value in missing:
                self.type_cache[value] = tuple(sorted(set(grouped.get(value, []))))
        return {value: self.type_cache.get(value, ()) for value in entity_ids}

    def _relation_metadata(self, relations: list[str]) -> dict[str, dict[str, Any]]:
        missing = [value for value in relations if value not in self.relation_cache]
        if missing:
            for row in self.store.get_relation_metadata(missing).binding_rows:
                self.relation_cache[str(row["relation"])] = row
            for value in missing:
                self.relation_cache.setdefault(value, {})
        return {value: self.relation_cache[value] for value in relations}

    def create(
        self,
        row: dict[str, Any],
        *,
        source_path: Path,
        source_sha256: str,
        source_line: int,
    ) -> MemoryEpisode:
        plan = dict(row["tool_plan"])
        graph = plan.get("query_graph") or row.get("query_graph") or {}
        if not plan.get("query_graph") and graph:
            plan["query_graph"] = graph
        entity_ids = _entity_constants(plan)
        entity_types = self._entity_types(entity_ids)
        labels = self.store.labels(entity_ids)
        entity_replacements = {
            value: f"$ENTITY_{index}" for index, value in enumerate(entity_ids)
        }
        mention_replacements = dict(entity_replacements)
        node_labels = {
            str(node.get("value") or node.get("node_id") or ""): str(node.get("label", ""))
            for node in graph.get("nodes", [])
        }
        for entity_id, placeholder in entity_replacements.items():
            for label in (labels.get(entity_id, ""), node_labels.get(entity_id, "")):
                if label and label != entity_id:
                    mention_replacements[label] = placeholder
        literal_rows = _literal_constants(plan, set(entity_ids))
        literal_replacements: dict[str, str] = {}
        value_types: set[str] = set()
        for value, value_type in literal_rows:
            if value not in literal_replacements:
                literal_replacements[value] = f"$VALUE_{len(literal_replacements)}"
            if value_type:
                value_types.add(value_type)
        replacements = {**mention_replacements, **literal_replacements}
        delexicalized = _replace_mentions(
            str(row.get("question", "")),
            {**mention_replacements, **literal_replacements},
        )
        graph_template = _sanitize_template(graph, replacements, delexicalized)
        plan_template = _sanitize_template(plan, replacements, delexicalized)
        paths = _relation_paths(plan)
        relations = list(
            dict.fromkeys(
                relation
                for path in paths
                for relation in path.get("relations", [])
                if relation
            )
        )
        relation_metadata = self._relation_metadata(relations)
        anchor_types, answer_types, inferred_value_types = _type_features(
            plan, entity_ids, entity_types, relation_metadata
        )
        value_types.update(inferred_value_types)
        has_cvt = any(
            str(metadata.get("schema_type_key", "")) in self.mediator_types
            or str(metadata.get("expected_type_key", "")) in self.mediator_types
            for metadata in relation_metadata.values()
        ) or any(len(path.get("relations", [])) > 1 and path.get("role") == "operation" for path in paths)
        relation_prefixes = tuple(sorted({relation.split(".", 1)[0] for relation in relations}))
        parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
        fingerprint = str(row["plan_fingerprint"])
        episode_id = "mem_" + hashlib.sha256(
            f"{row.get('dataset')}\0{parent_id}\0{fingerprint}".encode("utf-8")
        ).hexdigest()[:24]
        anchor_placeholders = tuple(
            {
                "placeholder": entity_replacements[value],
                "types": list(entity_types.get(value, ())),
                "role": "anchor" if value in set(graph.get("anchors", [])) else "constraint",
            }
            for value in entity_ids
        )
        return MemoryEpisode(
            episode_id=episode_id,
            dataset=str(row.get("dataset", "")),
            split=str(row.get("split", "")),
            sample_id=str(row.get("sample_id", "")),
            parent_sample_id=parent_id,
            question=str(row.get("question", "")),
            normalized_question=normalize_text(str(row.get("question", ""))),
            delexicalized_question=delexicalized,
            anchors=anchor_placeholders,
            pattern=_pattern(plan),
            operators=_operators(plan),
            tool_sequence=tuple(str(call.get("tool", "")) for call in plan.get("calls", [])),
            relation_paths=paths,
            relation_prefixes=relation_prefixes,
            anchor_types=anchor_types,
            answer_types=answer_types,
            value_types=tuple(sorted(value_types)),
            max_hops=max((len(path.get("relations", [])) for path in paths), default=0),
            has_cvt=has_cvt,
            query_graph_template=graph_template,
            tool_plan_template=plan_template,
            trace_summary=_trace_summary(row["execution"]),
            proof_template=_proof_template(row["execution"]),
            plan_fingerprint=fingerprint,
            provenance={
                "source_execution": str(source_path.resolve()),
                "source_execution_sha256": source_sha256,
                "source_line": source_line,
                "runtime": self.runtime_identity,
                "verification_metrics": dict(row["execution"].get("metrics") or {}),
                "reused_execution": bool(row.get("reused_execution", False)),
            },
        )


def build_trusted_memory(options: TrustedMemoryBuildOptions) -> dict[str, Any]:
    manifest = Path(options.manifest).expanduser().resolve()
    runtime_db = Path(options.runtime_db).expanduser().resolve()
    execution_paths = tuple(Path(value).expanduser().resolve() for value in options.executions)
    output_dir = Path(options.output_dir).expanduser().resolve()
    if not execution_paths:
        raise ValueError("at least one --execution is required")
    for path in (manifest, runtime_db, *execution_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    roles, manifest_payload = _manifest_roles(manifest)
    source_hashes: dict[Path, str] = {}
    for path in execution_paths:
        LOGGER.info("Hashing execution input path=%s", path)
        source_hashes[path] = _sha256_file(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = output_dir / "trusted_episodes.jsonl"
    memory_path = output_dir / "memory.sqlite"
    report_path = output_dir / "build_report.json"
    episodes_partial = episodes_path.with_name(episodes_path.name + ".partial")
    memory_partial = memory_path.with_name(memory_path.name + ".partial")
    report_partial = report_path.with_name(report_path.name + ".partial")
    for path in (episodes_partial, memory_partial, report_partial):
        if path.exists():
            path.unlink()

    counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    parent_ids: set[tuple[str, str]] = set()
    dedupe: set[tuple[str, str, str]] = set()
    started = time.perf_counter()
    try:
        connection = sqlite3.connect(memory_partial)
        _create_memory_schema(connection)
        with CompactFreebaseStore(runtime_db) as store, episodes_partial.open(
            "w", encoding="utf-8"
        ) as episode_handle:
            runtime_identity = _runtime_identity(store)
            factory = _EpisodeFactory(store, runtime_identity)
            for source_path in execution_paths:
                for line_number, row in _iter_jsonl(source_path):
                    counts["processed"] += 1
                    reason = trusted_rejection_reason(row, roles)
                    if reason:
                        counts[f"rejected_{reason}"] += 1
                        continue
                    key = (
                        str(row.get("dataset", "")),
                        str(row.get("parent_sample_id") or row.get("sample_id") or ""),
                        str(row.get("plan_fingerprint", "")),
                    )
                    if key in dedupe:
                        counts["rejected_duplicate"] += 1
                        continue
                    episode = factory.create(
                        row,
                        source_path=source_path,
                        source_sha256=source_hashes[source_path],
                        source_line=line_number,
                    )
                    dedupe.add(key)
                    parent_ids.add((episode.dataset, episode.parent_sample_id))
                    episode_handle.write(
                        json.dumps(episode.to_dict(), ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    _insert_episode(connection, episode)
                    counts["trusted"] += 1
                    dataset_counts[episode.dataset] += 1
                    if counts["trusted"] % 1000 == 0:
                        connection.commit()
                    if options.progress_every > 0 and counts["processed"] % options.progress_every == 0:
                        LOGGER.info(
                            "[memory.build] processed=%d trusted=%d rejected=%d elapsed=%.1fs",
                            counts["processed"],
                            counts["trusted"],
                            counts["processed"] - counts["trusted"],
                            time.perf_counter() - started,
                        )
        if options.expected_episode_count is not None and counts["trusted"] != options.expected_episode_count:
            raise ValueError(
                f"trusted episode count mismatch: expected {options.expected_episode_count}, "
                f"found {counts['trusted']}"
            )
        connection.executemany(
            "INSERT INTO metadata(key,value) VALUES (?,?)",
            (
                ("schema_version", SCHEMA_VERSION),
                ("episode_count", str(counts["trusted"])),
                ("parent_count", str(len(parent_ids))),
                ("dataset_distribution", json.dumps(dict(dataset_counts), sort_keys=True)),
                ("manifest_sha256", _sha256_file(manifest)),
                ("manifest", json.dumps(manifest_payload, sort_keys=True)),
                ("execution_hashes", json.dumps({str(path): digest for path, digest in source_hashes.items()}, sort_keys=True)),
                ("runtime_db", str(runtime_db)),
            ),
        )
        connection.execute("INSERT INTO memory_fts(memory_fts) VALUES ('optimize')")
        connection.execute("ANALYZE")
        integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
        if integrity != "ok":
            raise ValueError(f"memory.sqlite integrity_check failed: {integrity}")
        connection.commit()
        connection.close()
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": "success",
            "counts": dict(counts),
            "trusted_episodes": counts["trusted"],
            "unique_parents": len(parent_ids),
            "dataset_distribution": dict(dataset_counts),
            "execution_inputs": [
                {"path": str(path), "sha256": source_hashes[path]} for path in execution_paths
            ],
            "manifest": str(manifest),
            "manifest_sha256": _sha256_file(manifest),
            "runtime_db": str(runtime_db),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        report_partial.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(episodes_partial, episodes_path)
        os.replace(memory_partial, memory_path)
        os.replace(report_partial, report_path)
        return {
            **report,
            "output_dir": str(output_dir),
            "episodes": str(episodes_path),
            "memory_db": str(memory_path),
            "report": str(report_path),
        }
    except Exception:
        try:
            connection.close()
        except Exception:
            pass
        for path in (episodes_partial, memory_partial, report_partial):
            if path.exists():
                path.unlink()
        raise
