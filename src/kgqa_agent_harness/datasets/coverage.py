from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from ..compiler import CompileError, compile_formal_query
from ..db.retention import classify_predicate
from ..models import DatasetRecord, FormalQuery, QueryGraph
from ..store import CompactFreebaseStore
from .audit import extract_formal_query_symbols
from .registry import iter_dataset_records, load_manifest


def _usable_relation(relation: str) -> bool:
    return str(relation or "").strip().casefold() not in {"", "none", "null"}


def _qlever_prefix() -> str:
    return "PREFIX ns: <http://rdf.freebase.com/ns/>\n"


def _entity_metadata_query(mid: str) -> str:
    return (
        _qlever_prefix()
        + "SELECT ?name ?alias ?type WHERE {\n"
        + f"  VALUES ?entity {{ ns:{mid} }}\n"
        + "  OPTIONAL { ?entity ns:type.object.name ?name . FILTER(lang(?name) = 'en') }\n"
        + "  OPTIONAL { ?entity ns:common.topic.alias ?alias . FILTER(lang(?alias) = 'en') }\n"
        + "  OPTIONAL { ?entity ns:type.object.type ?type . }\n"
        + "}"
    )


def _edge_query(mid: str, relation: str, direction: str) -> str:
    pattern = (
        f"ns:{mid} ns:{relation} ?value ."
        if direction == "forward"
        else f"?value ns:{relation} ns:{mid} ."
    )
    return _qlever_prefix() + f"SELECT DISTINCT ?value WHERE {{ {pattern} }}"


def _relation_query(relation: str) -> str:
    return (
        _qlever_prefix()
        + f"SELECT DISTINCT ?head ?tail WHERE {{ ?head ns:{relation} ?tail . }}"
    )


def _add_occurrence(
    index: dict[str, dict[str, Any]],
    key: str,
    *,
    dataset: str,
    split: str,
    sample_id: str,
    formal_id: str,
) -> dict[str, Any]:
    entry = index.setdefault(
        key,
        {"count": 0, "datasets": set(), "splits": set(), "samples": [], "edge_patterns": set()},
    )
    entry["count"] += 1
    entry["datasets"].add(dataset)
    entry["splits"].add(f"{dataset}/{split}")
    if len(entry["samples"]) < 20:
        entry["samples"].append({"sample_id": sample_id, "formal_id": formal_id})
    return entry


def _formal_topics(record: DatasetRecord, formal: FormalQuery, graph: QueryGraph | None) -> set[str]:
    if formal.kind == "webqsp_parse" and isinstance(formal.value, dict):
        value = str(formal.value.get("TopicEntityMid", ""))
        return {value} if value.startswith(("m.", "g.")) else set()
    if formal.kind == "grail_graph_query" and isinstance(formal.value, dict):
        return {
            str(node.get("id", ""))
            for node in formal.value.get("nodes", [])
            if node.get("node_type") == "entity"
            and str(node.get("id", "")).startswith(("m.", "g."))
        }
    if graph is not None:
        nodes = {node.node_id: node for node in graph.nodes}
        return {
            nodes[node_id].value
            for node_id in graph.anchors
            if node_id in nodes
            and nodes[node_id].kind == "entity"
            and nodes[node_id].value.startswith(("m.", "g."))
        }
    return extract_formal_query_symbols(formal).entities


def _compiled_edge_patterns(graph: QueryGraph | None, topic_mids: set[str]) -> set[tuple[str, str, str]]:
    if graph is None:
        return set()
    nodes = {node.node_id: node for node in graph.nodes}
    patterns: set[tuple[str, str, str]] = set()
    for edge in graph.edges:
        if not _usable_relation(edge.relation):
            continue
        head = nodes.get(edge.head)
        tail = nodes.get(edge.tail)
        if head and head.kind == "entity" and head.value in topic_mids:
            patterns.add((head.value, edge.relation, "forward"))
        if tail and tail.kind == "entity" and tail.value in topic_mids:
            patterns.add((tail.value, edge.relation, "reverse"))
    return patterns


def _serialize_occurrence(key: str, entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": key,
        "count": int(entry["count"]),
        "datasets": sorted(entry["datasets"]),
        "splits": sorted(entry["splits"]),
        "samples": entry["samples"],
    }


def audit_dataset_manifest_coverage(
    *,
    runtime_db: Path,
    manifest: Path,
    output: Path,
) -> dict[str, Any]:
    manifest_value = load_manifest(manifest)
    entity_occurrences: dict[str, dict[str, Any]] = {}
    relation_occurrences: dict[str, dict[str, Any]] = {}
    manual_relations: set[str] = set()
    skipped_splits: list[str] = []
    formal_count = 0
    compile_failures = 0

    for dataset, splits in manifest_value.get("datasets", {}).items():
        for split, spec in splits.items():
            if not spec.get("formal_query_access", False):
                skipped_splits.append(f"{dataset}/{split}")
                continue
            for record in iter_dataset_records(manifest, dataset, split, view="offline_gold"):
                for formal in record.formal_queries:
                    formal_count += 1
                    formal_id = formal.query_id or record.sample_id
                    graph: QueryGraph | None = None
                    try:
                        graph = compile_formal_query(record, formal)
                    except CompileError:
                        compile_failures += 1
                    symbols = extract_formal_query_symbols(formal)
                    manual_relations.update(symbols.manual_relations)
                    topic_mids = _formal_topics(record, formal, graph)
                    relations = {
                        relation for relation in symbols.relations if _usable_relation(relation)
                    }
                    if graph is not None:
                        relations.update(
                            edge.relation
                            for edge in graph.edges
                            if _usable_relation(edge.relation)
                        )
                    patterns = _compiled_edge_patterns(graph, topic_mids)
                    for mid in topic_mids:
                        entry = _add_occurrence(
                            entity_occurrences,
                            mid,
                            dataset=dataset,
                            split=split,
                            sample_id=record.sample_id,
                            formal_id=formal_id,
                        )
                        entry["edge_patterns"].update(
                            (relation, direction)
                            for pattern_mid, relation, direction in patterns
                            if pattern_mid == mid
                        )
                    for relation in relations:
                        entry = _add_occurrence(
                            relation_occurrences,
                            relation,
                            dataset=dataset,
                            split=split,
                            sample_id=record.sample_id,
                            formal_id=formal_id,
                        )
                        entry["edge_patterns"].update(
                            (mid, direction)
                            for mid, pattern_relation, direction in patterns
                            if pattern_relation == relation
                        )

    with CompactFreebaseStore(runtime_db) as store:
        found_entities = store.existing_entity_ids(entity_occurrences)
        valid_relations: list[str] = []
        invalid_relations: list[dict[str, Any]] = []
        for relation, entry in relation_occurrences.items():
            try:
                store.validate_relation(relation)
                valid_relations.append(relation)
            except ValueError as exc:
                invalid_relations.append(
                    {**_serialize_occurrence(relation, entry), "reason": str(exc)}
                )
        relation_coverage = store.relation_coverage(valid_relations)

    missing_entities: list[dict[str, Any]] = []
    for mid in sorted(set(entity_occurrences) - found_entities):
        entry = entity_occurrences[mid]
        patterns = sorted(entry["edge_patterns"])
        missing_entities.append(
            {
                **_serialize_occurrence(mid, entry),
                "qlever_metadata_query": _entity_metadata_query(mid),
                "edge_patterns": [
                    {
                        "relation": relation,
                        "direction": direction,
                        "qlever_query": _edge_query(mid, relation, direction),
                    }
                    for relation, direction in patterns
                ],
            }
        )

    missing_relations: list[dict[str, Any]] = []
    dataset_invalid_relations: list[dict[str, Any]] = []
    zero_edge_relations: list[dict[str, Any]] = []
    metadata_relations: list[dict[str, Any]] = []
    retention_filtered_relations: list[dict[str, Any]] = []
    for relation in sorted(valid_relations):
        coverage = relation_coverage[relation]
        entry = relation_occurrences[relation]
        serialized = {
            **_serialize_occurrence(relation, entry),
            "dataset_invalid_candidate": relation in manual_relations,
            "anchor_patterns": [
                {"mid": mid, "direction": direction, "qlever_query": _edge_query(mid, relation, direction)}
                for mid, direction in sorted(entry["edge_patterns"])
            ],
        }
        if not coverage["exists"]:
            serialized["qlever_relation_query"] = _relation_query(relation)
            if relation in manual_relations:
                dataset_invalid_relations.append(serialized)
            else:
                missing_relations.append(serialized)
        elif coverage["entity_edge_count"] + coverage["literal_edge_count"] == 0:
            decision = classify_predicate(relation)
            classified = {
                **serialized,
                **coverage,
                "storage_category": decision.category,
                "storage_reason": decision.reason,
            }
            if decision.category == "metadata":
                metadata_relations.append(classified)
            elif not decision.keep:
                retention_filtered_relations.append(classified)
            else:
                classified["qlever_relation_query"] = _relation_query(relation)
                zero_edge_relations.append(classified)

    qlever_relation_candidates = [*missing_relations, *zero_edge_relations]
    absent_relation_count = len(missing_relations) + len(dataset_invalid_relations)

    report = {
        "database": str(runtime_db.resolve()),
        "manifest": str(manifest.resolve()),
        "summary": {
            "formal_queries": formal_count,
            "compile_failures_during_audit": compile_failures,
            "unique_topic_entities": len(entity_occurrences),
            "missing_topic_entities": len(missing_entities),
            "topic_entity_coverage": (
                len(found_entities) / len(entity_occurrences) if entity_occurrences else 1.0
            ),
            "unique_relations": len(relation_occurrences),
            "missing_relations": len(missing_relations),
            "dataset_invalid_relations": len(dataset_invalid_relations),
            "relations_without_edges": len(zero_edge_relations),
            "metadata_materialized_relations": len(metadata_relations),
            "retention_filtered_relations": len(retention_filtered_relations),
            "invalid_relation_identifiers": len(invalid_relations),
            "qlever_patch_topic_entities": len(missing_entities),
            "qlever_patch_relations": len(qlever_relation_candidates),
            "relation_schema_coverage": (
                (len(valid_relations) - absent_relation_count) / len(valid_relations)
                if valid_relations
                else 1.0
            ),
            "skipped_inference_only_splits": sorted(skipped_splits),
        },
        "missing_topic_entities": missing_entities,
        "missing_relations": missing_relations,
        "dataset_invalid_relations": dataset_invalid_relations,
        "relations_without_edges": zero_edge_relations,
        "metadata_materialized_relations": metadata_relations,
        "retention_filtered_relations": retention_filtered_relations,
        "qlever_patch_candidates": {
            "topic_entities": missing_entities,
            "relations": qlever_relation_candidates,
        },
        "invalid_relations": sorted(invalid_relations, key=lambda item: item["id"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
