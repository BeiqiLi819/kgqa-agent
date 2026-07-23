from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
import json
import logging
from pathlib import Path
import re
import sqlite3
import statistics
import time
from typing import Any, Sequence

from .common import chunked, open_readonly, table_exists, write_json
from ..datasets.audit import extract_formal_symbols

LOGGER = logging.getLogger(__name__)

FREEBASE_TOKEN_RE = re.compile(
    r"(?:ns:|http://rdf\.freebase\.com/ns/)([A-Za-z0-9_][A-Za-z0-9_.]*)"
)
SEXPR_RELATION_RE = re.compile(r"(?<![\w.])([a-z][a-z0-9_]*\.[A-Za-z0-9_.]+)")
FORMAL_KEYS = {
    "sparql",
    "s_expression",
    "s-expression",
    "sexpr",
    "logical_form",
    "logicalform",
}

TRUTH_TABLES = {
    "entity",
    "entity_alias",
    "entity_type",
    "type_schema",
    "relation_schema",
    "triple",
    "source_shard",
    "build_progress",
    "build_manifest",
}

RUNTIME_TABLES = {
    "edges",
    "entity_metadata",
    "entity_alias",
    "entity_type",
    "type_schema",
    "relation_schema",
    "relation_lookup",
    "node_stats",
    "relation_stats",
    "literal_attributes",
    "metadata",
    "build_progress",
}

COMPACT_TRUTH_TABLES = {
    "node",
    "entity_label",
    "entity_alias",
    "entity_type",
    "type_schema",
    "type_parent",
    "relation_schema",
    "entity_edge",
    "literal_edge",
    "cvt_node",
    "relation_stats",
    "source_shard",
    "build_progress",
    "build_manifest",
}

COMPACT_RUNTIME_TABLES = {
    "relation_lookup",
    "relation_stats",
    "cvt_literal",
    "metadata",
    "build_progress",
}


def detect_database_kind(connection: sqlite3.Connection) -> str:
    if table_exists(connection, "entity_edge") and table_exists(connection, "node"):
        return "compact_truth"
    if table_exists(connection, "cvt_literal") and table_exists(connection, "metadata"):
        return "compact_runtime"
    if table_exists(connection, "edges") and table_exists(connection, "entity_metadata"):
        return "runtime"
    if table_exists(connection, "triple") and table_exists(connection, "entity"):
        return "truth"
    return "unknown"


def inspect_database(path: Path, *, exact_counts: bool = False) -> dict[str, Any]:
    with closing(open_readonly(path)) as connection:
        kind = detect_database_kind(connection)
        tables = [
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        metadata_table = "metadata" if kind in {"runtime", "compact_runtime"} else "build_manifest"
        metadata: dict[str, str] = {}
        if table_exists(connection, metadata_table):
            metadata = {
                str(row[0]): str(row[1])
                for row in connection.execute(f"SELECT key, value FROM {metadata_table} ORDER BY key")
            }
        counts: dict[str, int] = {}
        if exact_counts:
            for table in tables:
                if table.startswith("sqlite_"):
                    continue
                counts[table] = int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return {
            "path": str(path.resolve()),
            "kind": kind,
            "size_bytes": path.stat().st_size,
            "tables": tables,
            "metadata": metadata,
            "exact_counts": counts,
        }


def _representative_checks(connection: sqlite3.Connection, kind: str) -> list[dict[str, Any]]:
    if kind == "compact_runtime":
        lookup_count = int(connection.execute("SELECT COUNT(*) FROM relation_lookup").fetchone()[0])
        return [{"name": "relation_lookup_present", "ok": lookup_count > 0, "match_count": lookup_count}]
    if kind == "compact_truth":
        checks = [
            (
                "vienna_label",
                "SELECT COUNT(*) FROM node n JOIN entity_label l ON l.node_id=n.node_id "
                "WHERE n.node_key='m.0fhp9' AND lower(l.name)='vienna'",
                (),
            ),
            (
                "tourist_attractions_relation",
                "SELECT COUNT(*) FROM relation_schema WHERE relation=?",
                ("travel.travel_destination.tourist_attractions",),
            ),
            (
                "museum_established_relation",
                "SELECT COUNT(*) FROM relation_schema WHERE relation=?",
                ("architecture.museum.established",),
            ),
            (
                "semantic_edges_present",
                "SELECT EXISTS(SELECT 1 FROM entity_edge e JOIN relation_schema r "
                "ON r.relation_id=e.relation_id WHERE r.relation='location.location.contains' LIMIT 1)",
                (),
            ),
        ]
        return [
            {"name": name, "ok": (count := int(connection.execute(query, params).fetchone()[0])) > 0, "match_count": count}
            for name, query, params in checks
        ]
    entity_table = "entity_metadata" if kind == "runtime" else "entity"
    edge_table = "edges" if kind == "runtime" else "triple"
    checks: list[tuple[str, str, tuple[object, ...]]] = [
        (
            "vienna_label",
            f"SELECT COUNT(*) FROM {entity_table} WHERE mid='m.0fhp9' AND lower(name)='vienna'",
            (),
        ),
        (
            "tourist_attractions_relation",
            "SELECT COUNT(*) FROM relation_schema WHERE relation=?",
            ("travel.travel_destination.tourist_attractions",),
        ),
        (
            "museum_established_relation",
            "SELECT COUNT(*) FROM relation_schema WHERE relation=?",
            ("architecture.museum.established",),
        ),
        (
            "population_relation",
            "SELECT COUNT(*) FROM relation_schema WHERE relation=?",
            ("location.statistical_region.population",),
        ),
        (
            "theater_play_type",
            "SELECT COUNT(*) FROM type_schema WHERE type_id=?",
            ("theater.play",),
        ),
        (
            "semantic_edges_present",
            f"SELECT EXISTS(SELECT 1 FROM {edge_table} "
            "WHERE relation='location.location.contains' LIMIT 1)",
            (),
        ),
    ]
    results: list[dict[str, Any]] = []
    for name, query, parameters in checks:
        count = int(connection.execute(query, parameters).fetchone()[0])
        results.append({"name": name, "ok": count > 0, "match_count": count})
    if kind == "runtime":
        cvt_count = int(
            connection.execute(
                "SELECT EXISTS(SELECT 1 FROM literal_attributes WHERE mode='cvt' LIMIT 1)"
            ).fetchone()[0]
        )
        results.append({"name": "cvt_literal_materialization", "ok": cvt_count > 0, "match_count": cvt_count})
    return results


def validate_database(
    path: Path,
    *,
    quick: bool = False,
    representative: bool = False,
) -> dict[str, Any]:
    with closing(open_readonly(path)) as connection:
        kind = detect_database_kind(connection)
        actual_tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        expected = (
            RUNTIME_TABLES if kind == "runtime"
            else TRUTH_TABLES if kind == "truth"
            else COMPACT_TRUTH_TABLES if kind == "compact_truth"
            else COMPACT_RUNTIME_TABLES if kind == "compact_runtime"
            else set()
        )
        missing_tables = sorted(expected - actual_tables)
        pragma = "quick_check" if quick else "integrity_check"
        integrity = [str(row[0]) for row in connection.execute(f"PRAGMA {pragma}")]
        checks: list[dict[str, Any]] = []
        if kind in {"truth", "compact_truth"} and not missing_tables:
            source_rows = int(
                connection.execute("SELECT COALESCE(SUM(row_count),0) FROM source_shard").fetchone()[0]
            )
            routed_rows = int(
                connection.execute(
                    "SELECT COALESCE(SUM(metadata_rows+edge_rows+dropped_rows),0) FROM source_shard"
                    if kind == "truth"
                    else "SELECT COALESCE(SUM(metadata_rows+entity_edge_rows+literal_edge_rows+dropped_rows),0) FROM source_shard"
                ).fetchone()[0]
            )
            pending = int(
                connection.execute("SELECT COUNT(*) FROM source_shard WHERE status!='complete'").fetchone()[0]
            )
            checks.extend(
                [
                    {"name": "source_row_accounting", "ok": source_rows == routed_rows, "source": source_rows, "routed": routed_rows},
                    {"name": "all_shards_complete", "ok": pending == 0, "pending": pending},
                ]
            )
        if representative and kind in {"truth", "runtime", "compact_truth", "compact_runtime"} and not missing_tables:
            checks.extend(_representative_checks(connection, kind))
        ok = kind != "unknown" and not missing_tables and integrity == ["ok"] and all(
            check["ok"] for check in checks
        )
        return {
            "path": str(path.resolve()),
            "kind": kind,
            "ok": ok,
            "missing_tables": missing_tables,
            pragma: integrity,
            "checks": checks,
        }


def _walk_formal_strings(value: object, key: str = "") -> Iterable[str]:
    if isinstance(value, dict):
        for child_key, child_value in value.items():
            yield from _walk_formal_strings(child_value, str(child_key).casefold())
    elif isinstance(value, list):
        for child in value:
            yield from _walk_formal_strings(child, key)
    elif isinstance(value, str) and key in FORMAL_KEYS:
        yield value


def _extract_formal_ids(dataset: object) -> tuple[set[str], set[str]]:
    symbols = extract_formal_symbols(dataset)
    return symbols.entities, symbols.relations


def _existing_values(
    connection: sqlite3.Connection,
    *,
    table: str,
    column: str,
    values: set[str],
) -> set[str]:
    found: set[str] = set()
    ordered = sorted(values)
    for batch in chunked(ordered, 800):
        placeholders = ",".join("?" for _ in batch)
        found.update(
            str(row[0])
            for row in connection.execute(
                f"SELECT {column} FROM {table} WHERE {column} IN ({placeholders})", tuple(batch)
            )
        )
    return found


def audit_formal_queries(
    db_path: Path,
    datasets: Sequence[Path],
    *,
    output: Path | None = None,
) -> dict[str, Any]:
    with closing(open_readonly(db_path)) as connection:
        kind = detect_database_kind(connection)
        if kind == "compact_runtime":
            source_row = connection.execute(
                "SELECT value FROM metadata WHERE key='source_truth_db'"
            ).fetchone()
            if source_row is None:
                raise ValueError("Compact runtime has no source_truth_db metadata")
            truth_path = Path(str(source_row[0]))
            connection.execute(
                "ATTACH DATABASE ? AS truth",
                (f"file:{truth_path.resolve()}?mode=ro&immutable=1",),
            )
            entity_table = "truth.node"
            relation_table = "truth.relation_schema"
            entity_column = "node_key"
        elif kind == "compact_truth":
            entity_table = "node"
            relation_table = "relation_schema"
            entity_column = "node_key"
        else:
            entity_table = "entity_metadata" if kind == "runtime" else "entity"
            relation_table = "relation_schema"
            entity_column = "mid"
        report_rows: list[dict[str, Any]] = []
        for dataset_path in datasets:
            data = json.loads(dataset_path.read_text(encoding="utf-8"))
            symbols = extract_formal_symbols(data)
            entities, relations = symbols.entities, symbols.relations
            found_entities = _existing_values(
                connection, table=entity_table, column=entity_column, values=entities
            )
            found_relations = _existing_values(
                connection, table=relation_table, column="relation", values=relations
            )
            type_table = "truth.type_schema" if kind == "compact_runtime" else "type_schema"
            type_column = "type_key" if kind in {"compact_runtime", "compact_truth"} else "type_id"
            found_types = _existing_values(
                connection, table=type_table, column=type_column, values=symbols.types
            ) if symbols.types else set()
            missing_relations = relations - found_relations
            report_rows.append(
                {
                    "dataset": str(dataset_path.resolve()),
                    "entity_count": len(entities),
                    "relation_count": len(relations),
                    "missing_entities": sorted(entities - found_entities),
                    "type_count": len(symbols.types),
                    "literal_count": len(symbols.literals),
                    "operators": sorted(symbols.operators),
                    "missing_relations": sorted(missing_relations),
                    "dataset_invalid_relations": sorted(missing_relations & symbols.manual_relations),
                    "missing_types": sorted(symbols.types - found_types),
                    "entity_coverage": len(found_entities) / len(entities) if entities else 1.0,
                    "relation_coverage": len(found_relations) / len(relations) if relations else 1.0,
                    "type_coverage": len(found_types) / len(symbols.types) if symbols.types else 1.0,
                }
            )
    report = {"database": str(db_path.resolve()), "kind": kind, "datasets": report_rows}
    if output is not None:
        write_json(output, report)
    return report


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = min(int(round((len(ordered) - 1) * fraction)), len(ordered) - 1)
    return ordered[position]


def benchmark_runtime_index(
    path: Path,
    *,
    samples: int = 100,
    limit: int = 100,
    output: Path | None = None,
) -> dict[str, Any]:
    timings: dict[str, list[float]] = {
        "expand_forward": [],
        "expand_reverse": [],
        "observe_relations": [],
        "type_filter": [],
        "literal_filter": [],
    }
    with closing(open_readonly(path)) as connection:
        if detect_database_kind(connection) != "runtime":
            raise ValueError("benchmark-index requires a runtime index")
        mids = [
            str(row[0])
            for row in connection.execute(
                "SELECT mid FROM node_stats WHERE out_degree>0 AND in_degree>0 ORDER BY degree DESC LIMIT ?",
                (samples,),
            )
        ]
        for mid in mids:
            queries = {
                "expand_forward": ("SELECT tail FROM edges WHERE head=? LIMIT ?", (mid, limit)),
                "expand_reverse": (
                    "SELECT head FROM edges WHERE tail=? AND tail_kind='id' LIMIT ?",
                    (mid, limit),
                ),
                "observe_relations": (
                    "SELECT relation, COUNT(*) FROM edges WHERE head=? GROUP BY relation LIMIT ?",
                    (mid, limit),
                ),
            }
            for operation, (query, params) in queries.items():
                started = time.perf_counter()
                connection.execute(query, params).fetchall()
                timings[operation].append((time.perf_counter() - started) * 1000.0)
        type_ids = [
            str(row[0])
            for row in connection.execute("SELECT type_id FROM type_schema LIMIT ?", (samples,))
        ]
        for type_id in type_ids:
            started = time.perf_counter()
            connection.execute(
                "SELECT mid FROM entity_type WHERE type_id=? LIMIT ?", (type_id, limit)
            ).fetchall()
            timings["type_filter"].append((time.perf_counter() - started) * 1000.0)
        literal_paths = connection.execute(
            """
            SELECT source, attribute_relation, value_relation
            FROM literal_attributes LIMIT ?
            """,
            (samples,),
        ).fetchall()
        for source, attribute_relation, value_relation in literal_paths:
            started = time.perf_counter()
            connection.execute(
                """
                SELECT value_text FROM literal_attributes
                WHERE source=? AND attribute_relation=? AND value_relation=? LIMIT ?
                """,
                (source, attribute_relation, value_relation, limit),
            ).fetchall()
            timings["literal_filter"].append((time.perf_counter() - started) * 1000.0)
    result = {
        operation: {
            "samples": len(values),
            "mean_ms": statistics.fmean(values) if values else 0.0,
            "p50_ms": _percentile(values, 0.50),
            "p95_ms": _percentile(values, 0.95),
            "max_ms": max(values, default=0.0),
        }
        for operation, values in timings.items()
    }
    report = {"database": str(path.resolve()), "results": result}
    if output is not None:
        write_json(output, report)
    return report
