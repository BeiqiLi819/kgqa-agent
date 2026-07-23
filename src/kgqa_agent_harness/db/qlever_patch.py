from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sqlite3
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .common import normalize_datatype, normalize_text


LOGGER = logging.getLogger(__name__)
FREEBASE_NS = "http://rdf.freebase.com/ns/"
MID_RE = re.compile(r"^[mg]\.[A-Za-z0-9_]+$")


@dataclass(frozen=True)
class QLeverCoveragePatchOptions:
    coverage_report: Path
    truth_db: Path
    staging_dir: Path
    runtime_db: Path | None = None
    endpoint: str = "https://qlever.dev/api/freebase"
    apply: bool = False
    timeout_seconds: int = 120
    max_relation_rows: int = 100_000
    retries: int = 5
    reuse_fetched: Path | None = None


def _post_sparql(options: QLeverCoveragePatchOptions, query: str) -> list[dict[str, Any]]:
    body = urlencode({"query": query}).encode("utf-8")
    request = Request(
        options.endpoint,
        data=body,
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(1, options.retries + 1):
        try:
            with urlopen(request, timeout=options.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return list(payload.get("results", {}).get("bindings", []))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            last_error = RuntimeError(f"QLever HTTP {exc.code}: {detail}")
            if 400 <= exc.code < 500 and exc.code != 429:
                break
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt < options.retries:
            time.sleep(min(2 ** (attempt - 1), 10))
    raise RuntimeError(f"QLever query failed after {options.retries} attempts") from last_error


def _resource_key(binding: dict[str, Any]) -> str | None:
    if binding.get("type") != "uri":
        return None
    value = str(binding.get("value", ""))
    return value[len(FREEBASE_NS) :] if value.startswith(FREEBASE_NS) else value


def _literal_row(binding: dict[str, Any]) -> dict[str, Any] | None:
    if binding.get("type") not in {"literal", "typed-literal"}:
        return None
    value = str(binding.get("value", ""))
    datatype = normalize_datatype(str(binding.get("datatype", "")))
    language = str(binding.get("xml:lang", binding.get("lang", "")))
    cleaned = value.strip().replace(",", "")
    value_num: float | None = None
    try:
        value_num = float(cleaned)
    except ValueError:
        pass
    value_date = cleaned[:10] if re.fullmatch(r"[+-]?\d{4,}(?:-\d{2}(?:-\d{2})?)?(?:T.*)?", cleaned) else None
    return {
        "value_text": value,
        "value_norm": " ".join(value.casefold().split()),
        "value_num": value_num,
        "value_date": value_date,
        "datatype": datatype,
        "language": language,
    }


def _fetch_patch(options: QLeverCoveragePatchOptions, report: dict[str, Any]) -> dict[str, Any]:
    candidates = report.get("qlever_patch_candidates", {})
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates.get("topic_entities", []), start=1):
        mid = str(candidate["id"])
        metadata_bindings = _post_sparql(options, str(candidate["qlever_metadata_query"]))
        names: set[str] = set()
        aliases: set[str] = set()
        types: set[str] = set()
        for row in metadata_bindings:
            if row.get("name", {}).get("value"):
                names.add(str(row["name"]["value"]))
            if row.get("alias", {}).get("value"):
                aliases.add(str(row["alias"]["value"]))
            type_key = _resource_key(row.get("type", {}))
            if type_key:
                types.add(type_key)
        entity_edges: set[tuple[str, str, str]] = set()
        literal_edges: list[dict[str, Any]] = []
        for pattern in candidate.get("edge_patterns", []):
            relation = str(pattern["relation"])
            direction = str(pattern["direction"])
            for row in _post_sparql(options, str(pattern["qlever_query"])):
                value_binding = row.get("value", {})
                target = _resource_key(value_binding)
                if target:
                    head, tail = (mid, target) if direction == "forward" else (target, mid)
                    entity_edges.add((head, relation, tail))
                    continue
                literal = _literal_row(value_binding)
                if literal and direction == "forward":
                    literal_edges.append({"head": mid, "relation": relation, **literal})
        entities.append(
            {
                "mid": mid,
                "names": sorted(names),
                "aliases": sorted(aliases),
                "types": sorted(types),
                "entity_edges": [list(row) for row in sorted(entity_edges)],
                "literal_edges": literal_edges,
                "qlever_found": bool(names or aliases or types or entity_edges or literal_edges),
            }
        )
        LOGGER.info(
            "[qlever.patch.entities] %d/%d mid=%s metadata=%d edges=%d",
            index,
            len(candidates.get("topic_entities", [])),
            mid,
            len(names) + len(aliases) + len(types),
            len(entity_edges) + len(literal_edges),
        )
    for index, candidate in enumerate(candidates.get("relations", []), start=1):
        relation = str(candidate["id"])
        bindings = _post_sparql(options, str(candidate["qlever_relation_query"]))
        if len(bindings) > options.max_relation_rows:
            raise RuntimeError(
                f"QLever relation {relation} returned {len(bindings)} rows; "
                f"increase --max-relation-rows explicitly"
            )
        entity_edges: set[tuple[str, str, str]] = set()
        literal_edges: list[dict[str, Any]] = []
        for row in bindings:
            head = _resource_key(row.get("head", {}))
            if not head:
                continue
            tail = _resource_key(row.get("tail", {}))
            if tail:
                entity_edges.add((head, relation, tail))
                continue
            literal = _literal_row(row.get("tail", {}))
            if literal:
                literal_edges.append({"head": head, "relation": relation, **literal})
        relations.append(
            {
                "relation": relation,
                "entity_edges": [list(row) for row in sorted(entity_edges)],
                "literal_edges": literal_edges,
                "qlever_binding_count": len(bindings),
            }
        )
        LOGGER.info(
            "[qlever.patch.relations] %d/%d relation=%s bindings=%d entity_edges=%d literals=%d",
            index,
            len(candidates.get("relations", [])),
            relation,
            len(bindings),
            len(entity_edges),
            len(literal_edges),
        )
    return {"entities": entities, "relations": relations}


def _batched(values: list[str], size: int = 800) -> list[list[str]]:
    return [values[offset : offset + size] for offset in range(0, len(values), size)]


def _ensure_nodes(connection: sqlite3.Connection, keys: set[str]) -> tuple[dict[str, int], list[int]]:
    values = sorted(keys)
    node_map: dict[str, int] = {}
    for batch in _batched(values):
        placeholders = ",".join("?" for _ in batch)
        node_map.update(
            (str(key), int(node_id))
            for node_id, key in connection.execute(
                f"SELECT node_id,node_key FROM node WHERE node_key IN ({placeholders})", batch
            )
        )
    next_id = int(connection.execute("SELECT COALESCE(MAX(node_id),0) FROM node").fetchone()[0]) + 1
    inserted: list[int] = []
    rows: list[tuple[int, str, int]] = []
    for key in values:
        if key in node_map:
            continue
        node_id = next_id
        next_id += 1
        node_map[key] = node_id
        inserted.append(node_id)
        rows.append((node_id, key, 0 if MID_RE.fullmatch(key) else 1))
    connection.executemany("INSERT INTO node(node_id,node_key,node_kind) VALUES (?,?,?)", rows)
    return node_map, inserted


def _ensure_relations(connection: sqlite3.Connection, relations: set[str]) -> tuple[dict[str, int], list[int]]:
    relation_map: dict[str, int] = {}
    values = sorted(relations)
    for batch in _batched(values):
        placeholders = ",".join("?" for _ in batch)
        relation_map.update(
            (str(relation), int(relation_id))
            for relation_id, relation in connection.execute(
                f"SELECT relation_id,relation FROM relation_schema WHERE relation IN ({placeholders})",
                batch,
            )
        )
    next_id = int(connection.execute("SELECT COALESCE(MAX(relation_id),0) FROM relation_schema").fetchone()[0]) + 1
    inserted: list[int] = []
    rows: list[tuple[int, str, str, str]] = []
    for relation in values:
        if relation in relation_map:
            continue
        relation_id = next_id
        next_id += 1
        relation_map[relation] = relation_id
        inserted.append(relation_id)
        name = relation.rsplit(".", 1)[-1].replace("_", " ")
        rows.append((relation_id, relation, name, normalize_text(name)))
    connection.executemany(
        "INSERT INTO relation_schema(relation_id,relation,name,name_norm) VALUES (?,?,?,?)", rows
    )
    return relation_map, inserted


def _apply_truth_patch(
    truth_db: Path,
    fetched: dict[str, Any],
    patch_id: str,
) -> dict[str, Any]:
    entity_edges = {
        tuple(edge)
        for section in [*fetched["entities"], *fetched["relations"]]
        for edge in section["entity_edges"]
    }
    literal_edges = [
        edge
        for section in [*fetched["entities"], *fetched["relations"]]
        for edge in section["literal_edges"]
    ]
    metadata_entities = {row["mid"]: row for row in fetched["entities"] if row["qlever_found"]}
    node_keys = {value for head, _, tail in entity_edges for value in (head, tail)}
    node_keys.update(str(row["head"]) for row in literal_edges)
    node_keys.update(metadata_entities)
    relations = {relation for _, relation, _ in entity_edges}
    relations.update(str(row["relation"]) for row in literal_edges)
    connection = sqlite3.connect(truth_db)
    connection.execute("PRAGMA busy_timeout=60000")
    inserted_node_ids: list[int] = []
    inserted_relation_ids: list[int] = []
    inserted_entity_edge_ids: list[int] = []
    inserted_literal_edge_ids: list[int] = []
    try:
        schema = connection.execute(
            "SELECT value FROM build_manifest WHERE key='schema_version'"
        ).fetchone()
        if schema is None or str(schema[0]) != "2":
            raise RuntimeError("QLever coverage patch requires compact truth schema_version=2")
        connection.execute("BEGIN IMMEDIATE")
        node_map, inserted_node_ids = _ensure_nodes(connection, node_keys)
        relation_map, inserted_relation_ids = _ensure_relations(connection, relations)

        for mid, row in metadata_entities.items():
            node_id = node_map[mid]
            if row["names"]:
                name = str(row["names"][0])
                connection.execute(
                    "INSERT OR IGNORE INTO entity_label(node_id,name,name_norm,language) VALUES (?,?,?,'en')",
                    (node_id, name, normalize_text(name)),
                )
            connection.executemany(
                "INSERT OR IGNORE INTO entity_alias(node_id,alias,alias_norm) VALUES (?,?,?)",
                ((node_id, alias, normalize_text(alias)) for alias in row["aliases"]),
            )
            for type_key in row["types"]:
                type_row = connection.execute(
                    "SELECT type_id FROM type_schema WHERE type_key=?", (type_key,)
                ).fetchone()
                if type_row is None:
                    type_id = int(
                        connection.execute("SELECT COALESCE(MAX(type_id),0)+1 FROM type_schema").fetchone()[0]
                    )
                    connection.execute(
                        "INSERT INTO type_schema(type_id,type_key) VALUES (?,?)", (type_id, type_key)
                    )
                else:
                    type_id = int(type_row[0])
                connection.execute(
                    "INSERT OR IGNORE INTO entity_type(node_id,type_id) VALUES (?,?)", (node_id, type_id)
                )

        connection.execute(
            "CREATE TEMP TABLE patch_entity_edge(head_id INTEGER,relation_id INTEGER,tail_id INTEGER,PRIMARY KEY(head_id,relation_id,tail_id)) WITHOUT ROWID"
        )
        connection.executemany(
            "INSERT OR IGNORE INTO patch_entity_edge VALUES (?,?,?)",
            (
                (node_map[head], relation_map[relation], node_map[tail])
                for head, relation, tail in entity_edges
            ),
        )
        pending_entity_edges = connection.execute(
            "SELECT p.head_id,p.relation_id,p.tail_id FROM patch_entity_edge p "
            "WHERE NOT EXISTS (SELECT 1 FROM entity_edge e WHERE e.head_id=p.head_id "
            "AND e.relation_id=p.relation_id AND e.tail_id=p.tail_id)"
        ).fetchall()
        next_edge = int(connection.execute("SELECT COALESCE(MAX(edge_id),0)+1 FROM entity_edge").fetchone()[0])
        entity_rows = []
        for head_id, relation_id, tail_id in pending_entity_edges:
            inserted_entity_edge_ids.append(next_edge)
            entity_rows.append((next_edge, int(head_id), int(relation_id), int(tail_id)))
            next_edge += 1
        connection.executemany(
            "INSERT INTO entity_edge(edge_id,head_id,relation_id,tail_id) VALUES (?,?,?,?)",
            entity_rows,
        )

        next_literal_edge = int(
            connection.execute("SELECT COALESCE(MAX(edge_id),0)+1 FROM literal_edge").fetchone()[0]
        )
        for row in literal_edges:
            values = (
                node_map[str(row["head"])],
                relation_map[str(row["relation"])],
                row["value_text"],
                row["value_norm"],
                row["datatype"],
                row["language"],
            )
            exists = connection.execute(
                "SELECT 1 FROM literal_edge WHERE head_id=? AND relation_id=? AND value_text=? "
                "AND datatype=? AND language=? LIMIT 1",
                (values[0], values[1], values[2], values[4], values[5]),
            ).fetchone()
            if exists:
                continue
            connection.execute(
                "INSERT INTO literal_edge(edge_id,head_id,relation_id,value_text,value_norm,value_num,value_date,datatype,language) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    next_literal_edge,
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                    row["value_num"],
                    row["value_date"],
                    values[4],
                    values[5],
                ),
            )
            inserted_literal_edge_ids.append(next_literal_edge)
            next_literal_edge += 1

        entity_counts: dict[int, int] = {}
        literal_counts: dict[int, int] = {}
        for _, relation_id, _ in pending_entity_edges:
            entity_counts[int(relation_id)] = entity_counts.get(int(relation_id), 0) + 1
        for edge_id in inserted_literal_edge_ids:
            relation_id = int(
                connection.execute("SELECT relation_id FROM literal_edge WHERE edge_id=?", (edge_id,)).fetchone()[0]
            )
            literal_counts[relation_id] = literal_counts.get(relation_id, 0) + 1
        for relation_id in set(entity_counts) | set(literal_counts) | set(inserted_relation_ids):
            connection.execute(
                "INSERT INTO relation_stats(relation_id,entity_edge_count,literal_edge_count) VALUES (?,?,?) "
                "ON CONFLICT(relation_id) DO UPDATE SET "
                "entity_edge_count=entity_edge_count+excluded.entity_edge_count,"
                "literal_edge_count=literal_edge_count+excluded.literal_edge_count",
                (relation_id, entity_counts.get(relation_id, 0), literal_counts.get(relation_id, 0)),
            )
        now = datetime.now(timezone.utc).isoformat()
        connection.execute(
            "INSERT INTO build_manifest(key,value) VALUES ('qlever_patch_last',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (patch_id,),
        )
        connection.execute(
            "INSERT INTO build_manifest(key,value) VALUES ('qlever_patch_updated_at',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (now,),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {
        "inserted_node_ids": inserted_node_ids,
        "inserted_relation_ids": inserted_relation_ids,
        "inserted_entity_edge_ids": inserted_entity_edge_ids,
        "inserted_literal_edge_ids": inserted_literal_edge_ids,
        "touched_relations": sorted(relations),
    }


def _sync_runtime(runtime_db: Path, truth_db: Path, relations: list[str]) -> None:
    truth = sqlite3.connect(f"file:{truth_db.resolve()}?mode=ro", uri=True)
    rows: list[tuple[int, int, int]] = []
    for relation in relations:
        row = truth.execute(
            "SELECT s.relation_id,s.entity_edge_count,s.literal_edge_count "
            "FROM relation_schema r JOIN relation_stats s ON s.relation_id=r.relation_id "
            "WHERE r.relation=?",
            (relation,),
        ).fetchone()
        if row:
            rows.append((int(row[0]), int(row[1]), int(row[2])))
    truth.close()
    connection = sqlite3.connect(runtime_db)
    try:
        source = connection.execute(
            "SELECT value FROM metadata WHERE key='source_truth_db'"
        ).fetchone()
        if source is None or Path(str(source[0])).resolve() != truth_db.resolve():
            raise RuntimeError("runtime index does not reference the patched truth database")
        connection.execute("BEGIN IMMEDIATE")
        connection.executemany(
            "INSERT INTO relation_stats(relation_id,entity_edge_count,literal_edge_count) VALUES (?,?,?) "
            "ON CONFLICT(relation_id) DO UPDATE SET entity_edge_count=excluded.entity_edge_count," 
            "literal_edge_count=excluded.literal_edge_count",
            rows,
        )
        stat = truth_db.stat()
        signature = f"{truth_db.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        connection.execute(
            "INSERT INTO metadata(key,value) VALUES ('source_signature',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (signature,),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def patch_truth_from_qlever_coverage(options: QLeverCoveragePatchOptions) -> dict[str, Any]:
    report = json.loads(options.coverage_report.read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    patch_id = f"qlever_coverage_{timestamp}"
    patch_dir = options.staging_dir / "qlever_patches" / patch_id
    patch_dir.mkdir(parents=True, exist_ok=False)
    (patch_dir / "coverage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if options.reuse_fetched is not None:
        fetched = json.loads(options.reuse_fetched.read_text(encoding="utf-8"))
        LOGGER.info("[qlever.patch] reusing fetched snapshot=%s", options.reuse_fetched)
    else:
        fetched = _fetch_patch(options, report)
    (patch_dir / "fetched_patch.json").write_text(
        json.dumps(fetched, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fetched_entity_edges = sum(
        len(section["entity_edges"]) for section in [*fetched["entities"], *fetched["relations"]]
    )
    fetched_literal_edges = sum(
        len(section["literal_edges"]) for section in [*fetched["entities"], *fetched["relations"]]
    )
    result: dict[str, Any] = {
        "patch_id": patch_id,
        "patch_dir": str(patch_dir.resolve()),
        "reused_fetched": str(options.reuse_fetched.resolve()) if options.reuse_fetched else None,
        "dry_run": not options.apply,
        "fetched_entities_with_data": sum(1 for row in fetched["entities"] if row["qlever_found"]),
        "unavailable_entities": [row["mid"] for row in fetched["entities"] if not row["qlever_found"]],
        "fetched_entity_edges": fetched_entity_edges,
        "fetched_literal_edges": fetched_literal_edges,
    }
    if not options.apply:
        (patch_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result
    applied = _apply_truth_patch(options.truth_db, fetched, patch_id)
    result.update(applied)
    if options.runtime_db is not None:
        _sync_runtime(options.runtime_db, options.truth_db, applied["touched_relations"])
        result["runtime_synced"] = str(options.runtime_db.resolve())
    else:
        result["runtime_synced"] = None
    (patch_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
