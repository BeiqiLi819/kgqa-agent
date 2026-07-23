from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
import time
from typing import Iterable, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import (
    FREEBASE_NS,
    ProgressReporter,
    atomic_publish,
    configure_build_connection,
    database_size,
    get_key_value,
    human_bytes,
    is_mid_or_gid,
    normalize_datatype,
    normalize_text,
    set_key_value,
    source_signature,
)
from .schema import TRUTH_INDEXES, create_truth_schema

LOGGER = logging.getLogger(__name__)

NAME_PREDICATE = "type.object.name"
ALIAS_PREDICATE = "common.topic.alias"
TYPE_PREDICATE = "type.object.type"
MEDIATOR_PREDICATE = "freebase.type_hints.mediator"

RELATION_PROPERTY_FIELDS = {
    "type.property.schema": "schema_type",
    "type.property.expected_type": "expected_type",
    "type.property.reverse_property": "reverse_relation",
    "type.property.master_property": "master_relation",
    "type.property.unique": "is_unique",
}

SPECIAL_PREDICATES = {
    NAME_PREDICATE,
    ALIAS_PREDICATE,
    TYPE_PREDICATE,
    MEDIATOR_PREDICATE,
    *RELATION_PROPERTY_FIELDS,
}

DROP_EXACT = {
    "type.object.guid",
    "type.object.key",
    "type.object.permission",
    "type.object.creator",
    "type.object.timestamp",
    "type.object.attribution",
    "common.topic.webpage",
    "common.topic.topic_equivalent_webpage",
    "common.topic.image",
    "common.topic.description",
}

DROP_PREFIXES = ("user.", "dataworld.", "freebase.", "type.")


@dataclass(frozen=True)
class TruthBuildOptions:
    parquet_dir: Path
    output: Path
    staging_dir: Path
    resume: bool = False
    batch_rows: int = 100_000
    cache_mib: int = 16_384
    scan_workers: int = 4
    progress_every_rows: int = 5_000_000
    stop_after_shards: int | None = None
    validation_mode: str = "quick"


@dataclass
class RouteStats:
    raw_rows: int = 0
    metadata_rows: int = 0
    edge_rows: int = 0
    dropped_rows: int = 0

    def add(self, other: "RouteStats") -> None:
        self.raw_rows += other.raw_rows
        self.metadata_rows += other.metadata_rows
        self.edge_rows += other.edge_rows
        self.dropped_rows += other.dropped_rows


@dataclass(frozen=True)
class ShardMetadata:
    path: Path
    size_bytes: int
    row_count: int
    mtime_ns: int


def _and(*masks: pa.Array) -> pa.Array:
    result = masks[0]
    for mask in masks[1:]:
        result = pc.and_kleene(result, mask)
    return pc.fill_null(result, False)


def _or(*masks: pa.Array) -> pa.Array:
    result = masks[0]
    for mask in masks[1:]:
        result = pc.or_kleene(result, mask)
    return pc.fill_null(result, False)


def _not(mask: pa.Array) -> pa.Array:
    return pc.fill_null(pc.invert(mask), False)


def _mask_count(mask: pa.Array) -> int:
    value = pc.sum(pc.cast(pc.fill_null(mask, False), pa.int64())).as_py()
    return int(value or 0)


def _masked_lists(mask: pa.Array, *arrays: pa.Array) -> list[list[object]]:
    return [pc.filter(array, mask).to_pylist() for array in arrays]


def _discover_shards(parquet_dir: Path) -> list[ShardMetadata]:
    files = sorted(parquet_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found under {parquet_dir}")
    shards: list[ShardMetadata] = []
    for path in files:
        parquet = pq.ParquetFile(path)
        stat = path.stat()
        shards.append(
            ShardMetadata(
                path=path.resolve(),
                size_bytes=int(stat.st_size),
                row_count=int(parquet.metadata.num_rows),
                mtime_ns=int(stat.st_mtime_ns),
            )
        )
    return shards


def _partial_path(options: TruthBuildOptions) -> Path:
    return options.staging_dir / f"truth_{options.output.name}.partial"


def _upsert_entity_names(
    connection: sqlite3.Connection,
    rows: Iterable[tuple[str, str, str]],
) -> None:
    connection.executemany(
        """
        INSERT INTO entity(mid, name, name_language)
        VALUES (?, ?, ?)
        ON CONFLICT(mid) DO UPDATE SET
          name = CASE
            WHEN entity.name IS NULL OR entity.name = '' THEN excluded.name
            WHEN (CASE excluded.name_language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END) >
                 (CASE entity.name_language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END)
            THEN excluded.name ELSE entity.name END,
          name_language = CASE
            WHEN entity.name IS NULL OR entity.name = '' THEN excluded.name_language
            WHEN (CASE excluded.name_language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END) >
                 (CASE entity.name_language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END)
            THEN excluded.name_language ELSE entity.name_language END
        """,
        rows,
    )


def _upsert_schema_labels(
    connection: sqlite3.Connection,
    rows: Iterable[tuple[str, str, str, str]],
) -> None:
    connection.executemany(
        """
        INSERT INTO schema_label(resource_id, name, name_norm, language)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(resource_id) DO UPDATE SET
          name = CASE
            WHEN (CASE excluded.language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END) >
                 (CASE schema_label.language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END)
            THEN excluded.name ELSE schema_label.name END,
          name_norm = CASE
            WHEN (CASE excluded.language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END) >
                 (CASE schema_label.language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END)
            THEN excluded.name_norm ELSE schema_label.name_norm END,
          language = CASE
            WHEN (CASE excluded.language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END) >
                 (CASE schema_label.language WHEN 'en' THEN 3 WHEN '' THEN 2 ELSE 1 END)
            THEN excluded.language ELSE schema_label.language END
        """,
        rows,
    )


def _literal_boolean(value: object) -> int | None:
    normalized = str(value or "").strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return 1
    if normalized in {"false", "0", "no"}:
        return 0
    return None


def _route_batch(connection: sqlite3.Connection, batch: pa.RecordBatch) -> RouteStats:
    subjects = batch.column(batch.schema.get_field_index("subject"))
    predicates = batch.column(batch.schema.get_field_index("predicate"))
    objects = batch.column(batch.schema.get_field_index("object"))
    object_types = batch.column(batch.schema.get_field_index("object_type"))
    object_datatypes = batch.column(batch.schema.get_field_index("object_datatype"))
    object_languages = batch.column(batch.schema.get_field_index("object_language"))

    subject_fb = pc.starts_with(subjects, pattern=FREEBASE_NS)
    predicate_fb = pc.starts_with(predicates, pattern=FREEBASE_NS)
    object_fb = pc.starts_with(objects, pattern=FREEBASE_NS)
    subject_short = pc.utf8_slice_codeunits(subjects, start=len(FREEBASE_NS))
    predicate_short = pc.utf8_slice_codeunits(predicates, start=len(FREEBASE_NS))
    object_short = pc.utf8_slice_codeunits(objects, start=len(FREEBASE_NS))
    subject_mid = _and(
        subject_fb,
        _or(pc.starts_with(subject_short, pattern="m."), pc.starts_with(subject_short, pattern="g.")),
    )

    name_pred = _and(predicate_fb, pc.equal(predicate_short, NAME_PREDICATE))
    alias_pred = _and(predicate_fb, pc.equal(predicate_short, ALIAS_PREDICATE))
    type_pred = _and(predicate_fb, pc.equal(predicate_short, TYPE_PREDICATE))
    mediator_pred = _and(predicate_fb, pc.equal(predicate_short, MEDIATOR_PREDICATE))
    relation_property_pred = _and(
        predicate_fb,
        pc.is_in(predicate_short, value_set=pa.array(list(RELATION_PROPERTY_FIELDS))),
    )
    special_pred = _and(
        predicate_fb,
        pc.is_in(predicate_short, value_set=pa.array(list(SPECIAL_PREDICATES))),
    )

    exact_noise = pc.is_in(predicate_short, value_set=pa.array(list(DROP_EXACT)))
    prefix_noise = _or(*(pc.starts_with(predicate_short, pattern=prefix) for prefix in DROP_PREFIXES))
    noise_pred = _and(predicate_fb, _or(exact_noise, prefix_noise))

    literal_object = pc.equal(object_types, "literal")
    uri_object = pc.equal(object_types, "uri")
    object_id = _and(uri_object, object_fb)
    relation_shaped = pc.match_substring(predicate_short, pattern=".")

    entity_name_mask = _and(name_pred, subject_mid, literal_object)
    schema_name_mask = _and(name_pred, subject_fb, _not(subject_mid), literal_object)
    alias_mask = _and(alias_pred, subject_mid, literal_object)
    entity_type_mask = _and(type_pred, subject_mid, object_id)
    schema_kind_mask = _and(type_pred, subject_fb, _not(subject_mid), object_id)
    mediator_mask = _and(mediator_pred, subject_fb, literal_object)
    relation_property_mask = _and(relation_property_pred, subject_fb)
    semantic_mask = _and(
        predicate_fb,
        subject_mid,
        relation_shaped,
        _not(special_pred),
        _not(noise_pred),
        _or(object_id, literal_object),
    )

    metadata_count = sum(
        _mask_count(mask)
        for mask in (
            entity_name_mask,
            schema_name_mask,
            alias_mask,
            entity_type_mask,
            schema_kind_mask,
            mediator_mask,
            relation_property_mask,
        )
    )
    edge_count = _mask_count(semantic_mask)
    raw_count = batch.num_rows
    stats = RouteStats(
        raw_rows=raw_count,
        metadata_rows=metadata_count,
        edge_rows=edge_count,
        dropped_rows=raw_count - metadata_count - edge_count,
    )
    if stats.dropped_rows < 0:
        raise RuntimeError("Router masks overlap; row accounting became negative")

    mids, names, languages = _masked_lists(
        entity_name_mask, subject_short, objects, object_languages
    )
    entity_name_rows = [
        (str(mid), str(name), str(language or ""))
        for mid, name, language in zip(mids, names, languages)
        if mid and name
    ]
    _upsert_entity_names(connection, entity_name_rows)
    connection.executemany(
        """
        INSERT OR IGNORE INTO entity_alias(mid, alias, alias_norm, language, source)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            (mid, name, normalize_text(name), language, NAME_PREDICATE)
            for mid, name, language in entity_name_rows
        ),
    )

    resource_ids, schema_names, schema_languages = _masked_lists(
        schema_name_mask, subject_short, objects, object_languages
    )
    _upsert_schema_labels(
        connection,
        (
            (str(resource_id), str(name), normalize_text(str(name)), str(language or ""))
            for resource_id, name, language in zip(resource_ids, schema_names, schema_languages)
            if resource_id and name
        ),
    )

    alias_mids, aliases, alias_languages = _masked_lists(
        alias_mask, subject_short, objects, object_languages
    )
    alias_rows = [
        (str(mid), str(alias), normalize_text(str(alias)), str(language or ""), ALIAS_PREDICATE)
        for mid, alias, language in zip(alias_mids, aliases, alias_languages)
        if mid and alias
    ]
    connection.executemany("INSERT OR IGNORE INTO entity(mid) VALUES (?)", ((row[0],) for row in alias_rows))
    connection.executemany(
        "INSERT OR IGNORE INTO entity_alias(mid, alias, alias_norm, language, source) VALUES (?, ?, ?, ?, ?)",
        alias_rows,
    )

    type_mids, type_ids = _masked_lists(entity_type_mask, subject_short, object_short)
    type_rows = [(str(mid), str(type_id)) for mid, type_id in zip(type_mids, type_ids) if mid and type_id]
    connection.executemany("INSERT OR IGNORE INTO entity(mid) VALUES (?)", ((mid,) for mid, _ in type_rows))
    connection.executemany(
        "INSERT OR IGNORE INTO type_schema(type_id) VALUES (?)", ((type_id,) for _, type_id in type_rows)
    )
    connection.executemany(
        "INSERT OR IGNORE INTO entity_type(mid, type_id) VALUES (?, ?)", type_rows
    )

    schema_resources, schema_kinds = _masked_lists(schema_kind_mask, subject_short, object_short)
    for resource_id, kind in zip(schema_resources, schema_kinds):
        if not resource_id or not kind:
            continue
        resource_id_s = str(resource_id)
        kind_s = str(kind)
        if kind_s == "type.property":
            connection.execute(
                "INSERT OR IGNORE INTO relation_schema(relation) VALUES (?)", (resource_id_s,)
            )
        elif kind_s in {"type.type", "type.enumeration"}:
            connection.execute(
                "INSERT OR IGNORE INTO type_schema(type_id) VALUES (?)", (resource_id_s,)
            )

    mediator_types, mediator_values = _masked_lists(mediator_mask, subject_short, objects)
    for type_id, value in zip(mediator_types, mediator_values):
        if not type_id:
            continue
        marker = _literal_boolean(value)
        if marker is None:
            continue
        connection.execute(
            """
            INSERT INTO type_schema(type_id, is_mediator) VALUES (?, ?)
            ON CONFLICT(type_id) DO UPDATE SET is_mediator=excluded.is_mediator
            """,
            (str(type_id), marker),
        )

    prop_subjects, prop_predicates, prop_objects, prop_object_types = _masked_lists(
        relation_property_mask, subject_short, predicate_short, objects, object_types
    )
    for resource_id, predicate, object_value, object_type in zip(
        prop_subjects, prop_predicates, prop_objects, prop_object_types
    ):
        if not resource_id or not predicate:
            continue
        relation = str(resource_id)
        field = RELATION_PROPERTY_FIELDS[str(predicate)]
        connection.execute("INSERT OR IGNORE INTO relation_schema(relation) VALUES (?)", (relation,))
        if field == "is_unique":
            value = _literal_boolean(object_value)
        else:
            value = str(object_value or "")
            if object_type == "uri" and value.startswith(FREEBASE_NS):
                value = value[len(FREEBASE_NS) :]
        connection.execute(f"UPDATE relation_schema SET {field}=? WHERE relation=?", (value, relation))

    (
        edge_heads,
        edge_relations,
        edge_objects,
        edge_object_types,
        edge_datatypes,
        edge_languages,
    ) = _masked_lists(
        semantic_mask,
        subject_short,
        predicate_short,
        objects,
        object_types,
        object_datatypes,
        object_languages,
    )
    edge_rows: list[tuple[str, str, str, str, str, str]] = []
    entity_ids: set[str] = set()
    relation_ids: set[str] = set()
    for head, relation, tail, object_type, datatype, language in zip(
        edge_heads,
        edge_relations,
        edge_objects,
        edge_object_types,
        edge_datatypes,
        edge_languages,
    ):
        if not head or not relation or tail is None:
            continue
        head_s = str(head)
        relation_s = str(relation)
        tail_s = str(tail)
        if object_type == "uri":
            tail_s = tail_s[len(FREEBASE_NS) :]
            tail_kind = "id"
            datatype_s = ""
            language_s = ""
        else:
            tail_kind = "literal"
            datatype_s = normalize_datatype(str(datatype or ""))
            language_s = str(language or "")
        edge_rows.append((head_s, relation_s, tail_s, tail_kind, datatype_s, language_s))
        entity_ids.add(head_s)
        if tail_kind == "id" and is_mid_or_gid(tail_s):
            entity_ids.add(tail_s)
        relation_ids.add(relation_s)

    connection.executemany("INSERT OR IGNORE INTO entity(mid) VALUES (?)", ((mid,) for mid in entity_ids))
    connection.executemany(
        "INSERT OR IGNORE INTO relation_schema(relation) VALUES (?)",
        ((relation,) for relation in relation_ids),
    )
    connection.executemany(
        """
        INSERT INTO triple(head, relation, tail, tail_kind, literal_datatype, literal_language)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        edge_rows,
    )
    return stats


def _initialize_manifest(
    connection: sqlite3.Connection,
    shards: Sequence[ShardMetadata],
) -> None:
    signature_rows = [
        (str(shard.path), shard.size_bytes, shard.row_count, shard.mtime_ns) for shard in shards
    ]
    signature = source_signature(signature_rows)
    previous = get_key_value(connection, "build_manifest", "source_signature")
    if previous is not None and previous != signature:
        raise RuntimeError(
            "Parquet source manifest changed since the partial build was created; "
            "start a new output/staging path instead of resuming"
        )
    set_key_value(connection, "build_manifest", "source_signature", signature)
    set_key_value(connection, "build_manifest", "source_file_count", len(shards))
    set_key_value(connection, "build_manifest", "source_row_count", sum(s.row_count for s in shards))
    set_key_value(connection, "build_manifest", "source_size_bytes", sum(s.size_bytes for s in shards))
    set_key_value(connection, "build_manifest", "schema_version", 1)
    connection.executemany(
        """
        INSERT INTO source_shard(path, size_bytes, row_count, mtime_ns, status)
        VALUES (?, ?, ?, ?, 'pending')
        ON CONFLICT(path) DO UPDATE SET
          size_bytes=excluded.size_bytes,
          row_count=excluded.row_count,
          mtime_ns=excluded.mtime_ns
        """,
        signature_rows,
    )
    connection.commit()


def _derive_display_name(identifier: str) -> str:
    return identifier.rsplit(".", 1)[-1].replace("_", " ").strip()


def _build_indexes(connection: sqlite3.Connection) -> None:
    for index, (name, statement) in enumerate(TRUTH_INDEXES, start=1):
        key = f"index:{name}"
        if get_key_value(connection, "build_progress", key) == "complete":
            LOGGER.info("[truth.index] %d/%d %s resume-skip", index, len(TRUTH_INDEXES), name)
            continue
        started = time.monotonic()
        LOGGER.info("[truth.index] %d/%d %s started", index, len(TRUTH_INDEXES), name)
        connection.execute(statement)
        set_key_value(connection, "build_progress", key, "complete")
        connection.commit()
        LOGGER.info(
            "[truth.index] %d/%d %s done elapsed=%.1fs",
            index,
            len(TRUTH_INDEXES),
            name,
            time.monotonic() - started,
        )


def _finalize_metadata_and_cvt(connection: sqlite3.Connection) -> None:
    if get_key_value(connection, "build_progress", "metadata_finalized") == "complete":
        LOGGER.info("[truth.finalize] metadata/CVT resume-skip")
        return
    LOGGER.info("[truth.finalize] applying schema labels and explicit mediator types")
    connection.execute("BEGIN")
    connection.execute(
        """
        UPDATE relation_schema
        SET name=(SELECT name FROM schema_label WHERE resource_id=relation_schema.relation),
            name_norm=(SELECT name_norm FROM schema_label WHERE resource_id=relation_schema.relation)
        WHERE EXISTS (SELECT 1 FROM schema_label WHERE resource_id=relation_schema.relation)
        """
    )
    connection.execute(
        """
        UPDATE type_schema
        SET name=(SELECT name FROM schema_label WHERE resource_id=type_schema.type_id),
            name_norm=(SELECT name_norm FROM schema_label WHERE resource_id=type_schema.type_id)
        WHERE EXISTS (SELECT 1 FROM schema_label WHERE resource_id=type_schema.type_id)
        """
    )
    missing_relation_names = connection.execute(
        "SELECT relation FROM relation_schema WHERE name IS NULL OR name=''"
    ).fetchall()
    connection.executemany(
        "UPDATE relation_schema SET name=?, name_norm=? WHERE relation=?",
        (
            (_derive_display_name(str(row[0])), normalize_text(_derive_display_name(str(row[0]))), str(row[0]))
            for row in missing_relation_names
        ),
    )
    missing_type_names = connection.execute(
        "SELECT type_id FROM type_schema WHERE name IS NULL OR name=''"
    ).fetchall()
    connection.executemany(
        "UPDATE type_schema SET name=?, name_norm=? WHERE type_id=?",
        (
            (_derive_display_name(str(row[0])), normalize_text(_derive_display_name(str(row[0]))), str(row[0]))
            for row in missing_type_names
        ),
    )
    connection.execute(
        """
        UPDATE entity AS e
        SET is_cvt=1, cvt_source='explicit_type', cvt_confidence=1.0
        WHERE EXISTS (
          SELECT 1 FROM entity_type et
          JOIN type_schema ts ON ts.type_id=et.type_id
          WHERE et.mid=e.mid AND ts.is_mediator=1
        )
        """
    )
    LOGGER.info("[truth.finalize] applying structural CVT fallback to untyped unnamed nodes")
    connection.execute(
        """
        UPDATE entity AS e
        SET is_cvt=1, cvt_source='structural_fallback', cvt_confidence=0.6
        WHERE e.is_cvt=0
          AND (e.name IS NULL OR e.name='')
          AND NOT EXISTS (SELECT 1 FROM entity_alias a WHERE a.mid=e.mid)
          AND NOT EXISTS (SELECT 1 FROM entity_type et WHERE et.mid=e.mid)
          AND EXISTS (SELECT 1 FROM triple outgoing WHERE outgoing.head=e.mid)
          AND EXISTS (
            SELECT 1 FROM triple incoming
            WHERE incoming.tail=e.mid AND incoming.tail_kind='id'
          )
        """
    )
    connection.execute("DROP TABLE IF EXISTS schema_label")
    set_key_value(connection, "build_progress", "metadata_finalized", "complete")
    connection.commit()


def _run_structural_validation(connection: sqlite3.Connection) -> None:
    expected_indexes = {name for name, _ in TRUTH_INDEXES}
    actual_indexes = {
        str(row[0])
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")
    }
    missing_indexes = sorted(expected_indexes - actual_indexes)
    if missing_indexes:
        raise RuntimeError(f"Truth structural validation missing indexes: {missing_indexes}")
    page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
    if page_count <= 0:
        raise RuntimeError("Truth structural validation found an empty SQLite database")
    probes = (
        "SELECT edge_id FROM triple ORDER BY edge_id LIMIT 1",
        "SELECT edge_id FROM triple ORDER BY edge_id DESC LIMIT 1",
        "SELECT 1 FROM triple INDEXED BY idx_triple_head_relation LIMIT 1",
        "SELECT 1 FROM triple INDEXED BY idx_triple_tail_relation LIMIT 1",
        "SELECT 1 FROM triple INDEXED BY idx_triple_relation LIMIT 1",
        "SELECT 1 FROM entity_alias INDEXED BY idx_alias_norm LIMIT 1",
        "SELECT 1 FROM entity_type INDEXED BY idx_type_id LIMIT 1",
    )
    for query in probes:
        connection.execute(query).fetchone()


def _validate_and_record(
    connection: sqlite3.Connection,
    partial_path: Path,
    validation_mode: str,
) -> None:
    pending = int(
        connection.execute("SELECT COUNT(*) FROM source_shard WHERE status!='complete'").fetchone()[0]
    )
    if pending:
        raise RuntimeError(f"Cannot publish truth database: {pending} source shards are incomplete")
    source_rows = int(connection.execute("SELECT COALESCE(SUM(row_count),0) FROM source_shard").fetchone()[0])
    routed_rows = int(
        connection.execute(
            "SELECT COALESCE(SUM(metadata_rows + edge_rows + dropped_rows),0) FROM source_shard"
        ).fetchone()[0]
    )
    if source_rows != routed_rows:
        raise RuntimeError(f"Row accounting mismatch: source={source_rows} routed={routed_rows}")
    if validation_mode not in {"full", "quick", "structural"}:
        raise ValueError(f"Unsupported validation mode: {validation_mode}")
    LOGGER.info("[truth.validate] structural checks started")
    _run_structural_validation(connection)
    if validation_mode == "full":
        LOGGER.info("[truth.validate] PRAGMA integrity_check started")
        integrity_rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
        validation_status = "ok"
    elif validation_mode == "quick":
        LOGGER.info("[truth.validate] PRAGMA quick_check(10) started")
        integrity_rows = [str(row[0]) for row in connection.execute("PRAGMA quick_check(10)")]
        validation_status = "quick_ok"
    else:
        LOGGER.warning(
            "[truth.validate] full SQLite scan skipped; run validate-index separately before archival"
        )
        integrity_rows = ["ok"]
        validation_status = "structural_ok"
    if integrity_rows != ["ok"]:
        raise RuntimeError(
            f"Truth database {validation_mode} validation failed: {integrity_rows[:10]}"
        )
    edge_count = int(
        connection.execute("SELECT COALESCE(SUM(edge_rows),0) FROM source_shard").fetchone()[0]
    )
    counts: dict[str, object] = {
        "edge_count": edge_count,
        "relation_count": int(connection.execute("SELECT COUNT(*) FROM relation_schema").fetchone()[0]),
        "type_count": int(connection.execute("SELECT COUNT(*) FROM type_schema").fetchone()[0]),
        # Exact counts for these large WITHOUT ROWID tables require full scans.
        # They are deliberately deferred so structural publication remains fast.
        "entity_count": "deferred",
        "alias_count": "deferred",
        "entity_type_count": "deferred",
        "cvt_count": "deferred",
    }
    for key, value in counts.items():
        set_key_value(connection, "build_manifest", key, value)
    set_key_value(connection, "build_manifest", "source_routed_row_count", routed_rows)
    set_key_value(connection, "build_manifest", "integrity_check", validation_status)
    set_key_value(connection, "build_manifest", "validation_mode", validation_mode)
    set_key_value(connection, "build_manifest", "database_size_bytes", database_size(partial_path))
    set_key_value(connection, "build_manifest", "build_complete", 1)
    set_key_value(
        connection,
        "build_manifest",
        "completed_at",
        datetime.now(timezone.utc).isoformat(),
    )
    connection.commit()
    LOGGER.info("[truth.validate] complete counts=%s", counts)


def build_truth_database(options: TruthBuildOptions) -> Path:
    if options.output.exists():
        if options.resume:
            LOGGER.info("Truth database already published; resume returns %s", options.output)
            return options.output
        raise FileExistsError(f"Refusing to overwrite existing database: {options.output}")
    options.staging_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = options.staging_dir / "sqlite_tmp"
    partial_path = _partial_path(options)
    if partial_path.exists() and not options.resume:
        raise FileExistsError(
            f"Partial truth database already exists at {partial_path}; use --resume or a new staging path"
        )

    if options.scan_workers > 0:
        pa.set_cpu_count(options.scan_workers)
    shards = _discover_shards(options.parquet_dir)
    total_rows = sum(shard.row_count for shard in shards)
    LOGGER.info(
        "Truth build source files=%d rows=%d compressed=%s output=%s partial=%s",
        len(shards),
        total_rows,
        human_bytes(sum(shard.size_bytes for shard in shards)),
        options.output,
        partial_path,
    )

    connection = sqlite3.connect(partial_path, timeout=120.0)
    try:
        configure_build_connection(connection, cache_mib=options.cache_mib, temp_dir=temp_dir)
        create_truth_schema(connection)
        _initialize_manifest(connection, shards)
        completed_before = int(
            connection.execute("SELECT COUNT(*) FROM source_shard WHERE status='complete'").fetchone()[0]
        )
        completed_rows = int(
            connection.execute(
                "SELECT COALESCE(SUM(row_count),0) FROM source_shard WHERE status='complete'"
            ).fetchone()[0]
        )
        reporter = ProgressReporter("truth.shards", len(shards), initial=completed_before)
        newly_processed = 0

        for shard_index, shard in enumerate(shards, start=1):
            row = connection.execute(
                "SELECT status FROM source_shard WHERE path=?", (str(shard.path),)
            ).fetchone()
            if row is not None and row[0] == "complete":
                continue
            shard_started = time.monotonic()
            stats = RouteStats()
            LOGGER.info(
                "[truth.scan] shard=%d/%d file=%s rows=%d started",
                shard_index,
                len(shards),
                shard.path.name,
                shard.row_count,
            )
            connection.execute("BEGIN")
            try:
                parquet = pq.ParquetFile(shard.path)
                shard_rows_seen = 0
                next_log_at = options.progress_every_rows
                for batch in parquet.iter_batches(
                    batch_size=options.batch_rows,
                    columns=[
                        "subject",
                        "predicate",
                        "object",
                        "object_type",
                        "object_datatype",
                        "object_language",
                    ],
                    use_threads=options.scan_workers != 1,
                ):
                    batch_stats = _route_batch(connection, batch)
                    stats.add(batch_stats)
                    shard_rows_seen += batch.num_rows
                    if options.progress_every_rows > 0 and shard_rows_seen >= next_log_at:
                        LOGGER.info(
                            "[truth.scan] shard=%d/%d rows=%d/%d metadata=%d edges=%d dropped=%d db=%s",
                            shard_index,
                            len(shards),
                            shard_rows_seen,
                            shard.row_count,
                            stats.metadata_rows,
                            stats.edge_rows,
                            stats.dropped_rows,
                            human_bytes(database_size(partial_path)),
                        )
                        next_log_at += options.progress_every_rows
                if stats.raw_rows != shard.row_count:
                    raise RuntimeError(
                        f"Parquet row mismatch for {shard.path}: metadata={shard.row_count} scanned={stats.raw_rows}"
                    )
                connection.execute(
                    """
                    UPDATE source_shard
                    SET status='complete', metadata_rows=?, edge_rows=?, dropped_rows=?, committed_at=?
                    WHERE path=?
                    """,
                    (
                        stats.metadata_rows,
                        stats.edge_rows,
                        stats.dropped_rows,
                        datetime.now(timezone.utc).isoformat(),
                        str(shard.path),
                    ),
                )
                connection.commit()
            except BaseException:
                connection.rollback()
                LOGGER.exception("[truth.scan] shard failed and rolled back file=%s", shard.path)
                raise

            newly_processed += 1
            completed_rows += shard.row_count
            completed_count = completed_before + newly_processed
            reporter.log(
                completed_count,
                detail=(
                    f"rows={completed_rows}/{total_rows} edges={stats.edge_rows} "
                    f"db={human_bytes(database_size(partial_path))} "
                    f"shard_elapsed={time.monotonic() - shard_started:.1f}s"
                ),
            )
            if options.stop_after_shards and newly_processed >= options.stop_after_shards:
                LOGGER.warning(
                    "Truth build intentionally stopped after %d new shards; partial preserved at %s",
                    newly_processed,
                    partial_path,
                )
                return partial_path

        _build_indexes(connection)
        _finalize_metadata_and_cvt(connection)
        _validate_and_record(connection, partial_path, options.validation_mode)
    finally:
        connection.close()

    atomic_publish(partial_path, options.output)
    LOGGER.info("Truth database published path=%s size=%s", options.output, human_bytes(database_size(options.output)))
    return options.output
