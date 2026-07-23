from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import sqlite3
import time
import unicodedata
from typing import Iterable, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import (
    FREEBASE_NS,
    ProgressReporter,
    atomic_publish,
    chunked,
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
from .compact_schema import COMPACT_TRUTH_INDEXES, create_compact_truth_schema
from .retention import (
    ALIAS_PREDICATE,
    DROP_EXACT,
    DROP_PREFIXES,
    INVERSE_RELATION_PROPERTY_FIELDS,
    MEDIATOR_PREDICATE,
    NAME_PREDICATE,
    RELATION_PROPERTY_FIELDS,
    SPECIAL_PREDICATES,
    TYPE_PARENT_PREDICATES,
    TYPE_PREDICATE,
)


LOGGER = logging.getLogger(__name__)

NUMERIC_DATATYPES = {
    "xsd:byte", "xsd:decimal", "xsd:double", "xsd:float", "xsd:int",
    "xsd:integer", "xsd:long", "xsd:negativeInteger", "xsd:nonNegativeInteger",
    "xsd:nonPositiveInteger", "xsd:positiveInteger", "xsd:short",
    "xsd:unsignedByte", "xsd:unsignedInt", "xsd:unsignedLong", "xsd:unsignedShort",
}
DATE_DATATYPES = {"xsd:date", "xsd:dateTime", "xsd:gYear", "xsd:gYearMonth"}
NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
UNTYPED_DATE_RE = re.compile(
    r"^[+-]?\d{4,}(?:-\d{2}(?:-\d{2})?)?(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)


@dataclass(frozen=True)
class CompactTruthBuildOptions:
    parquet_dir: Path
    output: Path
    staging_dir: Path
    resume: bool = False
    batch_rows: int = 500_000
    cache_mib: int = 16_384
    scan_workers: int = 4
    progress_every_rows: int = 5_000_000
    stop_after_shards: int | None = None
    validation_mode: str = "structural"


@dataclass(frozen=True)
class ShardMetadata:
    path: Path
    size_bytes: int
    row_count: int
    mtime_ns: int


@dataclass
class RouteStats:
    raw_rows: int = 0
    metadata_rows: int = 0
    entity_edge_rows: int = 0
    literal_edge_rows: int = 0
    dropped_rows: int = 0

    def add(self, other: "RouteStats") -> None:
        self.raw_rows += other.raw_rows
        self.metadata_rows += other.metadata_rows
        self.entity_edge_rows += other.entity_edge_rows
        self.literal_edge_rows += other.literal_edge_rows
        self.dropped_rows += other.dropped_rows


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
            ShardMetadata(path.resolve(), int(stat.st_size), int(parquet.metadata.num_rows), int(stat.st_mtime_ns))
        )
    return shards


def _partial_path(options: CompactTruthBuildOptions) -> Path:
    return options.staging_dir / f"compact_truth_{options.output.name}.partial"


def _literal_boolean(value: object) -> int | None:
    normalized = str(value or "").strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return 1
    if normalized in {"false", "0", "no"}:
        return 0
    return None


def _literal_norm(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _literal_values(value: str, datatype: str) -> tuple[float | None, str | None]:
    cleaned = value.strip().replace(",", "")
    value_num: float | None = None
    if datatype in NUMERIC_DATATYPES or (not datatype and NUMBER_RE.fullmatch(cleaned)):
        try:
            value_num = float(cleaned)
        except ValueError:
            value_num = None
    value_date: str | None = None
    if datatype in DATE_DATATYPES:
        value_date = cleaned if datatype == "xsd:gYear" else cleaned[:10]
    elif ("-" in cleaned or "T" in cleaned) and UNTYPED_DATE_RE.fullmatch(cleaned):
        # The official Freebase dump omits datatype decoration for a subset of
        # literals.  Preserve ISO-like dates without depending on a corrected
        # RDF dump; plain numeric years remain numeric values.
        value_date = cleaned[:10]
    return value_num, value_date


def _ensure_nodes(
    connection: sqlite3.Connection,
    keys: Iterable[str],
) -> dict[str, int]:
    unique = sorted(set(keys))
    if not unique:
        return {}
    connection.execute("DELETE FROM batch_node_key")
    connection.executemany(
        "INSERT INTO batch_node_key(node_key, node_kind) VALUES (?, ?)",
        ((key, 0 if is_mid_or_gid(key) else 1) for key in unique),
    )
    connection.execute(
        "INSERT OR IGNORE INTO node(node_key, node_kind) "
        "SELECT node_key, node_kind FROM batch_node_key"
    )
    return {
        str(key): int(node_id)
        for key, node_id in connection.execute(
            "SELECT n.node_key, n.node_id FROM node n JOIN batch_node_key b USING(node_key)"
        )
    }


def _lookup_ids(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_column: str,
    id_column: str,
    values: Iterable[str],
    cache: dict[str, int],
) -> dict[str, int]:
    unique = set(values)
    missing = sorted(unique - cache.keys())
    if missing:
        connection.executemany(
            f"INSERT OR IGNORE INTO {table}({key_column}) VALUES (?)",
            ((value,) for value in missing),
        )
        for batch in chunked(missing, 800):
            placeholders = ",".join("?" for _ in batch)
            for identifier, key in connection.execute(
                f"SELECT {id_column}, {key_column} FROM {table} "
                f"WHERE {key_column} IN ({placeholders})",
                tuple(batch),
            ):
                cache[str(key)] = int(identifier)
    return {value: cache[value] for value in unique}


def _upsert_labels(
    connection: sqlite3.Connection,
    rows: Iterable[tuple[int, str, str]],
) -> None:
    connection.executemany(
        """
        INSERT INTO entity_label(node_id, name, name_norm, language)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(node_id) DO UPDATE SET
          name=CASE WHEN excluded.language='en' AND entity_label.language!='en'
                    THEN excluded.name ELSE entity_label.name END,
          name_norm=CASE WHEN excluded.language='en' AND entity_label.language!='en'
                         THEN excluded.name_norm ELSE entity_label.name_norm END,
          language=CASE WHEN excluded.language='en' AND entity_label.language!='en'
                        THEN excluded.language ELSE entity_label.language END
        """,
        ((node_id, name, normalize_text(name), language) for node_id, name, language in rows),
    )


def _upsert_schema_labels(
    connection: sqlite3.Connection,
    rows: Iterable[tuple[str, str, str]],
) -> None:
    connection.executemany(
        """
        INSERT INTO schema_label_staging(resource_key, name, name_norm, language)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(resource_key) DO UPDATE SET
          name=CASE WHEN excluded.language='en' AND schema_label_staging.language!='en'
                    THEN excluded.name ELSE schema_label_staging.name END,
          name_norm=CASE WHEN excluded.language='en' AND schema_label_staging.language!='en'
                         THEN excluded.name_norm ELSE schema_label_staging.name_norm END,
          language=CASE WHEN excluded.language='en' AND schema_label_staging.language!='en'
                        THEN excluded.language ELSE schema_label_staging.language END
        """,
        ((key, name, normalize_text(name), language) for key, name, language in rows),
    )


def _route_batch(
    connection: sqlite3.Connection,
    batch: pa.RecordBatch,
    relation_cache: dict[str, int],
    type_cache: dict[str, int],
) -> RouteStats:
    subjects = batch.column(batch.schema.get_field_index("subject"))
    predicates = batch.column(batch.schema.get_field_index("predicate"))
    objects = batch.column(batch.schema.get_field_index("object"))
    object_types = batch.column(batch.schema.get_field_index("object_type"))
    object_datatypes = batch.column(batch.schema.get_field_index("object_datatype"))
    object_languages = pc.fill_null(
        batch.column(batch.schema.get_field_index("object_language")), ""
    )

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
    object_uri = pc.equal(object_types, "uri")
    object_literal = pc.equal(object_types, "literal")
    object_id = _and(object_uri, object_fb)
    english_or_empty = _or(pc.equal(object_languages, ""), pc.equal(object_languages, "en"))

    name_pred = _and(predicate_fb, pc.equal(predicate_short, NAME_PREDICATE))
    alias_pred = _and(predicate_fb, pc.equal(predicate_short, ALIAS_PREDICATE))
    type_pred = _and(predicate_fb, pc.equal(predicate_short, TYPE_PREDICATE))
    type_parent_pred = _and(
        predicate_fb,
        pc.is_in(predicate_short, value_set=pa.array(sorted(TYPE_PARENT_PREDICATES))),
    )
    mediator_pred = _and(predicate_fb, pc.equal(predicate_short, MEDIATOR_PREDICATE))
    relation_property_pred = _and(
        predicate_fb,
        pc.is_in(predicate_short, value_set=pa.array(sorted(RELATION_PROPERTY_FIELDS))),
    )
    inverse_relation_property_pred = _and(
        predicate_fb,
        pc.is_in(
            predicate_short,
            value_set=pa.array(sorted(INVERSE_RELATION_PROPERTY_FIELDS)),
        ),
    )
    special_pred = _and(
        predicate_fb,
        pc.is_in(predicate_short, value_set=pa.array(sorted(SPECIAL_PREDICATES))),
    )
    technical = _or(
        pc.is_in(predicate_short, value_set=pa.array(sorted(DROP_EXACT))),
        *(pc.starts_with(predicate_short, pattern=prefix) for prefix in DROP_PREFIXES),
    )
    unhandled_type = pc.starts_with(predicate_short, pattern="type.")
    relation_shaped = pc.match_substring(predicate_short, pattern=".")

    entity_name_mask = _and(name_pred, subject_mid, object_literal, english_or_empty)
    schema_name_mask = _and(name_pred, subject_fb, _not(subject_mid), object_literal, english_or_empty)
    alias_mask = _and(alias_pred, subject_mid, object_literal, english_or_empty)
    entity_type_mask = _and(type_pred, subject_mid, object_id)
    schema_kind_mask = _and(type_pred, subject_fb, _not(subject_mid), object_id)
    type_parent_mask = _and(type_parent_pred, subject_fb, object_id)
    # In the official RDF dump most mediator hints are attached to m.*
    # type-profile resources, not directly to executable relation-path types.
    # Preserve those profiles separately so post-build CVT repair can map them
    # to executable schema types without treating the profile MID as a type.
    mediator_profile_mask = _and(
        mediator_pred, subject_mid, object_literal
    )
    mediator_mask = _and(mediator_pred, subject_fb, _not(subject_mid), object_literal)
    relation_property_mask = _and(relation_property_pred, subject_fb)
    inverse_relation_property_mask = _and(
        inverse_relation_property_pred, subject_fb, object_id
    )

    semantic_base = _and(
        predicate_fb,
        subject_mid,
        relation_shaped,
        _not(special_pred),
        _not(technical),
        _not(unhandled_type),
    )
    entity_edge_mask = _and(semantic_base, object_id)
    literal_edge_mask = _and(semantic_base, object_literal, english_or_empty)

    metadata_masks = (
        entity_name_mask,
        schema_name_mask,
        alias_mask,
        entity_type_mask,
        schema_kind_mask,
        type_parent_mask,
        mediator_profile_mask,
        mediator_mask,
        relation_property_mask,
        inverse_relation_property_mask,
    )
    metadata_count = sum(_mask_count(mask) for mask in metadata_masks)
    entity_edge_count = _mask_count(entity_edge_mask)
    literal_edge_count = _mask_count(literal_edge_mask)
    raw_count = batch.num_rows
    stats = RouteStats(
        raw_rows=raw_count,
        metadata_rows=metadata_count,
        entity_edge_rows=entity_edge_count,
        literal_edge_rows=literal_edge_count,
        dropped_rows=raw_count - metadata_count - entity_edge_count - literal_edge_count,
    )
    if stats.dropped_rows < 0:
        raise RuntimeError("Compact router masks overlap; row accounting became negative")

    name_mids, names, name_languages = _masked_lists(
        entity_name_mask, subject_short, objects, object_languages
    )
    schema_keys, schema_names, schema_languages = _masked_lists(
        schema_name_mask, subject_short, objects, object_languages
    )
    alias_mids, aliases = _masked_lists(alias_mask, subject_short, objects)
    type_mids, type_keys = _masked_lists(entity_type_mask, subject_short, object_short)
    schema_resources, schema_kinds = _masked_lists(schema_kind_mask, subject_short, object_short)
    child_types, parent_predicates, parent_types = _masked_lists(
        type_parent_mask, subject_short, predicate_short, object_short
    )
    mediator_profile_mids, mediator_profile_values = _masked_lists(
        mediator_profile_mask, subject_short, objects
    )
    mediator_types, mediator_values = _masked_lists(mediator_mask, subject_short, objects)
    prop_subjects, prop_predicates, prop_objects, prop_object_types = _masked_lists(
        relation_property_mask, subject_short, predicate_short, objects, object_types
    )
    inverse_type_keys, inverse_predicates, inverse_properties = _masked_lists(
        inverse_relation_property_mask, subject_short, predicate_short, object_short
    )
    entity_heads, entity_relations, entity_tails = _masked_lists(
        entity_edge_mask, subject_short, predicate_short, object_short
    )
    literal_heads, literal_relations, literal_values, literal_datatypes, literal_languages = _masked_lists(
        literal_edge_mask,
        subject_short,
        predicate_short,
        objects,
        object_datatypes,
        object_languages,
    )

    node_keys = {
        str(value)
        for values in (
            name_mids,
            alias_mids,
            type_mids,
            mediator_profile_mids,
            entity_heads,
            entity_tails,
            literal_heads,
        )
        for value in values
        if value
    }
    node_ids = _ensure_nodes(connection, node_keys)

    all_type_keys = {
        str(value)
        for values in (
            type_keys,
            child_types,
            parent_types,
            mediator_types,
            inverse_type_keys,
        )
        for value in values
        if value
    }
    for resource, kind in zip(schema_resources, schema_kinds):
        if resource and kind and str(kind) in {"type.type", "type.enumeration"}:
            all_type_keys.add(str(resource))
    type_ids = _lookup_ids(
        connection,
        table="type_schema",
        key_column="type_key",
        id_column="type_id",
        values=all_type_keys,
        cache=type_cache,
    )

    relation_keys = {str(value) for value in (*entity_relations, *literal_relations) if value}
    relation_keys.update(
        str(resource)
        for resource, kind in zip(schema_resources, schema_kinds)
        if resource and kind and str(kind) == "type.property"
    )
    relation_keys.update(str(value) for value in prop_subjects if value)
    relation_keys.update(str(value) for value in inverse_properties if value)
    relation_ids = _lookup_ids(
        connection,
        table="relation_schema",
        key_column="relation",
        id_column="relation_id",
        values=relation_keys,
        cache=relation_cache,
    )

    _upsert_labels(
        connection,
        (
            (node_ids[str(mid)], str(name), str(language or ""))
            for mid, name, language in zip(name_mids, names, name_languages)
            if mid and name
        ),
    )
    _upsert_schema_labels(
        connection,
        (
            (str(key), str(name), str(language or ""))
            for key, name, language in zip(schema_keys, schema_names, schema_languages)
            if key and name
        ),
    )
    connection.executemany(
        "INSERT OR IGNORE INTO entity_alias(node_id, alias, alias_norm) VALUES (?, ?, ?)",
        (
            (node_ids[str(mid)], str(alias), normalize_text(str(alias)))
            for mid, alias in zip(alias_mids, aliases)
            if mid and alias
        ),
    )
    connection.executemany(
        "INSERT OR IGNORE INTO entity_type(node_id, type_id) VALUES (?, ?)",
        (
            (node_ids[str(mid)], type_ids[str(type_key)])
            for mid, type_key in zip(type_mids, type_keys)
            if mid and type_key
        ),
    )
    for profile_mid, value in zip(mediator_profile_mids, mediator_profile_values):
        marker = _literal_boolean(value)
        if profile_mid and marker is not None:
            connection.execute(
                """
                INSERT INTO mediator_profile(node_id, marker) VALUES (?, ?)
                ON CONFLICT(node_id) DO UPDATE SET marker=excluded.marker
                """,
                (node_ids[str(profile_mid)], marker),
            )
    connection.executemany(
        """
        INSERT INTO type_parent(child_type_id, parent_type_id, source_mask)
        VALUES (?, ?, ?)
        ON CONFLICT(child_type_id, parent_type_id) DO UPDATE SET
          source_mask=type_parent.source_mask | excluded.source_mask
        """,
        (
            (
                type_ids[str(child)],
                type_ids[str(parent)],
                TYPE_PARENT_PREDICATES[str(predicate)],
            )
            for child, predicate, parent in zip(
                child_types, parent_predicates, parent_types
            )
            if child and predicate and parent
        ),
    )
    for type_key, value in zip(mediator_types, mediator_values):
        marker = _literal_boolean(value)
        if type_key and marker is not None:
            connection.execute(
                "UPDATE type_schema SET is_mediator=? WHERE type_id=?",
                (marker, type_ids[str(type_key)]),
            )
    for resource, predicate, object_value, object_type in zip(
        prop_subjects, prop_predicates, prop_objects, prop_object_types
    ):
        if not resource or not predicate:
            continue
        relation_id = relation_ids[str(resource)]
        field = RELATION_PROPERTY_FIELDS[str(predicate)]
        if field == "is_unique":
            value: object = _literal_boolean(object_value)
        else:
            value = str(object_value or "")
            if object_type == "uri" and str(value).startswith(FREEBASE_NS):
                value = str(value)[len(FREEBASE_NS) :]
        connection.execute(f"UPDATE relation_schema SET {field}=? WHERE relation_id=?", (value, relation_id))
    for type_key, predicate, relation in zip(
        inverse_type_keys, inverse_predicates, inverse_properties
    ):
        if not type_key or not predicate or not relation:
            continue
        field = INVERSE_RELATION_PROPERTY_FIELDS[str(predicate)]
        # Direct type.property.schema/expected_type declarations remain
        # authoritative.  The inverse declarations only fill missing values.
        connection.execute(
            f"UPDATE relation_schema SET {field}=? "
            f"WHERE relation_id=? AND ({field} IS NULL OR {field}='')",
            (str(type_key), relation_ids[str(relation)]),
        )

    entity_rows = [
        (node_ids[str(head)], relation_ids[str(relation)], node_ids[str(tail)])
        for head, relation, tail in zip(entity_heads, entity_relations, entity_tails)
        if head and relation and tail
    ]
    connection.executemany(
        "INSERT INTO entity_edge(head_id, relation_id, tail_id) VALUES (?, ?, ?)",
        entity_rows,
    )
    literal_rows: list[tuple[object, ...]] = []
    for head, relation, value, datatype, language in zip(
        literal_heads, literal_relations, literal_values, literal_datatypes, literal_languages
    ):
        if not head or not relation or value is None:
            continue
        value_s = str(value)
        datatype_s = normalize_datatype(str(datatype or ""))
        value_num, value_date = _literal_values(value_s, datatype_s)
        literal_rows.append(
            (
                node_ids[str(head)],
                relation_ids[str(relation)],
                value_s,
                _literal_norm(value_s),
                value_num,
                value_date,
                datatype_s,
                str(language or ""),
            )
        )
    connection.executemany(
        """
        INSERT INTO literal_edge(
          head_id, relation_id, value_text, value_norm, value_num, value_date, datatype, language
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        literal_rows,
    )

    entity_counts = Counter(row[1] for row in entity_rows)
    literal_counts = Counter(int(row[1]) for row in literal_rows)
    connection.executemany(
        """
        INSERT INTO relation_stats(relation_id, entity_edge_count, literal_edge_count)
        VALUES (?, ?, ?)
        ON CONFLICT(relation_id) DO UPDATE SET
          entity_edge_count=relation_stats.entity_edge_count+excluded.entity_edge_count,
          literal_edge_count=relation_stats.literal_edge_count+excluded.literal_edge_count
        """,
        (
            (relation_id, entity_counts.get(relation_id, 0), literal_counts.get(relation_id, 0))
            for relation_id in entity_counts.keys() | literal_counts.keys()
        ),
    )
    return stats


def _initialize_manifest(connection: sqlite3.Connection, shards: Sequence[ShardMetadata]) -> None:
    signature_rows = [(str(s.path), s.size_bytes, s.row_count, s.mtime_ns) for s in shards]
    signature = source_signature(signature_rows)
    previous = get_key_value(connection, "build_manifest", "source_signature")
    if previous is not None and previous != signature:
        raise RuntimeError("Parquet source changed; use a new compact output/staging path")
    set_key_value(connection, "build_manifest", "source_signature", signature)
    set_key_value(connection, "build_manifest", "source_file_count", len(shards))
    set_key_value(connection, "build_manifest", "source_row_count", sum(s.row_count for s in shards))
    set_key_value(connection, "build_manifest", "source_size_bytes", sum(s.size_bytes for s in shards))
    set_key_value(connection, "build_manifest", "schema_version", 2)
    set_key_value(connection, "build_manifest", "storage_model", "compact_integer")
    connection.executemany(
        """
        INSERT INTO source_shard(path, size_bytes, row_count, mtime_ns, status)
        VALUES (?, ?, ?, ?, 'pending')
        ON CONFLICT(path) DO UPDATE SET
          size_bytes=excluded.size_bytes, row_count=excluded.row_count, mtime_ns=excluded.mtime_ns
        """,
        signature_rows,
    )
    connection.commit()


def _derive_name(value: str) -> str:
    return value.rsplit(".", 1)[-1].replace("_", " ").strip()


def _build_indexes(connection: sqlite3.Connection) -> None:
    for position, (name, statement) in enumerate(COMPACT_TRUTH_INDEXES, start=1):
        key = f"index:{name}"
        if get_key_value(connection, "build_progress", key) == "complete":
            LOGGER.info("[compact.index] %d/%d %s resume-skip", position, len(COMPACT_TRUTH_INDEXES), name)
            continue
        started = time.monotonic()
        LOGGER.info("[compact.index] %d/%d %s started", position, len(COMPACT_TRUTH_INDEXES), name)
        connection.execute(statement)
        set_key_value(connection, "build_progress", key, "complete")
        connection.commit()
        LOGGER.info("[compact.index] %d/%d %s done elapsed=%.1fs", position, len(COMPACT_TRUTH_INDEXES), name, time.monotonic() - started)


def _finalize(connection: sqlite3.Connection) -> None:
    if get_key_value(connection, "build_progress", "metadata_finalized") == "complete":
        LOGGER.info("[compact.finalize] resume-skip")
        return
    LOGGER.info("[compact.finalize] schema labels and explicit CVT nodes")
    connection.execute("BEGIN")
    connection.execute(
        """
        UPDATE relation_schema SET
          name=(SELECT name FROM schema_label_staging s WHERE s.resource_key=relation_schema.relation),
          name_norm=(SELECT name_norm FROM schema_label_staging s WHERE s.resource_key=relation_schema.relation)
        WHERE EXISTS (SELECT 1 FROM schema_label_staging s WHERE s.resource_key=relation_schema.relation)
        """
    )
    connection.execute(
        """
        UPDATE type_schema SET
          name=(SELECT name FROM schema_label_staging s WHERE s.resource_key=type_schema.type_key),
          name_norm=(SELECT name_norm FROM schema_label_staging s WHERE s.resource_key=type_schema.type_key)
        WHERE EXISTS (SELECT 1 FROM schema_label_staging s WHERE s.resource_key=type_schema.type_key)
        """
    )
    for relation_id, relation in connection.execute(
        "SELECT relation_id, relation FROM relation_schema WHERE name IS NULL OR name=''"
    ).fetchall():
        name = _derive_name(str(relation))
        connection.execute(
            "UPDATE relation_schema SET name=?, name_norm=? WHERE relation_id=?",
            (name, normalize_text(name), int(relation_id)),
        )
    for type_id, type_key in connection.execute(
        "SELECT type_id, type_key FROM type_schema WHERE name IS NULL OR name=''"
    ).fetchall():
        name = _derive_name(str(type_key))
        connection.execute(
            "UPDATE type_schema SET name=?, name_norm=? WHERE type_id=?",
            (name, normalize_text(name), int(type_id)),
        )
    connection.execute(
        """
        INSERT OR IGNORE INTO cvt_node(node_id, source, confidence)
        SELECT et.node_id, 'explicit_type', 1.0
        FROM entity_type et JOIN type_schema ts ON ts.type_id=et.type_id
        WHERE ts.is_mediator=1
        """
    )
    connection.execute("DROP TABLE schema_label_staging")
    set_key_value(connection, "build_progress", "metadata_finalized", "complete")
    connection.commit()


def _validate(connection: sqlite3.Connection, partial: Path, mode: str) -> None:
    pending = int(connection.execute("SELECT COUNT(*) FROM source_shard WHERE status!='complete'").fetchone()[0])
    if pending:
        raise RuntimeError(f"Cannot publish compact truth: {pending} shards incomplete")
    source_rows, routed_rows = connection.execute(
        """
        SELECT COALESCE(SUM(row_count),0),
               COALESCE(SUM(metadata_rows+entity_edge_rows+literal_edge_rows+dropped_rows),0)
        FROM source_shard
        """
    ).fetchone()
    if int(source_rows) != int(routed_rows):
        raise RuntimeError(f"Compact row accounting mismatch source={source_rows} routed={routed_rows}")
    actual_indexes = {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    missing = sorted({name for name, _ in COMPACT_TRUTH_INDEXES} - actual_indexes)
    if missing:
        raise RuntimeError(f"Compact truth missing indexes: {missing}")
    probes = (
        "SELECT 1 FROM entity_edge INDEXED BY idx_entity_edge_head LIMIT 1",
        "SELECT 1 FROM entity_edge INDEXED BY idx_entity_edge_tail LIMIT 1",
        "SELECT 1 FROM literal_edge INDEXED BY idx_literal_edge_head LIMIT 1",
        "SELECT 1 FROM entity_type INDEXED BY idx_entity_type_type LIMIT 1",
    )
    for query in probes:
        connection.execute(query).fetchone()
    if mode == "full":
        rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
        status = "ok"
    elif mode == "quick":
        rows = [str(row[0]) for row in connection.execute("PRAGMA quick_check(10)")]
        status = "quick_ok"
    elif mode == "structural":
        rows = ["ok"]
        status = "structural_ok"
    else:
        raise ValueError(f"Unsupported validation mode: {mode}")
    if rows != ["ok"]:
        raise RuntimeError(f"Compact truth validation failed: {rows[:10]}")
    entity_edges, literal_edges = connection.execute(
        "SELECT COALESCE(SUM(entity_edge_rows),0), COALESCE(SUM(literal_edge_rows),0) FROM source_shard"
    ).fetchone()
    manifest = {
        "entity_edge_count": entity_edges,
        "literal_edge_count": literal_edges,
        "retained_edge_count": int(entity_edges) + int(literal_edges),
        "source_routed_row_count": routed_rows,
        "integrity_check": status,
        "validation_mode": mode,
        "database_size_bytes": database_size(partial),
        "build_complete": 1,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    for key, value in manifest.items():
        set_key_value(connection, "build_manifest", key, value)
    connection.commit()
    LOGGER.info("[compact.validate] complete %s", manifest)


def build_compact_truth_database(options: CompactTruthBuildOptions) -> Path:
    if options.output.exists():
        if options.resume:
            LOGGER.info("Compact truth already published; resume returns %s", options.output)
            return options.output
        raise FileExistsError(f"Refusing to overwrite existing database: {options.output}")
    options.staging_dir.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(options)
    if partial.exists() and not options.resume:
        raise FileExistsError(f"Partial compact truth exists at {partial}; use --resume")
    if options.scan_workers > 0:
        pa.set_cpu_count(options.scan_workers)
    shards = _discover_shards(options.parquet_dir)
    total_rows = sum(shard.row_count for shard in shards)
    LOGGER.info(
        "Compact truth build files=%d rows=%d compressed=%s output=%s partial=%s",
        len(shards), total_rows, human_bytes(sum(s.size_bytes for s in shards)), options.output, partial,
    )
    connection = sqlite3.connect(partial, timeout=120.0)
    try:
        configure_build_connection(
            connection, cache_mib=options.cache_mib, temp_dir=options.staging_dir / "sqlite_tmp"
        )
        create_compact_truth_schema(connection)
        _initialize_manifest(connection, shards)
        relation_cache = {
            str(relation): int(relation_id)
            for relation_id, relation in connection.execute("SELECT relation_id, relation FROM relation_schema")
        }
        type_cache = {
            str(type_key): int(type_id)
            for type_id, type_key in connection.execute("SELECT type_id, type_key FROM type_schema")
        }
        completed_before = int(connection.execute("SELECT COUNT(*) FROM source_shard WHERE status='complete'").fetchone()[0])
        reporter = ProgressReporter("compact.shards", len(shards), initial=completed_before)
        newly_processed = 0
        completed_rows = int(connection.execute("SELECT COALESCE(SUM(row_count),0) FROM source_shard WHERE status='complete'").fetchone()[0])
        for shard_index, shard in enumerate(shards, start=1):
            state = connection.execute("SELECT status FROM source_shard WHERE path=?", (str(shard.path),)).fetchone()
            if state is not None and state[0] == "complete":
                continue
            started = time.monotonic()
            stats = RouteStats()
            LOGGER.info("[compact.scan] shard=%d/%d file=%s rows=%d", shard_index, len(shards), shard.path.name, shard.row_count)
            connection.execute("BEGIN")
            try:
                parquet = pq.ParquetFile(shard.path)
                seen = 0
                next_log = options.progress_every_rows
                for batch in parquet.iter_batches(
                    batch_size=options.batch_rows,
                    columns=("subject", "predicate", "object", "object_type", "object_datatype", "object_language"),
                    use_threads=options.scan_workers != 1,
                ):
                    stats.add(_route_batch(connection, batch, relation_cache, type_cache))
                    seen += batch.num_rows
                    if options.progress_every_rows > 0 and seen >= next_log:
                        LOGGER.info(
                            "[compact.scan] shard=%d/%d rows=%d/%d metadata=%d entity_edges=%d literal_edges=%d dropped=%d db=%s",
                            shard_index, len(shards), seen, shard.row_count, stats.metadata_rows,
                            stats.entity_edge_rows, stats.literal_edge_rows, stats.dropped_rows,
                            human_bytes(database_size(partial)),
                        )
                        next_log += options.progress_every_rows
                if stats.raw_rows != shard.row_count:
                    raise RuntimeError(f"Parquet row mismatch {shard.path}: {stats.raw_rows} != {shard.row_count}")
                connection.execute(
                    """
                    UPDATE source_shard SET status='complete', metadata_rows=?, entity_edge_rows=?,
                      literal_edge_rows=?, dropped_rows=?, committed_at=? WHERE path=?
                    """,
                    (
                        stats.metadata_rows, stats.entity_edge_rows, stats.literal_edge_rows,
                        stats.dropped_rows, datetime.now(timezone.utc).isoformat(), str(shard.path),
                    ),
                )
                connection.commit()
            except BaseException:
                connection.rollback()
                LOGGER.exception("[compact.scan] shard failed and rolled back file=%s", shard.path)
                raise
            newly_processed += 1
            completed_rows += shard.row_count
            reporter.log(
                completed_before + newly_processed,
                detail=f"rows={completed_rows}/{total_rows} kept_edges={stats.entity_edge_rows + stats.literal_edge_rows} db={human_bytes(database_size(partial))} shard_elapsed={time.monotonic()-started:.1f}s",
            )
            if options.stop_after_shards and newly_processed >= options.stop_after_shards:
                LOGGER.warning("Compact build stopped after %d new shards; partial=%s", newly_processed, partial)
                return partial
        _build_indexes(connection)
        _finalize(connection)
        if get_key_value(connection, "build_progress", "analyze_complete") != "1":
            connection.execute("PRAGMA analysis_limit=1000")
            connection.execute("ANALYZE")
            set_key_value(connection, "build_progress", "analyze_complete", 1)
            connection.commit()
        _validate(connection, partial, options.validation_mode)
    finally:
        connection.close()
    atomic_publish(partial, options.output)
    LOGGER.info("Compact truth published path=%s size=%s", options.output, human_bytes(database_size(options.output)))
    return options.output
