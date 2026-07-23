from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
import time

from .common import (
    atomic_publish,
    configure_build_connection,
    database_size,
    get_key_value,
    human_bytes,
    normalize_text,
    set_key_value,
)
from .compact_schema import COMPACT_RUNTIME_INDEXES, create_compact_runtime_schema


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompactRuntimeBuildOptions:
    truth_db: Path
    output: Path
    staging_dir: Path
    resume: bool = False
    batch_rows: int = 250_000
    cache_mib: int = 16_384
    materialize_cvt_literals: bool = True
    validation_mode: str = "structural"


@dataclass(frozen=True)
class CompactLiteralIndexOptions:
    runtime_db: Path
    staging_dir: Path
    batch_rows: int = 1_000_000
    cache_mib: int = 8_192


def _partial_path(options: CompactRuntimeBuildOptions) -> Path:
    return options.staging_dir / f"compact_runtime_{options.output.name}.partial"


def _source_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def _initialize(connection: sqlite3.Connection, options: CompactRuntimeBuildOptions) -> None:
    complete = connection.execute(
        "SELECT value FROM truth.build_manifest WHERE key='build_complete'"
    ).fetchone()
    schema = connection.execute(
        "SELECT value FROM truth.build_manifest WHERE key='schema_version'"
    ).fetchone()
    integrity = connection.execute(
        "SELECT value FROM truth.build_manifest WHERE key='integrity_check'"
    ).fetchone()
    if complete is None or str(complete[0]) != "1":
        raise RuntimeError("Compact truth is not marked complete")
    if schema is None or str(schema[0]) != "2":
        raise RuntimeError("build-compact-runtime requires compact truth schema_version=2")
    if integrity is None or str(integrity[0]) not in {"ok", "quick_ok", "structural_ok"}:
        raise RuntimeError("Compact truth has no successful validation marker")
    if options.materialize_cvt_literals:
        cvt_row = connection.execute("SELECT 1 FROM truth.cvt_node LIMIT 1").fetchone()
        if cvt_row is None:
            raise RuntimeError(
                "Compact truth has no CVT nodes; run `kgqa-harness repair-cvt --apply` "
                "before building a CVT-enabled runtime"
            )
    signature = _source_signature(options.truth_db)
    previous = get_key_value(connection, "metadata", "source_signature")
    if previous is not None and previous != signature:
        raise RuntimeError("Compact truth changed while runtime sidecar was being built")
    setting = "1" if options.materialize_cvt_literals else "0"
    previous_setting = get_key_value(connection, "metadata", "materialize_cvt_literals")
    if previous_setting is not None and previous_setting != setting:
        raise RuntimeError("Cannot change CVT materialization while resuming")
    metadata = {
        "schema_version": 2,
        "storage_model": "compact_sidecar",
        "source_truth_db": options.truth_db.resolve(),
        "source_signature": signature,
        "source_truth_validation": str(integrity[0]),
        "materialize_cvt_literals": setting,
        "validation_mode": options.validation_mode,
    }
    for key, value in metadata.items():
        set_key_value(connection, "metadata", key, value)
    connection.commit()


def _build_relation_tables(connection: sqlite3.Connection, batch_rows: int) -> None:
    if get_key_value(connection, "build_progress", "relation_tables_complete") == "1":
        LOGGER.info("[compact.runtime.relations] resume-skip")
        return
    connection.execute("BEGIN")
    connection.execute("DELETE FROM relation_lookup")
    connection.execute("DELETE FROM relation_stats")
    connection.execute(
        """
        INSERT INTO relation_stats(relation_id, entity_edge_count, literal_edge_count)
        SELECT relation_id, entity_edge_count, literal_edge_count FROM truth.relation_stats
        """
    )
    rows: list[tuple[str, int, str, int]] = []
    processed = 0
    for relation_id, relation, name in connection.execute(
        "SELECT relation_id, relation, name FROM truth.relation_schema ORDER BY relation_id"
    ):
        relation_s = str(relation)
        name_s = str(name or relation_s.rsplit(".", 1)[-1].replace("_", " "))
        rows.append((normalize_text(relation_s), int(relation_id), name_s, 0))
        rows.append((normalize_text(name_s), int(relation_id), name_s, 1))
        processed += 1
        if len(rows) >= batch_rows:
            connection.executemany(
                "INSERT INTO relation_lookup(lookup_norm, relation_id, relation_name, lookup_source) VALUES (?, ?, ?, ?)",
                rows,
            )
            rows.clear()
    if rows:
        connection.executemany(
            "INSERT INTO relation_lookup(lookup_norm, relation_id, relation_name, lookup_source) VALUES (?, ?, ?, ?)",
            rows,
        )
    set_key_value(connection, "build_progress", "relation_tables_complete", 1)
    connection.commit()
    LOGGER.info("[compact.runtime.relations] done relations=%d", processed)


def _materialize_cvt_literals(connection: sqlite3.Connection, batch_rows: int) -> None:
    if get_key_value(connection, "build_progress", "cvt_literal_complete") == "1":
        LOGGER.info("[compact.runtime.cvt] resume-skip")
        return
    max_node = int(connection.execute("SELECT COALESCE(MAX(node_id),0) FROM truth.cvt_node").fetchone()[0])
    if max_node <= 0:
        raise RuntimeError("CVT literal materialization requested but truth.cvt_node is empty")
    last = int(get_key_value(connection, "build_progress", "cvt_literal_last") or 0)
    materialized = int(get_key_value(connection, "build_progress", "cvt_literal_count") or 0)
    while last < max_node:
        upper_row = connection.execute(
            """
            SELECT COALESCE(MAX(node_id), ?) FROM (
              SELECT node_id FROM truth.cvt_node WHERE node_id>? ORDER BY node_id LIMIT ?
            )
            """,
            (last, last, batch_rows),
        ).fetchone()
        upper = int(upper_row[0])
        if upper <= last:
            break
        started = time.monotonic()
        connection.execute("BEGIN")
        try:
            connection.execute(
                """
                INSERT OR IGNORE INTO cvt_literal(
                  attribute_edge_id, value_edge_id, source_id, attribute_relation_id,
                  cvt_id, value_relation_id, value_norm, value_num, value_date
                )
                SELECT attribute_edge.edge_id, value_edge.edge_id, attribute_edge.head_id,
                       attribute_edge.relation_id, attribute_edge.tail_id,
                       value_edge.relation_id, value_edge.value_norm,
                       value_edge.value_num, value_edge.value_date
                FROM truth.cvt_node cvt
                JOIN truth.entity_edge attribute_edge
                  ON attribute_edge.tail_id=cvt.node_id
                JOIN truth.literal_edge value_edge
                  ON value_edge.head_id=cvt.node_id
                WHERE cvt.node_id>? AND cvt.node_id<=?
                """,
                (last, upper),
            )
            inserted = int(connection.execute("SELECT changes()").fetchone()[0])
            materialized += inserted
            set_key_value(connection, "build_progress", "cvt_literal_last", upper)
            set_key_value(connection, "build_progress", "cvt_literal_count", materialized)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last = upper
        LOGGER.info(
            "[compact.runtime.cvt] node_id=%d/%d inserted=%d total=%d db=%s elapsed=%.1fs",
            last,
            max_node,
            inserted,
            materialized,
            human_bytes(database_size(Path(connection.execute("PRAGMA database_list").fetchone()[2]))),
            time.monotonic() - started,
        )
    set_key_value(connection, "build_progress", "cvt_literal_complete", 1)
    connection.commit()


def _materialize_direct_literal_values(
    connection: sqlite3.Connection, batch_rows: int
) -> None:
    if get_key_value(connection, "build_progress", "direct_literal_value_complete") == "1":
        LOGGER.info("[compact.runtime.literal] resume-skip")
        return
    max_edge = int(
        connection.execute("SELECT COALESCE(MAX(edge_id),0) FROM truth.literal_edge").fetchone()[0]
    )
    last = int(get_key_value(connection, "build_progress", "direct_literal_value_last") or 0)
    materialized = int(
        get_key_value(connection, "build_progress", "direct_literal_value_count") or 0
    )
    while last < max_edge:
        upper_row = connection.execute(
            """
            SELECT COALESCE(MAX(edge_id), ?) FROM (
              SELECT edge_id FROM truth.literal_edge WHERE edge_id>? ORDER BY edge_id LIMIT ?
            )
            """,
            (last, last, batch_rows),
        ).fetchone()
        upper = int(upper_row[0])
        if upper <= last:
            break
        started = time.monotonic()
        connection.execute("BEGIN")
        try:
            connection.execute(
                """
                INSERT OR IGNORE INTO direct_literal_value(
                  edge_id, source_id, relation_id, value_num, value_date
                )
                SELECT edge_id, head_id, relation_id, value_num, value_date
                FROM truth.literal_edge
                WHERE edge_id>? AND edge_id<=?
                  AND (value_num IS NOT NULL OR value_date IS NOT NULL)
                """,
                (last, upper),
            )
            inserted = int(connection.execute("SELECT changes()").fetchone()[0])
            materialized += inserted
            set_key_value(connection, "build_progress", "direct_literal_value_last", upper)
            set_key_value(
                connection, "build_progress", "direct_literal_value_count", materialized
            )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last = upper
        LOGGER.info(
            "[compact.runtime.literal] edge_id=%d/%d inserted=%d total=%d elapsed=%.1fs",
            last,
            max_edge,
            inserted,
            materialized,
            time.monotonic() - started,
        )
    set_key_value(connection, "build_progress", "direct_literal_value_complete", 1)
    set_key_value(connection, "metadata", "materialize_direct_literal_values", 1)
    connection.commit()


def _build_indexes(connection: sqlite3.Connection) -> None:
    for position, (name, statement) in enumerate(COMPACT_RUNTIME_INDEXES, start=1):
        key = f"index:{name}"
        if get_key_value(connection, "build_progress", key) == "complete":
            LOGGER.info("[compact.runtime.index] %d/%d %s resume-skip", position, len(COMPACT_RUNTIME_INDEXES), name)
            continue
        started = time.monotonic()
        LOGGER.info("[compact.runtime.index] %d/%d %s started", position, len(COMPACT_RUNTIME_INDEXES), name)
        connection.execute(statement)
        set_key_value(connection, "build_progress", key, "complete")
        connection.commit()
        LOGGER.info("[compact.runtime.index] %s done elapsed=%.1fs", name, time.monotonic() - started)


def _validate(connection: sqlite3.Connection, partial: Path, mode: str) -> None:
    actual = {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    missing = sorted({name for name, _ in COMPACT_RUNTIME_INDEXES} - actual)
    if missing:
        raise RuntimeError(f"Compact runtime missing indexes: {missing}")
    for query in (
        "SELECT 1 FROM relation_lookup INDEXED BY idx_relation_lookup_norm LIMIT 1",
        "SELECT 1 FROM cvt_literal INDEXED BY idx_cvt_literal_source_path LIMIT 1",
        "SELECT 1 FROM direct_literal_value INDEXED BY idx_direct_literal_relation_num "
        "WHERE value_num IS NOT NULL LIMIT 1",
    ):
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
        raise RuntimeError(f"Compact runtime validation failed: {rows[:10]}")
    metadata = {
        "integrity_check": status,
        "database_size_bytes": database_size(partial),
        "build_complete": 1,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    for key, value in metadata.items():
        set_key_value(connection, "metadata", key, value)
    connection.commit()


def build_compact_runtime_index(options: CompactRuntimeBuildOptions) -> Path:
    if not options.truth_db.exists():
        raise FileNotFoundError(options.truth_db)
    if options.output.exists():
        if options.resume:
            LOGGER.info("Compact runtime already published; resume returns %s", options.output)
            return options.output
        raise FileExistsError(f"Refusing to overwrite existing database: {options.output}")
    options.staging_dir.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(options)
    if partial.exists() and not options.resume:
        raise FileExistsError(f"Partial compact runtime exists at {partial}; use --resume")
    LOGGER.info("Compact runtime sidecar truth=%s output=%s partial=%s", options.truth_db, options.output, partial)
    connection = sqlite3.connect(
        f"file:{partial.resolve()}?mode=rwc",
        uri=True,
        timeout=120.0,
    )
    try:
        configure_build_connection(
            connection, cache_mib=options.cache_mib, temp_dir=options.staging_dir / "sqlite_tmp"
        )
        create_compact_runtime_schema(connection)
        truth_uri = f"file:{options.truth_db.resolve()}?mode=ro&immutable=1"
        connection.execute("ATTACH DATABASE ? AS truth", (truth_uri,))
        _initialize(connection, options)
        _build_relation_tables(connection, options.batch_rows)
        if options.materialize_cvt_literals:
            _materialize_cvt_literals(connection, options.batch_rows)
        else:
            set_key_value(connection, "build_progress", "cvt_literal_complete", 1)
            connection.commit()
        _materialize_direct_literal_values(connection, options.batch_rows)
        _build_indexes(connection)
        if get_key_value(connection, "build_progress", "analyze_complete") != "1":
            connection.execute("PRAGMA analysis_limit=1000")
            connection.execute("ANALYZE main")
            set_key_value(connection, "build_progress", "analyze_complete", 1)
            connection.commit()
        _validate(connection, partial, options.validation_mode)
        connection.execute("DETACH DATABASE truth")
    finally:
        connection.close()
    atomic_publish(partial, options.output)
    LOGGER.info("Compact runtime published path=%s size=%s", options.output, human_bytes(database_size(options.output)))
    return options.output


def build_compact_literal_indexes(options: CompactLiteralIndexOptions) -> Path:
    """Add resumable value-first literal indexes to an existing compact runtime."""
    if not options.runtime_db.exists():
        raise FileNotFoundError(options.runtime_db)
    options.staging_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        f"file:{options.runtime_db.resolve()}?mode=rw",
        uri=True,
        timeout=120.0,
    )
    try:
        temp_dir = options.staging_dir / "sqlite_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute(f"PRAGMA cache_size={-max(options.cache_mib, 1) * 1024}")
        create_compact_runtime_schema(connection)
        truth_row = connection.execute(
            "SELECT value FROM metadata WHERE key='source_truth_db'"
        ).fetchone()
        if truth_row is None:
            raise RuntimeError("runtime metadata has no source_truth_db")
        truth_db = Path(str(truth_row[0]))
        if not truth_db.exists():
            raise FileNotFoundError(truth_db)
        connection.execute(
            "ATTACH DATABASE ? AS truth",
            (f"file:{truth_db.resolve()}?mode=ro&immutable=1",),
        )
        _materialize_direct_literal_values(connection, max(1, options.batch_rows))
        _build_indexes(connection)
        connection.execute("PRAGMA analysis_limit=1000")
        connection.execute("ANALYZE main.direct_literal_value")
        set_key_value(connection, "metadata", "literal_reverse_indexes_complete", 1)
        connection.commit()
        connection.execute("DETACH DATABASE truth")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()
    LOGGER.info(
        "Compact literal indexes ready path=%s size=%s",
        options.runtime_db,
        human_bytes(database_size(options.runtime_db)),
    )
    return options.runtime_db
