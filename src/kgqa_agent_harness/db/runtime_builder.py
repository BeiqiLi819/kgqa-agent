from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Sequence

from .common import (
    ProgressReporter,
    atomic_publish,
    configure_build_connection,
    database_size,
    get_key_value,
    human_bytes,
    normalize_text,
    set_key_value,
)
from .schema import (
    LITERAL_ATTRIBUTE_INDEXES,
    RUNTIME_INDEXES,
    create_runtime_schema,
)

LOGGER = logging.getLogger(__name__)

NUMERIC_DATATYPES = (
    "xsd:byte",
    "xsd:decimal",
    "xsd:double",
    "xsd:float",
    "xsd:int",
    "xsd:integer",
    "xsd:long",
    "xsd:negativeInteger",
    "xsd:nonNegativeInteger",
    "xsd:nonPositiveInteger",
    "xsd:positiveInteger",
    "xsd:short",
    "xsd:unsignedByte",
    "xsd:unsignedInt",
    "xsd:unsignedLong",
    "xsd:unsignedShort",
)

DATE_DATATYPES = ("xsd:date", "xsd:dateTime", "xsd:gYear", "xsd:gYearMonth")


@dataclass(frozen=True)
class RuntimeBuildOptions:
    truth_db: Path
    output: Path
    staging_dir: Path
    resume: bool = False
    batch_rows: int = 250_000
    cache_mib: int = 16_384
    high_degree_threshold: int = 500
    materialize_cvt_literals: bool = False
    validation_mode: str = "quick"


def _partial_path(options: RuntimeBuildOptions) -> Path:
    return options.staging_dir / f"runtime_{options.output.name}.partial"


def _quoted_columns(columns: Sequence[str]) -> str:
    return ", ".join(columns)


def _copy_keyed_table(
    connection: sqlite3.Connection,
    *,
    stage: str,
    source_table: str,
    target_table: str,
    key_columns: Sequence[str],
    source_columns: Sequence[str],
    target_columns: Sequence[str],
    batch_rows: int,
) -> None:
    complete_key = f"copy:{stage}:complete"
    last_key = f"copy:{stage}:last"
    if get_key_value(connection, "build_progress", complete_key) == "1":
        LOGGER.info("[runtime.copy.%s] resume-skip", stage)
        return

    total = int(connection.execute(f"SELECT COUNT(*) FROM truth.{source_table}").fetchone()[0])
    copied = int(connection.execute(f"SELECT COUNT(*) FROM {target_table}").fetchone()[0])
    reporter = ProgressReporter(f"runtime.copy.{stage}", total, initial=copied)
    raw_last = get_key_value(connection, "build_progress", last_key)
    last_values: list[object] | None = json.loads(raw_last) if raw_last else None
    key_sql = _quoted_columns(key_columns)
    row_key_sql = f"({key_sql})" if len(key_columns) > 1 else key_columns[0]
    placeholder_sql = f"({', '.join('?' for _ in key_columns)})" if len(key_columns) > 1 else "?"

    while True:
        where = ""
        params: list[object] = []
        if last_values is not None:
            where = f"WHERE {row_key_sql} > {placeholder_sql}"
            params.extend(last_values)
        key_rows = connection.execute(
            f"SELECT {key_sql} FROM truth.{source_table} {where} "
            f"ORDER BY {key_sql} LIMIT ?",
            (*params, batch_rows),
        ).fetchall()
        if not key_rows:
            set_key_value(connection, "build_progress", complete_key, 1)
            connection.commit()
            reporter.log(total, detail="done")
            return
        upper = list(key_rows[-1])
        lower_clause = ""
        insert_params: list[object] = []
        if last_values is not None:
            lower_clause = f"{row_key_sql} > {placeholder_sql} AND "
            insert_params.extend(last_values)
        insert_params.extend(upper)
        connection.execute("BEGIN")
        try:
            connection.execute(
                f"INSERT OR IGNORE INTO {target_table}({_quoted_columns(target_columns)}) "
                f"SELECT {_quoted_columns(source_columns)} FROM truth.{source_table} "
                f"WHERE {lower_clause}{row_key_sql} <= {placeholder_sql}",
                insert_params,
            )
            set_key_value(connection, "build_progress", last_key, json.dumps(upper))
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last_values = upper
        copied += len(key_rows)
        reporter.log(min(copied, total), detail=f"db={human_bytes(database_size(Path(connection.execute('PRAGMA database_list').fetchone()[2])))}")


def _copy_edges(connection: sqlite3.Connection, batch_rows: int) -> None:
    if get_key_value(connection, "build_progress", "copy:edges:complete") == "1":
        LOGGER.info("[runtime.copy.edges] resume-skip")
        return
    max_edge = int(connection.execute("SELECT COALESCE(MAX(edge_id),0) FROM truth.triple").fetchone()[0])
    last = int(get_key_value(connection, "build_progress", "copy:edges:last") or 0)
    reporter = ProgressReporter("runtime.copy.edges", max_edge, initial=last)
    while last < max_edge:
        upper_row = connection.execute(
            """
            SELECT COALESCE(MAX(edge_id), ?) FROM (
              SELECT edge_id FROM truth.triple WHERE edge_id > ? ORDER BY edge_id LIMIT ?
            )
            """,
            (last, last, batch_rows),
        ).fetchone()
        upper = int(upper_row[0])
        if upper <= last:
            break
        connection.execute("BEGIN")
        try:
            connection.execute(
                """
                INSERT INTO edges(
                  edge_id, head, relation, tail, tail_kind, literal_datatype, literal_language
                )
                SELECT edge_id, head, relation, tail, tail_kind, literal_datatype, literal_language
                FROM truth.triple
                WHERE edge_id > ? AND edge_id <= ?
                ORDER BY edge_id
                """,
                (last, upper),
            )
            set_key_value(connection, "build_progress", "copy:edges:last", upper)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last = upper
        reporter.log(last, detail=f"db={human_bytes(database_size(Path(connection.execute('PRAGMA database_list').fetchone()[2])))}")
    set_key_value(connection, "build_progress", "copy:edges:complete", 1)
    connection.commit()


def _build_indexes(
    connection: sqlite3.Connection,
    indexes: Sequence[tuple[str, str]],
    *,
    stage_prefix: str,
) -> None:
    for position, (name, statement) in enumerate(indexes, start=1):
        key = f"index:{name}"
        if get_key_value(connection, "build_progress", key) == "complete":
            LOGGER.info("[%s] %d/%d %s resume-skip", stage_prefix, position, len(indexes), name)
            continue
        started = time.monotonic()
        LOGGER.info("[%s] %d/%d %s started", stage_prefix, position, len(indexes), name)
        connection.execute(statement)
        set_key_value(connection, "build_progress", key, "complete")
        connection.commit()
        LOGGER.info(
            "[%s] %d/%d %s done elapsed=%.1fs",
            stage_prefix,
            position,
            len(indexes),
            name,
            time.monotonic() - started,
        )


def _build_relation_lookup(connection: sqlite3.Connection, batch_rows: int) -> None:
    if get_key_value(connection, "build_progress", "relation_lookup_complete") == "1":
        LOGGER.info("[runtime.relation_lookup] resume-skip")
        return
    connection.execute("DELETE FROM relation_lookup")
    cursor = connection.execute("SELECT relation, name FROM relation_schema ORDER BY relation")
    rows: list[tuple[str, str, str, str]] = []
    processed = 0
    for relation, name in cursor:
        relation_s = str(relation)
        name_s = str(name or relation_s.rsplit(".", 1)[-1].replace("_", " "))
        rows.append((normalize_text(relation_s), relation_s, name_s, "relation_id"))
        rows.append((normalize_text(name_s), relation_s, name_s, "relation_name"))
        processed += 1
        if len(rows) >= batch_rows:
            connection.executemany(
                """
                INSERT INTO relation_lookup(lookup_norm, relation, relation_name, lookup_source)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            rows.clear()
            connection.commit()
            LOGGER.info("[runtime.relation_lookup] processed=%d", processed)
    if rows:
        connection.executemany(
            """
            INSERT INTO relation_lookup(lookup_norm, relation, relation_name, lookup_source)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
    set_key_value(connection, "build_progress", "relation_lookup_complete", 1)
    connection.commit()
    LOGGER.info("[runtime.relation_lookup] done relations=%d", processed)


def _build_stats(connection: sqlite3.Connection, high_degree_threshold: int) -> None:
    if get_key_value(connection, "build_progress", "node_stats_complete") != "1":
        LOGGER.info("[runtime.stats] node out-degree aggregation started")
        connection.execute("BEGIN")
        connection.execute("DELETE FROM node_stats")
        connection.execute(
            """
            INSERT INTO node_stats(mid, out_degree, literal_out_degree, degree)
            SELECT head, COUNT(*), SUM(CASE WHEN tail_kind='literal' THEN 1 ELSE 0 END), COUNT(*)
            FROM edges GROUP BY head
            """
        )
        connection.commit()
        LOGGER.info("[runtime.stats] node in-degree aggregation started")
        connection.execute("BEGIN")
        connection.execute(
            """
            INSERT INTO node_stats(mid, in_degree, degree)
            SELECT tail, COUNT(*), COUNT(*)
            FROM edges WHERE tail_kind='id' GROUP BY tail
            ON CONFLICT(mid) DO UPDATE SET
              in_degree=excluded.in_degree,
              degree=node_stats.out_degree + excluded.in_degree
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO node_stats(mid)
            SELECT mid FROM entity_metadata
            """
        )
        connection.execute(
            "UPDATE node_stats SET high_degree=CASE WHEN degree>=? THEN 1 ELSE 0 END",
            (high_degree_threshold,),
        )
        set_key_value(connection, "build_progress", "node_stats_complete", 1)
        connection.commit()
        LOGGER.info("[runtime.stats] node stats done")
    else:
        LOGGER.info("[runtime.stats] node stats resume-skip")

    if get_key_value(connection, "build_progress", "relation_stats_complete") != "1":
        LOGGER.info("[runtime.stats] relation aggregation started")
        connection.execute("BEGIN")
        connection.execute("DELETE FROM relation_stats")
        connection.execute(
            """
            INSERT INTO relation_stats(relation, edge_count, entity_tail_count, literal_tail_count)
            SELECT relation,
                   COUNT(*),
                   SUM(CASE WHEN tail_kind='id' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN tail_kind='literal' THEN 1 ELSE 0 END)
            FROM edges GROUP BY relation
            """
        )
        set_key_value(connection, "build_progress", "relation_stats_complete", 1)
        connection.commit()
        LOGGER.info("[runtime.stats] relation stats done")
    else:
        LOGGER.info("[runtime.stats] relation stats resume-skip")


def _sql_in(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _literal_projection(alias: str) -> str:
    numeric_types = _sql_in(NUMERIC_DATATYPES)
    date_types = _sql_in(DATE_DATATYPES)
    return f"""
      {alias}.tail,
      lower(trim(replace({alias}.tail, ',', ''))),
      CASE WHEN {alias}.literal_datatype IN ({numeric_types})
           THEN CAST(replace({alias}.tail, ',', '') AS REAL) ELSE NULL END,
      CASE WHEN {alias}.literal_datatype IN ({date_types})
           THEN CASE
             WHEN {alias}.literal_datatype='xsd:gYear' THEN {alias}.tail
             ELSE substr({alias}.tail, 1, 10)
           END
           ELSE NULL END,
      {alias}.literal_datatype,
      {alias}.literal_language
    """


def _materialize_direct_literals(connection: sqlite3.Connection, batch_rows: int) -> None:
    if get_key_value(connection, "build_progress", "literal_direct_complete") == "1":
        LOGGER.info("[runtime.literal.direct] resume-skip")
        return
    max_edge = int(connection.execute("SELECT COALESCE(MAX(edge_id),0) FROM edges").fetchone()[0])
    last = int(get_key_value(connection, "build_progress", "literal_direct_last") or 0)
    reporter = ProgressReporter("runtime.literal.direct", max_edge, initial=last)
    projection = _literal_projection("e")
    while last < max_edge:
        upper = min(last + batch_rows, max_edge)
        connection.execute("BEGIN")
        try:
            connection.execute(
                f"""
                INSERT OR IGNORE INTO literal_attributes(
                  attribute_edge_id, value_edge_id, source, attribute_relation,
                  value_relation, cvt_id, value_text, value_norm, value_num,
                  value_date, literal_datatype, literal_language, mode
                )
                SELECT e.edge_id, e.edge_id, e.head, e.relation, '', '',
                       {projection}, 'direct'
                FROM edges e
                WHERE e.edge_id > ? AND e.edge_id <= ? AND e.tail_kind='literal'
                """,
                (last, upper),
            )
            set_key_value(connection, "build_progress", "literal_direct_last", upper)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last = upper
        reporter.log(last)
    set_key_value(connection, "build_progress", "literal_direct_complete", 1)
    connection.commit()


def _materialize_cvt_literals(connection: sqlite3.Connection, batch_rows: int) -> None:
    if get_key_value(connection, "build_progress", "literal_cvt_complete") == "1":
        LOGGER.info("[runtime.literal.cvt] resume-skip")
        return
    max_edge = int(connection.execute("SELECT COALESCE(MAX(edge_id),0) FROM edges").fetchone()[0])
    last = int(get_key_value(connection, "build_progress", "literal_cvt_last") or 0)
    reporter = ProgressReporter("runtime.literal.cvt", max_edge, initial=last)
    projection = _literal_projection("value_edge")
    while last < max_edge:
        upper = min(last + batch_rows, max_edge)
        connection.execute("BEGIN")
        try:
            connection.execute(
                f"""
                INSERT OR IGNORE INTO literal_attributes(
                  attribute_edge_id, value_edge_id, source, attribute_relation,
                  value_relation, cvt_id, value_text, value_norm, value_num,
                  value_date, literal_datatype, literal_language, mode
                )
                SELECT attribute_edge.edge_id, value_edge.edge_id,
                       attribute_edge.head, attribute_edge.relation,
                       value_edge.relation, attribute_edge.tail,
                       {projection}, 'cvt'
                FROM edges attribute_edge
                JOIN entity_metadata cvt
                  ON cvt.mid=attribute_edge.tail AND cvt.is_cvt=1
                JOIN edges value_edge
                  ON value_edge.head=cvt.mid AND value_edge.tail_kind='literal'
                WHERE attribute_edge.edge_id > ? AND attribute_edge.edge_id <= ?
                  AND attribute_edge.tail_kind='id'
                """,
                (last, upper),
            )
            set_key_value(connection, "build_progress", "literal_cvt_last", upper)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last = upper
        reporter.log(last)
    set_key_value(connection, "build_progress", "literal_cvt_complete", 1)
    connection.commit()


def _source_signature(truth_db: Path) -> str:
    stat = truth_db.stat()
    return f"{truth_db.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def _initialize_runtime(
    connection: sqlite3.Connection,
    options: RuntimeBuildOptions,
) -> None:
    truth_complete = connection.execute(
        "SELECT value FROM truth.build_manifest WHERE key='build_complete'"
    ).fetchone()
    truth_integrity = connection.execute(
        "SELECT value FROM truth.build_manifest WHERE key='integrity_check'"
    ).fetchone()
    if truth_complete is None or str(truth_complete[0]) != "1":
        raise RuntimeError("Truth database is not marked complete; runtime build requires a published truth DB")
    accepted_truth_validation = {"ok", "quick_ok", "structural_ok"}
    if truth_integrity is None or str(truth_integrity[0]) not in accepted_truth_validation:
        raise RuntimeError("Truth database has no successful validation marker")
    if str(truth_integrity[0]) == "structural_ok":
        LOGGER.warning(
            "Runtime build is using a structurally validated truth DB; run a full validation separately"
        )
    signature = _source_signature(options.truth_db)
    previous = get_key_value(connection, "metadata", "source_signature")
    if previous is not None and previous != signature:
        raise RuntimeError(
            "Truth database changed since the runtime partial was created; use a new staging/output path"
        )
    cvt_setting = "1" if options.materialize_cvt_literals else "0"
    previous_cvt = get_key_value(connection, "metadata", "materialize_cvt_literals")
    if previous_cvt is not None and previous_cvt != cvt_setting:
        raise RuntimeError("Cannot change --materialize-cvt-literals while resuming an existing partial")
    set_key_value(connection, "metadata", "source_truth_db", options.truth_db.resolve())
    set_key_value(connection, "metadata", "source_signature", signature)
    set_key_value(connection, "metadata", "materialize_cvt_literals", cvt_setting)
    set_key_value(connection, "metadata", "source_truth_validation", str(truth_integrity[0]))
    set_key_value(connection, "metadata", "validation_mode", options.validation_mode)
    set_key_value(connection, "metadata", "schema_version", 1)
    connection.commit()


def _run_structural_validation(connection: sqlite3.Connection) -> None:
    expected_indexes = {
        name for name, _ in (*RUNTIME_INDEXES, *LITERAL_ATTRIBUTE_INDEXES)
    }
    actual_indexes = {
        str(row[0])
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")
    }
    missing_indexes = sorted(expected_indexes - actual_indexes)
    if missing_indexes:
        raise RuntimeError(f"Runtime structural validation missing indexes: {missing_indexes}")
    probes = (
        "SELECT edge_id FROM edges ORDER BY edge_id LIMIT 1",
        "SELECT edge_id FROM edges ORDER BY edge_id DESC LIMIT 1",
        "SELECT 1 FROM edges INDEXED BY idx_edges_head_relation LIMIT 1",
        "SELECT 1 FROM edges INDEXED BY idx_edges_tail_relation LIMIT 1",
        "SELECT 1 FROM entity_alias INDEXED BY idx_entity_alias_norm LIMIT 1",
        "SELECT 1 FROM entity_type INDEXED BY idx_entity_type_type LIMIT 1",
        "SELECT 1 FROM literal_attributes INDEXED BY idx_literal_source_path LIMIT 1",
    )
    for query in probes:
        connection.execute(query).fetchone()


def _validate_and_record(
    connection: sqlite3.Connection,
    partial_path: Path,
    validation_mode: str,
) -> None:
    if validation_mode not in {"full", "quick", "structural"}:
        raise ValueError(f"Unsupported validation mode: {validation_mode}")
    if get_key_value(connection, "build_progress", "analyze_complete") != "1":
        LOGGER.info("[runtime.validate] bounded ANALYZE started")
        connection.execute("PRAGMA analysis_limit=1000")
        connection.execute("ANALYZE main")
        set_key_value(connection, "build_progress", "analyze_complete", 1)
        connection.commit()
    LOGGER.info("[runtime.validate] structural checks started")
    _run_structural_validation(connection)
    if validation_mode == "full":
        LOGGER.info("[runtime.validate] PRAGMA integrity_check started")
        rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
        validation_status = "ok"
    elif validation_mode == "quick":
        LOGGER.info("[runtime.validate] PRAGMA quick_check(10) started")
        rows = [str(row[0]) for row in connection.execute("PRAGMA quick_check(10)")]
        validation_status = "quick_ok"
    else:
        LOGGER.warning(
            "[runtime.validate] full SQLite scan skipped; run validate-index separately before archival"
        )
        rows = ["ok"]
        validation_status = "structural_ok"
    if rows != ["ok"]:
        raise RuntimeError(
            f"Runtime database {validation_mode} validation failed: {rows[:10]}"
        )
    source_edge_count_row = connection.execute(
        "SELECT value FROM truth.build_manifest WHERE key='edge_count'"
    ).fetchone()
    source_edge_count = int(source_edge_count_row[0]) if source_edge_count_row else 0
    source_max_edge = int(
        connection.execute("SELECT COALESCE(MAX(edge_id),0) FROM truth.triple").fetchone()[0]
    )
    runtime_max_edge = int(
        connection.execute("SELECT COALESCE(MAX(edge_id),0) FROM edges").fetchone()[0]
    )
    if source_max_edge != runtime_max_edge:
        raise RuntimeError(
            f"Runtime edge copy mismatch: truth_max={source_max_edge} runtime_max={runtime_max_edge}"
        )
    counts: dict[str, object] = {
        "edge_count": source_edge_count,
        "relation_count": int(connection.execute("SELECT COUNT(*) FROM relation_schema").fetchone()[0]),
        "entity_count": "deferred",
        "literal_attribute_count": "deferred",
    }
    for key, value in counts.items():
        set_key_value(connection, "metadata", key, value)
    set_key_value(connection, "metadata", "integrity_check", validation_status)
    set_key_value(connection, "metadata", "validation_mode", validation_mode)
    set_key_value(connection, "metadata", "database_size_bytes", database_size(partial_path))
    set_key_value(connection, "metadata", "build_complete", 1)
    set_key_value(connection, "metadata", "completed_at", datetime.now(timezone.utc).isoformat())
    connection.commit()
    LOGGER.info("[runtime.validate] complete counts=%s", counts)


def build_runtime_index(options: RuntimeBuildOptions) -> Path:
    if not options.truth_db.exists():
        raise FileNotFoundError(options.truth_db)
    if options.output.exists():
        if options.resume:
            LOGGER.info("Runtime index already published; resume returns %s", options.output)
            return options.output
        raise FileExistsError(f"Refusing to overwrite existing database: {options.output}")
    options.staging_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = options.staging_dir / "sqlite_tmp"
    partial_path = _partial_path(options)
    if partial_path.exists() and not options.resume:
        raise FileExistsError(
            f"Partial runtime database already exists at {partial_path}; use --resume or a new staging path"
        )
    LOGGER.info(
        "Runtime build source=%s output=%s partial=%s cvt_literals=%s",
        options.truth_db,
        options.output,
        partial_path,
        options.materialize_cvt_literals,
    )
    connection = sqlite3.connect(
        f"file:{partial_path.resolve()}?mode=rwc",
        uri=True,
        timeout=120.0,
    )
    try:
        configure_build_connection(connection, cache_mib=options.cache_mib, temp_dir=temp_dir)
        create_runtime_schema(connection)
        truth_uri = f"file:{options.truth_db.resolve()}?mode=ro&immutable=1"
        connection.execute("ATTACH DATABASE ? AS truth", (truth_uri,))
        _initialize_runtime(connection, options)

        _copy_edges(connection, options.batch_rows)
        _copy_keyed_table(
            connection,
            stage="entity_metadata",
            source_table="entity",
            target_table="entity_metadata",
            key_columns=("mid",),
            source_columns=("mid", "name", "name_language", "is_cvt", "cvt_source", "cvt_confidence"),
            target_columns=("mid", "name", "name_language", "is_cvt", "cvt_source", "cvt_confidence"),
            batch_rows=options.batch_rows,
        )
        _copy_keyed_table(
            connection,
            stage="entity_alias",
            source_table="entity_alias",
            target_table="entity_alias",
            key_columns=("mid", "alias", "language", "source"),
            source_columns=("mid", "alias", "alias_norm", "language", "source"),
            target_columns=("mid", "alias", "alias_norm", "language", "source"),
            batch_rows=options.batch_rows,
        )
        _copy_keyed_table(
            connection,
            stage="entity_type",
            source_table="entity_type",
            target_table="entity_type",
            key_columns=("mid", "type_id"),
            source_columns=("mid", "type_id"),
            target_columns=("mid", "type_id"),
            batch_rows=options.batch_rows,
        )
        _copy_keyed_table(
            connection,
            stage="type_schema",
            source_table="type_schema",
            target_table="type_schema",
            key_columns=("type_id",),
            source_columns=("type_id", "name", "name_norm", "is_mediator"),
            target_columns=("type_id", "name", "name_norm", "is_mediator"),
            batch_rows=options.batch_rows,
        )
        _copy_keyed_table(
            connection,
            stage="relation_schema",
            source_table="relation_schema",
            target_table="relation_schema",
            key_columns=("relation",),
            source_columns=(
                "relation", "name", "name_norm", "schema_type", "expected_type",
                "reverse_relation", "master_relation", "is_unique",
            ),
            target_columns=(
                "relation", "name", "name_norm", "schema_type", "expected_type",
                "reverse_relation", "master_relation", "is_unique",
            ),
            batch_rows=options.batch_rows,
        )
        _build_relation_lookup(connection, options.batch_rows)
        _build_indexes(connection, RUNTIME_INDEXES, stage_prefix="runtime.index")
        _build_stats(connection, options.high_degree_threshold)
        _materialize_direct_literals(connection, options.batch_rows)
        if options.materialize_cvt_literals:
            _materialize_cvt_literals(connection, options.batch_rows)
        _build_indexes(
            connection,
            LITERAL_ATTRIBUTE_INDEXES,
            stage_prefix="runtime.literal.index",
        )
        _validate_and_record(connection, partial_path, options.validation_mode)
        connection.execute("DETACH DATABASE truth")
    finally:
        connection.close()

    atomic_publish(partial_path, options.output)
    LOGGER.info("Runtime index published path=%s size=%s", options.output, human_bytes(database_size(options.output)))
    return options.output
