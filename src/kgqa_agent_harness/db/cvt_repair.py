from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
import time

from .common import (
    configure_build_connection,
    database_size,
    get_key_value,
    human_bytes,
    set_key_value,
    write_json,
)


LOGGER = logging.getLogger(__name__)


REPAIR_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidate (
    node_id INTEGER PRIMARY KEY
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS type_stats (
    type_id INTEGER PRIMARY KEY,
    total_members INTEGER NOT NULL DEFAULT 0,
    candidate_members INTEGER NOT NULL DEFAULT 0,
    candidate_ratio REAL NOT NULL DEFAULT 0.0,
    is_mediator INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS selected_cvt (
    node_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    confidence REAL NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS original_mediator_type (
    type_id INTEGER PRIMARY KEY
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS mediator_profile_node (
    node_id INTEGER PRIMARY KEY
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS explicit_mediator_type (
    type_id INTEGER PRIMARY KEY,
    mapping_source TEXT NOT NULL,
    confidence REAL NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS progress (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
"""


@dataclass(frozen=True)
class CVTRepairOptions:
    truth_db: Path
    staging_dir: Path
    resume: bool = False
    apply: bool = False
    batch_nodes: int = 1_000_000
    cache_mib: int = 8_192
    min_type_members: int = 5
    min_candidate_ratio: float = 0.95
    report: Path | None = None


def _work_path(options: CVTRepairOptions) -> Path:
    return options.staging_dir / f"cvt_repair_{options.truth_db.name}.sqlite"


def _truth_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def _truth_manifest(path: Path) -> dict[str, str]:
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        return {
            str(key): str(value)
            for key, value in connection.execute("SELECT key, value FROM build_manifest")
        }
    finally:
        connection.close()


def _initialize(
    connection: sqlite3.Connection,
    options: CVTRepairOptions,
) -> tuple[int, str]:
    manifest = {
        str(key): str(value)
        for key, value in connection.execute("SELECT key, value FROM truth.build_manifest")
    }
    if manifest.get("build_complete") != "1":
        raise RuntimeError("CVT repair requires a completed compact truth database")
    if manifest.get("schema_version") != "2":
        raise RuntimeError("CVT repair requires compact truth schema_version=2")
    signature = _truth_signature(options.truth_db)
    previous = get_key_value(connection, "metadata", "truth_signature")
    if previous is not None and previous != signature:
        raise RuntimeError(
            "Truth database changed since CVT analysis started; use a new staging directory"
        )
    settings = {
        "truth_db": options.truth_db.resolve(),
        "truth_signature": signature,
        "min_type_members": options.min_type_members,
        "min_candidate_ratio": options.min_candidate_ratio,
        "batch_nodes": options.batch_nodes,
        "repair_algorithm_version": 2,
    }
    for key, value in settings.items():
        existing = get_key_value(connection, "metadata", key)
        if existing is not None and existing != str(value):
            raise RuntimeError(f"Cannot change {key} while resuming CVT analysis")
        set_key_value(connection, "metadata", key, value)
    max_node_id = int(connection.execute("SELECT COALESCE(MAX(node_id), 0) FROM truth.node").fetchone()[0])
    connection.execute(
        "INSERT OR IGNORE INTO original_mediator_type(type_id) "
        "SELECT type_id FROM truth.type_schema WHERE is_mediator=1"
    )
    connection.commit()
    return max_node_id, signature


def _build_candidates(
    connection: sqlite3.Connection,
    *,
    max_node_id: int,
    batch_nodes: int,
) -> None:
    last = int(get_key_value(connection, "progress", "candidate_last_node_id") or 0)
    if get_key_value(connection, "progress", "candidate_complete") == "1":
        LOGGER.info("[cvt.candidate] resume-skip")
        return
    started_all = time.monotonic()
    while last < max_node_id:
        upper = min(last + batch_nodes, max_node_id)
        started = time.monotonic()
        connection.execute("BEGIN")
        try:
            connection.execute(
                """
                INSERT OR IGNORE INTO candidate(node_id)
                SELECT n.node_id
                FROM truth.node n
                WHERE n.node_id>? AND n.node_id<=?
                  AND n.node_kind=0
                  AND NOT EXISTS (
                    SELECT 1 FROM truth.entity_label label
                    WHERE label.node_id=n.node_id
                  )
                  AND NOT EXISTS (
                    SELECT 1 FROM truth.entity_alias alias
                    WHERE alias.node_id=n.node_id
                  )
                  AND EXISTS (
                    SELECT 1 FROM truth.entity_edge incoming
                    WHERE incoming.tail_id=n.node_id
                  )
                  AND (
                    EXISTS (
                      SELECT 1 FROM truth.entity_edge outgoing
                      WHERE outgoing.head_id=n.node_id
                    )
                    OR EXISTS (
                      SELECT 1 FROM truth.literal_edge value_edge
                      WHERE value_edge.head_id=n.node_id
                    )
                  )
                """,
                (last, upper),
            )
            inserted = int(connection.execute("SELECT changes()").fetchone()[0])
            set_key_value(connection, "progress", "candidate_last_node_id", upper)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        last = upper
        LOGGER.info(
            "[cvt.candidate] node_id=%d/%d inserted=%d work_db=%s elapsed=%.1fs total_elapsed=%.1fs",
            last,
            max_node_id,
            inserted,
            human_bytes(database_size(Path(connection.execute("PRAGMA database_list").fetchone()[2]))),
            time.monotonic() - started,
            time.monotonic() - started_all,
        )
    set_key_value(connection, "progress", "candidate_complete", 1)
    connection.commit()


def _build_type_stats(
    connection: sqlite3.Connection,
    *,
    min_type_members: int,
    min_candidate_ratio: float,
) -> None:
    if get_key_value(connection, "progress", "type_stats_complete") == "1":
        LOGGER.info("[cvt.types] resume-skip")
        return
    LOGGER.info("[cvt.types] counting exact type membership")
    started = time.monotonic()
    connection.execute("BEGIN")
    connection.execute("DELETE FROM type_stats")
    connection.execute(
        """
        INSERT INTO type_stats(type_id, total_members)
        SELECT type_id, COUNT(*)
        FROM truth.entity_type INDEXED BY idx_entity_type_type
        GROUP BY type_id
        """
    )
    connection.commit()
    LOGGER.info("[cvt.types] total membership done elapsed=%.1fs", time.monotonic() - started)

    LOGGER.info("[cvt.types] counting bridge candidates by type")
    started = time.monotonic()
    connection.execute("BEGIN")
    connection.execute(
        """
        INSERT INTO type_stats(type_id, total_members, candidate_members)
        SELECT et.type_id, 0, COUNT(*)
        FROM candidate candidate_node
        JOIN truth.entity_type et ON et.node_id=candidate_node.node_id
        GROUP BY et.type_id
        ON CONFLICT(type_id) DO UPDATE SET
          candidate_members=excluded.candidate_members
        """
    )
    connection.execute(
        """
        UPDATE type_stats
        SET candidate_ratio=CASE
              WHEN total_members>0 THEN CAST(candidate_members AS REAL)/total_members
              ELSE 0.0
            END,
            is_mediator=CASE
              WHEN total_members>=?
               AND CAST(candidate_members AS REAL)/total_members>=?
              THEN 1 ELSE 0 END
        """,
        (min_type_members, min_candidate_ratio),
    )
    set_key_value(connection, "progress", "type_stats_complete", 1)
    connection.commit()
    LOGGER.info("[cvt.types] candidate membership done elapsed=%.1fs", time.monotonic() - started)


def _build_explicit_mediator_types(connection: sqlite3.Connection) -> None:
    if get_key_value(connection, "progress", "explicit_types_complete") == "1":
        LOGGER.info("[cvt.explicit] resume-skip")
        return
    LOGGER.info("[cvt.explicit] mapping mediator profiles to schema types")
    started = time.monotonic()
    connection.execute("BEGIN")
    connection.execute("DELETE FROM mediator_profile_node")
    connection.execute("DELETE FROM explicit_mediator_type")

    has_profile_table = connection.execute(
        "SELECT 1 FROM truth.sqlite_master WHERE type='table' AND name='mediator_profile'"
    ).fetchone()
    if has_profile_table is not None:
        connection.execute(
            """
            INSERT OR IGNORE INTO mediator_profile_node(node_id)
            SELECT node_id FROM truth.mediator_profile WHERE marker=1
            """
        )

    # Compatibility with compact truth databases built before mediator_profile
    # was introduced. Their profile MIDs were stored as flagged type keys.
    connection.execute(
        """
        INSERT OR IGNORE INTO mediator_profile_node(node_id)
        SELECT node.node_id
        FROM original_mediator_type original
        JOIN truth.type_schema profile ON profile.type_id=original.type_id
        JOIN truth.node node ON node.node_key=profile.type_key
        WHERE profile.type_key LIKE 'm.%' OR profile.type_key LIKE 'g.%'
        """
    )

    # A genuine schema key carrying the hint is already an exact mapping.
    connection.execute(
        """
        INSERT OR IGNORE INTO explicit_mediator_type(type_id, mapping_source, confidence)
        SELECT original.type_id, 'direct_schema_hint', 1.0
        FROM original_mediator_type original
        JOIN truth.type_schema schema_type ON schema_type.type_id=original.type_id
        WHERE schema_type.type_key NOT LIKE 'm.%'
          AND schema_type.type_key NOT LIKE 'g.%'
        """
    )

    # Type-profile resources and executable schema types share their English
    # display name in the Freebase dump. Accept only globally unique names;
    # ambiguous labels such as "artist" are deliberately left to structural
    # inference rather than guessed.
    connection.execute(
        """
        WITH profile_names AS (
          SELECT DISTINCT label.name_norm
          FROM mediator_profile_node profile
          JOIN truth.entity_label label ON label.node_id=profile.node_id
          WHERE label.name_norm<>''
        ),
        unique_schema_match AS (
          SELECT profile_names.name_norm, MIN(schema_type.type_id) AS type_id
          FROM profile_names
          JOIN truth.type_schema schema_type
            ON schema_type.name_norm=profile_names.name_norm
          WHERE schema_type.type_key NOT LIKE 'm.%'
            AND schema_type.type_key NOT LIKE 'g.%'
          GROUP BY profile_names.name_norm
          HAVING COUNT(*)=1
        )
        INSERT OR IGNORE INTO explicit_mediator_type(type_id, mapping_source, confidence)
        SELECT type_id, 'unique_profile_name', 1.0 FROM unique_schema_match
        """
    )
    connection.execute(
        """
        UPDATE type_stats SET is_mediator=1
        WHERE type_id IN (SELECT type_id FROM explicit_mediator_type)
        """
    )
    set_key_value(connection, "progress", "explicit_types_complete", 1)
    connection.execute("DELETE FROM progress WHERE key='selection_complete'")
    connection.commit()
    profile_count = int(connection.execute("SELECT COUNT(*) FROM mediator_profile_node").fetchone()[0])
    type_count = int(connection.execute("SELECT COUNT(*) FROM explicit_mediator_type").fetchone()[0])
    LOGGER.info(
        "[cvt.explicit] complete profiles=%d mapped_types=%d elapsed=%.1fs",
        profile_count,
        type_count,
        time.monotonic() - started,
    )


def _select_cvt_nodes(connection: sqlite3.Connection) -> None:
    if get_key_value(connection, "progress", "selection_complete") == "1":
        LOGGER.info("[cvt.select] resume-skip")
        return
    LOGGER.info("[cvt.select] selecting nodes owned by explicit and inferred mediator types")
    started = time.monotonic()
    connection.execute("BEGIN")
    connection.execute("DELETE FROM selected_cvt")
    connection.execute(
        """
        INSERT OR IGNORE INTO selected_cvt(node_id, source, confidence)
        SELECT candidate_node.node_id, 'explicit_profile', MAX(explicit.confidence)
        FROM candidate candidate_node
        JOIN truth.entity_type et ON et.node_id=candidate_node.node_id
        JOIN explicit_mediator_type explicit ON explicit.type_id=et.type_id
        GROUP BY candidate_node.node_id
        """
    )
    explicit_count = int(connection.execute("SELECT changes()").fetchone()[0])
    connection.execute(
        """
        INSERT OR IGNORE INTO selected_cvt(node_id, source, confidence)
        SELECT candidate_node.node_id, 'inferred_type', MAX(stats.candidate_ratio)
        FROM candidate candidate_node
        JOIN truth.entity_type et ON et.node_id=candidate_node.node_id
        JOIN type_stats stats ON stats.type_id=et.type_id AND stats.is_mediator=1
        GROUP BY candidate_node.node_id
        """
    )
    inferred_count = int(connection.execute("SELECT changes()").fetchone()[0])
    connection.execute(
        """
        INSERT OR IGNORE INTO selected_cvt(node_id, source, confidence)
        SELECT candidate_node.node_id, 'structural_untyped', 0.6
        FROM candidate candidate_node
        WHERE NOT EXISTS (
          SELECT 1 FROM truth.entity_type et WHERE et.node_id=candidate_node.node_id
        )
        """
    )
    untyped_count = int(connection.execute("SELECT changes()").fetchone()[0])
    set_key_value(connection, "progress", "selection_complete", 1)
    connection.commit()
    LOGGER.info(
        "[cvt.select] complete explicit_profile=%d inferred_type=%d structural_untyped=%d elapsed=%.1fs",
        explicit_count,
        inferred_count,
        untyped_count,
        time.monotonic() - started,
    )


def _report(connection: sqlite3.Connection, options: CVTRepairOptions) -> dict[str, object]:
    candidate_count = int(connection.execute("SELECT COUNT(*) FROM candidate").fetchone()[0])
    selected_count = int(connection.execute("SELECT COUNT(*) FROM selected_cvt").fetchone()[0])
    explicit_mediator_type_count = int(
        connection.execute("SELECT COUNT(*) FROM explicit_mediator_type").fetchone()[0]
    )
    structural_mediator_type_count = int(
        connection.execute(
            """
            SELECT COUNT(*) FROM type_stats
            WHERE total_members>=? AND candidate_ratio>=?
            """,
            (options.min_type_members, options.min_candidate_ratio),
        ).fetchone()[0]
    )
    explicit_structural_overlap_count = int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM explicit_mediator_type explicit
            JOIN type_stats stats USING(type_id)
            WHERE stats.total_members>=? AND stats.candidate_ratio>=?
            """,
            (options.min_type_members, options.min_candidate_ratio),
        ).fetchone()[0]
    )
    mediator_type_count = int(
        connection.execute(
            """
            SELECT COUNT(*) FROM (
              SELECT type_id FROM type_stats WHERE is_mediator=1
              UNION
              SELECT type_id FROM explicit_mediator_type
            )
            """
        ).fetchone()[0]
    )
    mediator_profile_count = int(
        connection.execute("SELECT COUNT(*) FROM mediator_profile_node").fetchone()[0]
    )
    selected_by_source = {
        str(source): int(count)
        for source, count in connection.execute(
            "SELECT source, COUNT(*) FROM selected_cvt GROUP BY source"
        )
    }
    top_types = [
        {
            "type_id": int(type_id),
            "type_key": str(type_key),
            "total_members": int(total_members),
            "candidate_members": int(candidate_members),
            "candidate_ratio": float(candidate_ratio),
            "selection_source": str(selection_source),
        }
        for type_id, type_key, total_members, candidate_members, candidate_ratio, selection_source
        in connection.execute(
            """
            SELECT stats.type_id, schema.type_key, stats.total_members,
                   stats.candidate_members, stats.candidate_ratio,
                   CASE WHEN explicit.type_id IS NOT NULL
                        THEN explicit.mapping_source ELSE 'structural_inference' END
            FROM type_stats stats
            JOIN truth.type_schema schema USING(type_id)
            LEFT JOIN explicit_mediator_type explicit USING(type_id)
            WHERE stats.is_mediator=1
            ORDER BY stats.total_members DESC
            LIMIT 100
            """
        )
    ]
    report: dict[str, object] = {
        "truth_db": str(options.truth_db.resolve()),
        "work_db": str(_work_path(options).resolve()),
        "applied": options.apply,
        "thresholds": {
            "min_type_members": options.min_type_members,
            "min_candidate_ratio": options.min_candidate_ratio,
        },
        "candidate_count": candidate_count,
        "selected_cvt_count": selected_count,
        "selected_by_source": selected_by_source,
        "mediator_type_count": mediator_type_count,
        "explicit_mediator_type_count": explicit_mediator_type_count,
        "structural_mediator_type_count": structural_mediator_type_count,
        "explicit_structural_overlap_count": explicit_structural_overlap_count,
        "mediator_profile_count": mediator_profile_count,
        "top_mediator_types": top_types,
    }
    return report


def _apply_repair(
    options: CVTRepairOptions,
    *,
    work_path: Path,
    expected_signature: str,
    report: dict[str, object],
) -> None:
    if _truth_signature(options.truth_db) != expected_signature:
        raise RuntimeError("Truth database changed before CVT repair could be applied")
    connection = sqlite3.connect(
        f"file:{options.truth_db.resolve()}?mode=rw",
        uri=True,
        timeout=120.0,
    )
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute(f"PRAGMA cache_size={-max(options.cache_mib, 1) * 1024}")
        repair_uri = f"file:{work_path.resolve()}?mode=ro&immutable=1"
        connection.execute("ATTACH DATABASE ? AS repair", (repair_uri,))
        LOGGER.info("[cvt.apply] replacing CVT metadata in one transaction")
        started = time.monotonic()
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS mediator_profile (
                    node_id INTEGER PRIMARY KEY,
                    marker INTEGER NOT NULL CHECK (marker IN (0, 1))
                ) WITHOUT ROWID
                """
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO mediator_profile(node_id, marker)
                SELECT node_id, 1 FROM repair.mediator_profile_node
                """
            )
            connection.execute("DELETE FROM cvt_node")
            connection.execute("UPDATE type_schema SET is_mediator=0")
            connection.execute(
                """
                UPDATE type_schema SET is_mediator=1
                WHERE type_id IN (
                  SELECT type_id FROM repair.type_stats WHERE is_mediator=1
                  UNION
                  SELECT type_id FROM repair.explicit_mediator_type
                )
                """
            )
            connection.execute(
                """
                INSERT INTO cvt_node(node_id, source, confidence)
                SELECT node_id, source, confidence FROM repair.selected_cvt
                """
            )
            manifest = {
                "cvt_repair_complete": 1,
                "cvt_repair_completed_at": datetime.now(timezone.utc).isoformat(),
                "cvt_node_count": report["selected_cvt_count"],
                "mediator_type_count": report["mediator_type_count"],
                "explicit_mediator_type_count": report["explicit_mediator_type_count"],
                "structural_mediator_type_count": report["structural_mediator_type_count"],
                "explicit_structural_overlap_count": report["explicit_structural_overlap_count"],
                "mediator_profile_count": report["mediator_profile_count"],
                "cvt_min_type_members": options.min_type_members,
                "cvt_min_candidate_ratio": options.min_candidate_ratio,
            }
            for key, value in manifest.items():
                connection.execute(
                    """
                    INSERT INTO build_manifest(key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value
                    """,
                    (key, str(value)),
                )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        connection.execute("DETACH DATABASE repair")
        LOGGER.info("[cvt.apply] complete elapsed=%.1fs", time.monotonic() - started)
    finally:
        connection.close()


def repair_cvt_metadata(options: CVTRepairOptions) -> dict[str, object]:
    if not options.truth_db.exists():
        raise FileNotFoundError(options.truth_db)
    if options.batch_nodes <= 0:
        raise ValueError("batch_nodes must be positive")
    if options.min_type_members <= 0:
        raise ValueError("min_type_members must be positive")
    if not 0.0 < options.min_candidate_ratio <= 1.0:
        raise ValueError("min_candidate_ratio must be in (0, 1]")

    manifest = _truth_manifest(options.truth_db)
    if manifest.get("cvt_repair_complete") == "1":
        return {
            "truth_db": str(options.truth_db.resolve()),
            "applied": True,
            "already_complete": True,
            "selected_cvt_count": int(manifest.get("cvt_node_count", 0)),
            "mediator_type_count": int(manifest.get("mediator_type_count", 0)),
        }

    options.staging_dir.mkdir(parents=True, exist_ok=True)
    work_path = _work_path(options)
    if work_path.exists() and not options.resume:
        raise FileExistsError(f"CVT repair work database exists at {work_path}; use --resume")
    connection = sqlite3.connect(
        f"file:{work_path.resolve()}?mode=rwc",
        uri=True,
        timeout=120.0,
    )
    try:
        configure_build_connection(
            connection,
            cache_mib=options.cache_mib,
            temp_dir=options.staging_dir / "sqlite_tmp",
        )
        connection.executescript(REPAIR_SCHEMA)
        truth_uri = f"file:{options.truth_db.resolve()}?mode=ro&immutable=1"
        connection.execute("ATTACH DATABASE ? AS truth", (truth_uri,))
        max_node_id, signature = _initialize(connection, options)
        _build_candidates(
            connection,
            max_node_id=max_node_id,
            batch_nodes=options.batch_nodes,
        )
        _build_type_stats(
            connection,
            min_type_members=options.min_type_members,
            min_candidate_ratio=options.min_candidate_ratio,
        )
        _build_explicit_mediator_types(connection)
        _select_cvt_nodes(connection)
        report = _report(connection, options)
        report_path = options.report or options.staging_dir / "cvt_repair_report.json"
        write_json(report_path, report)
        report["report"] = str(report_path.resolve())
        connection.execute("DETACH DATABASE truth")
    finally:
        connection.close()

    if options.apply:
        _apply_repair(
            options,
            work_path=work_path,
            expected_signature=signature,
            report=report,
        )
        report["applied"] = True
    return report
