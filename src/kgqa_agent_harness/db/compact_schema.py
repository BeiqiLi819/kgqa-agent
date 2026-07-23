from __future__ import annotations

import sqlite3


COMPACT_TRUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS node (
    node_id INTEGER PRIMARY KEY,
    node_key TEXT NOT NULL UNIQUE,
    node_kind INTEGER NOT NULL CHECK (node_kind IN (0, 1))
);

CREATE TABLE IF NOT EXISTS entity_label (
    node_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    name_norm TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT ''
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_alias (
    node_id INTEGER NOT NULL,
    alias TEXT NOT NULL,
    alias_norm TEXT NOT NULL,
    PRIMARY KEY (node_id, alias)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS type_schema (
    type_id INTEGER PRIMARY KEY,
    type_key TEXT NOT NULL UNIQUE,
    name TEXT,
    name_norm TEXT,
    is_mediator INTEGER NOT NULL DEFAULT 0 CHECK (is_mediator IN (0, 1))
);

CREATE TABLE IF NOT EXISTS mediator_profile (
    node_id INTEGER PRIMARY KEY,
    marker INTEGER NOT NULL CHECK (marker IN (0, 1))
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS relation_schema (
    relation_id INTEGER PRIMARY KEY,
    relation TEXT NOT NULL UNIQUE,
    name TEXT,
    name_norm TEXT,
    schema_type_key TEXT,
    expected_type_key TEXT,
    reverse_relation TEXT,
    master_relation TEXT,
    is_unique INTEGER CHECK (is_unique IN (0, 1))
);

CREATE TABLE IF NOT EXISTS schema_label_staging (
    resource_key TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_norm TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT ''
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_type (
    node_id INTEGER NOT NULL,
    type_id INTEGER NOT NULL,
    PRIMARY KEY (node_id, type_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS type_parent (
    child_type_id INTEGER NOT NULL,
    parent_type_id INTEGER NOT NULL,
    source_mask INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (child_type_id, parent_type_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_edge (
    edge_id INTEGER PRIMARY KEY,
    head_id INTEGER NOT NULL,
    relation_id INTEGER NOT NULL,
    tail_id INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS literal_edge (
    edge_id INTEGER PRIMARY KEY,
    head_id INTEGER NOT NULL,
    relation_id INTEGER NOT NULL,
    value_text TEXT NOT NULL,
    value_norm TEXT NOT NULL,
    value_num REAL,
    value_date TEXT,
    datatype TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS cvt_node (
    node_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    confidence REAL NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS relation_stats (
    relation_id INTEGER PRIMARY KEY,
    entity_edge_count INTEGER NOT NULL DEFAULT 0,
    literal_edge_count INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS source_shard (
    path TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    metadata_rows INTEGER NOT NULL DEFAULT 0,
    entity_edge_rows INTEGER NOT NULL DEFAULT 0,
    literal_edge_rows INTEGER NOT NULL DEFAULT 0,
    dropped_rows INTEGER NOT NULL DEFAULT 0,
    committed_at TEXT
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS build_progress (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS build_manifest (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TEMP TABLE IF NOT EXISTS batch_node_key (
    node_key TEXT PRIMARY KEY,
    node_kind INTEGER NOT NULL
) WITHOUT ROWID;
"""


COMPACT_TRUTH_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_entity_edge_head",
        "CREATE INDEX IF NOT EXISTS idx_entity_edge_head "
        "ON entity_edge(head_id, relation_id, tail_id)",
    ),
    (
        "idx_entity_edge_tail",
        "CREATE INDEX IF NOT EXISTS idx_entity_edge_tail "
        "ON entity_edge(tail_id, relation_id, head_id)",
    ),
    (
        "idx_literal_edge_head",
        "CREATE INDEX IF NOT EXISTS idx_literal_edge_head "
        "ON literal_edge(head_id, relation_id)",
    ),
    (
        "idx_alias_norm",
        "CREATE INDEX IF NOT EXISTS idx_alias_norm ON entity_alias(alias_norm, node_id)",
    ),
    (
        "idx_label_norm",
        "CREATE INDEX IF NOT EXISTS idx_label_norm ON entity_label(name_norm, node_id)",
    ),
    (
        "idx_entity_type_type",
        "CREATE INDEX IF NOT EXISTS idx_entity_type_type ON entity_type(type_id, node_id)",
    ),
)


COMPACT_RUNTIME_SCHEMA = """
CREATE TABLE IF NOT EXISTS relation_lookup (
    lookup_norm TEXT NOT NULL,
    relation_id INTEGER NOT NULL,
    relation_name TEXT NOT NULL,
    lookup_source INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS relation_stats (
    relation_id INTEGER PRIMARY KEY,
    entity_edge_count INTEGER NOT NULL,
    literal_edge_count INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS cvt_literal (
    attribute_edge_id INTEGER NOT NULL,
    value_edge_id INTEGER NOT NULL,
    source_id INTEGER NOT NULL,
    attribute_relation_id INTEGER NOT NULL,
    cvt_id INTEGER NOT NULL,
    value_relation_id INTEGER NOT NULL,
    value_norm TEXT NOT NULL,
    value_num REAL,
    value_date TEXT,
    PRIMARY KEY (attribute_edge_id, value_edge_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS direct_literal_value (
    edge_id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL,
    relation_id INTEGER NOT NULL,
    value_num REAL,
    value_date TEXT,
    CHECK (value_num IS NOT NULL OR value_date IS NOT NULL)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS build_progress (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
"""


COMPACT_RUNTIME_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_relation_lookup_norm",
        "CREATE INDEX IF NOT EXISTS idx_relation_lookup_norm "
        "ON relation_lookup(lookup_norm, relation_id)",
    ),
    (
        "idx_cvt_literal_source_path",
        "CREATE INDEX IF NOT EXISTS idx_cvt_literal_source_path "
        "ON cvt_literal(source_id, attribute_relation_id, value_relation_id)",
    ),
    (
        "idx_direct_literal_relation_num",
        "CREATE INDEX IF NOT EXISTS idx_direct_literal_relation_num "
        "ON direct_literal_value(relation_id, value_num, source_id) "
        "WHERE value_num IS NOT NULL",
    ),
    (
        "idx_direct_literal_relation_date",
        "CREATE INDEX IF NOT EXISTS idx_direct_literal_relation_date "
        "ON direct_literal_value(relation_id, value_date, source_id) "
        "WHERE value_date IS NOT NULL",
    ),
    (
        "idx_cvt_literal_relation_num",
        "CREATE INDEX IF NOT EXISTS idx_cvt_literal_relation_num "
        "ON cvt_literal(attribute_relation_id, value_relation_id, value_num, source_id) "
        "WHERE value_num IS NOT NULL",
    ),
    (
        "idx_cvt_literal_relation_date",
        "CREATE INDEX IF NOT EXISTS idx_cvt_literal_relation_date "
        "ON cvt_literal(attribute_relation_id, value_relation_id, value_date, source_id) "
        "WHERE value_date IS NOT NULL",
    ),
)


def create_compact_truth_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(COMPACT_TRUTH_SCHEMA)


def create_compact_runtime_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(COMPACT_RUNTIME_SCHEMA)
