from __future__ import annotations

import sqlite3


TRUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS entity (
    mid TEXT PRIMARY KEY,
    name TEXT,
    name_language TEXT NOT NULL DEFAULT '',
    is_cvt INTEGER NOT NULL DEFAULT 0 CHECK (is_cvt IN (0, 1)),
    cvt_source TEXT NOT NULL DEFAULT '',
    cvt_confidence REAL NOT NULL DEFAULT 0.0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_alias (
    mid TEXT NOT NULL,
    alias TEXT NOT NULL,
    alias_norm TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    PRIMARY KEY (mid, alias, language, source)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_type (
    mid TEXT NOT NULL,
    type_id TEXT NOT NULL,
    PRIMARY KEY (mid, type_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS type_schema (
    type_id TEXT PRIMARY KEY,
    name TEXT,
    name_norm TEXT,
    is_mediator INTEGER NOT NULL DEFAULT 0 CHECK (is_mediator IN (0, 1))
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS relation_schema (
    relation TEXT PRIMARY KEY,
    name TEXT,
    name_norm TEXT,
    schema_type TEXT,
    expected_type TEXT,
    reverse_relation TEXT,
    master_relation TEXT,
    is_unique INTEGER CHECK (is_unique IN (0, 1))
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS triple (
    edge_id INTEGER PRIMARY KEY,
    head TEXT NOT NULL,
    relation TEXT NOT NULL,
    tail TEXT NOT NULL,
    tail_kind TEXT NOT NULL CHECK (tail_kind IN ('id', 'literal')),
    literal_datatype TEXT NOT NULL DEFAULT '',
    literal_language TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS schema_label (
    resource_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_norm TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT ''
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS source_shard (
    path TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    metadata_rows INTEGER NOT NULL DEFAULT 0,
    edge_rows INTEGER NOT NULL DEFAULT 0,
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
"""


RUNTIME_SCHEMA = """
CREATE TABLE IF NOT EXISTS edges (
    edge_id INTEGER PRIMARY KEY,
    head TEXT NOT NULL,
    relation TEXT NOT NULL,
    tail TEXT NOT NULL,
    tail_kind TEXT NOT NULL,
    literal_datatype TEXT NOT NULL DEFAULT '',
    literal_language TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS entity_metadata (
    mid TEXT PRIMARY KEY,
    name TEXT,
    name_language TEXT NOT NULL DEFAULT '',
    is_cvt INTEGER NOT NULL DEFAULT 0,
    cvt_source TEXT NOT NULL DEFAULT '',
    cvt_confidence REAL NOT NULL DEFAULT 0.0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_alias (
    mid TEXT NOT NULL,
    alias TEXT NOT NULL,
    alias_norm TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    PRIMARY KEY (mid, alias, language, source)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_type (
    mid TEXT NOT NULL,
    type_id TEXT NOT NULL,
    PRIMARY KEY (mid, type_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS type_schema (
    type_id TEXT PRIMARY KEY,
    name TEXT,
    name_norm TEXT,
    is_mediator INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS relation_schema (
    relation TEXT PRIMARY KEY,
    name TEXT,
    name_norm TEXT,
    schema_type TEXT,
    expected_type TEXT,
    reverse_relation TEXT,
    master_relation TEXT,
    is_unique INTEGER
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS relation_lookup (
    lookup_norm TEXT NOT NULL,
    relation TEXT NOT NULL,
    relation_name TEXT NOT NULL,
    lookup_source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS node_stats (
    mid TEXT PRIMARY KEY,
    in_degree INTEGER NOT NULL DEFAULT 0,
    out_degree INTEGER NOT NULL DEFAULT 0,
    literal_out_degree INTEGER NOT NULL DEFAULT 0,
    degree INTEGER NOT NULL DEFAULT 0,
    high_degree INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS relation_stats (
    relation TEXT PRIMARY KEY,
    edge_count INTEGER NOT NULL,
    entity_tail_count INTEGER NOT NULL,
    literal_tail_count INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS literal_attributes (
    attribute_edge_id INTEGER NOT NULL,
    value_edge_id INTEGER NOT NULL,
    source TEXT NOT NULL,
    attribute_relation TEXT NOT NULL,
    value_relation TEXT NOT NULL DEFAULT '',
    cvt_id TEXT NOT NULL DEFAULT '',
    value_text TEXT NOT NULL,
    value_norm TEXT NOT NULL,
    value_num REAL,
    value_date TEXT,
    literal_datatype TEXT NOT NULL DEFAULT '',
    literal_language TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL CHECK (mode IN ('direct', 'cvt')),
    PRIMARY KEY (attribute_edge_id, value_edge_id, mode)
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


TRUTH_INDEXES: tuple[tuple[str, str], ...] = (
    ("idx_alias_norm", "CREATE INDEX IF NOT EXISTS idx_alias_norm ON entity_alias(alias_norm)"),
    ("idx_alias_mid", "CREATE INDEX IF NOT EXISTS idx_alias_mid ON entity_alias(mid)"),
    ("idx_type_mid", "CREATE INDEX IF NOT EXISTS idx_type_mid ON entity_type(mid, type_id)"),
    ("idx_type_id", "CREATE INDEX IF NOT EXISTS idx_type_id ON entity_type(type_id, mid)"),
    (
        "idx_triple_head_relation",
        "CREATE INDEX IF NOT EXISTS idx_triple_head_relation ON triple(head, relation, tail_kind, tail)",
    ),
    (
        "idx_triple_tail_relation",
        "CREATE INDEX IF NOT EXISTS idx_triple_tail_relation ON triple(tail, relation, tail_kind, head)",
    ),
    ("idx_triple_relation", "CREATE INDEX IF NOT EXISTS idx_triple_relation ON triple(relation)"),
)


RUNTIME_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_edges_head_relation",
        "CREATE INDEX IF NOT EXISTS idx_edges_head_relation ON edges(head, relation, tail_kind, tail)",
    ),
    (
        "idx_edges_tail_relation",
        "CREATE INDEX IF NOT EXISTS idx_edges_tail_relation ON edges(tail, relation, tail_kind, head)",
    ),
    ("idx_edges_relation", "CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges(relation)"),
    ("idx_entity_alias_norm", "CREATE INDEX IF NOT EXISTS idx_entity_alias_norm ON entity_alias(alias_norm)"),
    ("idx_entity_alias_mid", "CREATE INDEX IF NOT EXISTS idx_entity_alias_mid ON entity_alias(mid)"),
    ("idx_entity_type_mid", "CREATE INDEX IF NOT EXISTS idx_entity_type_mid ON entity_type(mid, type_id)"),
    ("idx_entity_type_type", "CREATE INDEX IF NOT EXISTS idx_entity_type_type ON entity_type(type_id, mid)"),
    (
        "idx_relation_lookup_norm",
        "CREATE INDEX IF NOT EXISTS idx_relation_lookup_norm ON relation_lookup(lookup_norm)",
    ),
    (
        "idx_relation_lookup_relation",
        "CREATE INDEX IF NOT EXISTS idx_relation_lookup_relation ON relation_lookup(relation)",
    ),
    ("idx_node_stats_degree", "CREATE INDEX IF NOT EXISTS idx_node_stats_degree ON node_stats(degree)"),
)


LITERAL_ATTRIBUTE_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_literal_source_path",
        "CREATE INDEX IF NOT EXISTS idx_literal_source_path "
        "ON literal_attributes(source, attribute_relation, value_relation)",
    ),
    (
        "idx_literal_relation_num",
        "CREATE INDEX IF NOT EXISTS idx_literal_relation_num "
        "ON literal_attributes(attribute_relation, value_relation, value_num)",
    ),
    (
        "idx_literal_relation_date",
        "CREATE INDEX IF NOT EXISTS idx_literal_relation_date "
        "ON literal_attributes(attribute_relation, value_relation, value_date)",
    ),
    (
        "idx_literal_relation_norm",
        "CREATE INDEX IF NOT EXISTS idx_literal_relation_norm "
        "ON literal_attributes(attribute_relation, value_relation, value_norm)",
    ),
)


def create_truth_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(TRUTH_SCHEMA)


def create_runtime_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(RUNTIME_SCHEMA)
