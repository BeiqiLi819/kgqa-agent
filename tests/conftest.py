from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest


@pytest.fixture
def compact_databases(tmp_path: Path) -> tuple[Path, Path]:
    truth = tmp_path / "truth.sqlite"
    runtime = tmp_path / "runtime.sqlite"
    connection = sqlite3.connect(truth)
    connection.executescript(
        """
        CREATE TABLE node(node_id INTEGER PRIMARY KEY,node_key TEXT UNIQUE,node_kind TEXT);
        CREATE TABLE entity_label(node_id INTEGER,name TEXT,name_norm TEXT,language TEXT,PRIMARY KEY(node_id,name,language));
        CREATE TABLE entity_alias(node_id INTEGER,alias TEXT,alias_norm TEXT,PRIMARY KEY(node_id,alias));
        CREATE TABLE type_schema(type_id INTEGER PRIMARY KEY,type_key TEXT UNIQUE,name TEXT,name_norm TEXT,is_mediator INTEGER);
        CREATE TABLE entity_type(node_id INTEGER,type_id INTEGER,PRIMARY KEY(node_id,type_id));
        CREATE TABLE type_parent(child_type_id INTEGER,parent_type_id INTEGER,source_mask INTEGER,PRIMARY KEY(child_type_id,parent_type_id));
        CREATE TABLE relation_schema(relation_id INTEGER PRIMARY KEY,relation TEXT UNIQUE,name TEXT,name_norm TEXT,schema_type_key TEXT,expected_type_key TEXT,reverse_relation TEXT,master_relation TEXT,is_unique INTEGER);
        CREATE TABLE entity_edge(edge_id INTEGER PRIMARY KEY,head_id INTEGER,relation_id INTEGER,tail_id INTEGER);
        CREATE TABLE literal_edge(edge_id INTEGER PRIMARY KEY,head_id INTEGER,relation_id INTEGER,value_text TEXT,value_norm TEXT,value_num REAL,value_date TEXT,datatype TEXT,language TEXT);
        CREATE TABLE cvt_node(node_id INTEGER PRIMARY KEY,source TEXT,confidence REAL);
        CREATE TABLE relation_stats(relation_id INTEGER PRIMARY KEY,entity_edge_count INTEGER,literal_edge_count INTEGER);
        CREATE TABLE build_manifest(key TEXT PRIMARY KEY,value TEXT);
        CREATE INDEX idx_entity_edge_head ON entity_edge(head_id,relation_id,tail_id);
        CREATE INDEX idx_entity_edge_tail ON entity_edge(tail_id,relation_id,head_id);
        CREATE INDEX idx_entity_type_type ON entity_type(type_id,node_id);
        CREATE INDEX idx_literal_edge_head ON literal_edge(head_id,relation_id,edge_id);
        """
    )
    connection.executemany(
        "INSERT INTO node VALUES (?,?,?)",
        [(1, "m.region", "entity"), (2, "m.b", "entity"), (3, "m.c", "entity"), (4, "m.cvt", "entity"), (5, "http://example.test/trailer", "resource")],
    )
    connection.executemany(
        "INSERT INTO entity_label VALUES (?,?,?,?)",
        [(1, "Region", "region", "en"), (2, "Beta", "beta", "en"), (3, "Gamma", "gamma", "en")],
    )
    connection.executemany(
        "INSERT INTO entity_alias VALUES (?,?,?)",
        [(2, "B country", "b country"), (2, "Place", "place"), (3, "Place", "place")],
    )
    connection.executemany(
        "INSERT INTO type_schema VALUES (?,?,?,?,?)",
        [
            (1, "location.country", "Country", "country", 0),
            (2, "location.special_country", "Special country", "special country", 0),
            (3, "measurement.value", "Measurement value", "measurement value", 1),
        ],
    )
    connection.executemany(
        "INSERT INTO entity_type VALUES (?,?)", [(2, 1), (3, 2), (4, 3)]
    )
    connection.execute("INSERT INTO type_parent VALUES (2,1,1)")
    connection.executemany(
        "INSERT INTO relation_schema VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (1, "location.contains", "contains", "contains", "location.location", "location.country", "", "", 0),
            (2, "stats.population", "population", "population", "location.country", "measurement.value", "", "", 0),
            (3, "measurement.value.number", "number", "number", "measurement.value", "type.float", "", "", 0),
            (4, "stats.direct", "direct", "direct", "location.country", "type.float", "", "", 0),
            (5, "film.film.trailers", "trailers", "trailers", "film.film", "type.uri", "", "", 0),
            (6, "radio.radio_program.final_broadcast", "final broadcast", "final broadcast", "location.country", "type.datetime", "", "", 0),
        ],
    )
    connection.executemany("INSERT INTO entity_edge VALUES (?,?,?,?)", [(1, 1, 1, 2), (2, 1, 1, 3), (3, 2, 2, 4), (4, 2, 5, 5)])
    connection.executemany(
        "INSERT INTO literal_edge VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (1, 4, 3, "5", "5", 5.0, None, "type.float", ""),
            (2, 3, 4, "10", "10", 10.0, None, "type.float", ""),
            (3, 2, 6, "1959", "1959", None, "1959", "http://www.w3.org/2001/XMLSchema#gYear", ""),
        ],
    )
    connection.execute("INSERT INTO cvt_node VALUES (4,'explicit_type',1.0)")
    connection.executemany(
        "INSERT INTO relation_stats VALUES (?,?,?)",
        [(1, 2, 0), (2, 1, 0), (3, 0, 1), (4, 0, 1), (5, 1, 0), (6, 0, 1)],
    )
    connection.execute("INSERT INTO build_manifest VALUES ('schema_version','2')")
    connection.commit(); connection.close()

    connection = sqlite3.connect(runtime)
    connection.executescript(
        """
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE relation_lookup(lookup_norm TEXT,relation_id INTEGER,relation_name TEXT,lookup_source TEXT);
        CREATE TABLE relation_stats(relation_id INTEGER PRIMARY KEY,entity_edge_count INTEGER,literal_edge_count INTEGER);
        CREATE TABLE cvt_literal(attribute_edge_id INTEGER,value_edge_id INTEGER,source_id INTEGER,attribute_relation_id INTEGER,cvt_id INTEGER,value_relation_id INTEGER,value_norm TEXT,value_num REAL,value_date TEXT,PRIMARY KEY(attribute_edge_id,value_edge_id));
        CREATE TABLE direct_literal_value(edge_id INTEGER PRIMARY KEY,source_id INTEGER,relation_id INTEGER,value_num REAL,value_date TEXT);
        CREATE INDEX idx_direct_literal_relation_num ON direct_literal_value(relation_id,value_num,source_id) WHERE value_num IS NOT NULL;
        CREATE INDEX idx_direct_literal_relation_date ON direct_literal_value(relation_id,value_date,source_id) WHERE value_date IS NOT NULL;
        CREATE INDEX idx_cvt_literal_relation_num ON cvt_literal(attribute_relation_id,value_relation_id,value_num,source_id) WHERE value_num IS NOT NULL;
        CREATE INDEX idx_cvt_literal_relation_date ON cvt_literal(attribute_relation_id,value_relation_id,value_date,source_id) WHERE value_date IS NOT NULL;
        """
    )
    connection.execute("INSERT INTO metadata VALUES ('source_truth_db',?)", (str(truth),))
    connection.executemany(
        "INSERT INTO relation_stats VALUES (?,?,?)",
        [(1, 2, 0), (2, 1, 0), (3, 0, 1), (4, 0, 1), (5, 1, 0), (6, 0, 1)],
    )
    connection.execute("INSERT INTO cvt_literal VALUES (3,1,2,2,4,3,'5',5.0,NULL)")
    connection.execute("INSERT INTO direct_literal_value VALUES (2,3,4,10.0,NULL)")
    connection.execute("INSERT INTO direct_literal_value VALUES (3,2,6,NULL,'1959')")
    connection.commit(); connection.close()
    return truth, runtime
