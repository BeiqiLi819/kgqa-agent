from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq

from kgqa_agent_harness.db.diagnostics import (
    audit_formal_queries,
    inspect_database,
    validate_database,
)
from kgqa_agent_harness.db.runtime_builder import RuntimeBuildOptions, build_runtime_index
from kgqa_agent_harness.db.truth_builder import TruthBuildOptions, build_truth_database

NS = "http://rdf.freebase.com/ns/"
XSD = "http://www.w3.org/2001/XMLSchema#"


def _uri(identifier: str) -> str:
    return f"{NS}{identifier}"


def _row(
    subject: str,
    predicate: str,
    obj: str,
    *,
    object_type: str = "uri",
    datatype: str = "",
    language: str = "",
) -> dict[str, str]:
    return {
        "subject": _uri(subject),
        "predicate": _uri(predicate),
        "object": _uri(obj) if object_type == "uri" else obj,
        "object_type": object_type,
        "object_datatype": datatype,
        "object_language": language,
    }


def _write_fixture(parquet_dir: Path) -> int:
    rows = [
        _row("m.oceania", "type.object.name", "Ozeanien", object_type="literal", language="de"),
        _row("m.oceania", "type.object.name", "Oceania", object_type="literal", language="en"),
        _row("m.oceania", "common.topic.alias", "Oceanic region", object_type="literal", language="en"),
        _row("m.oceania", "type.object.type", "location.continent"),
        _row("location.continent", "type.object.type", "type.type"),
        _row("location.continent", "type.object.name", "Continent", object_type="literal", language="en"),
        _row("location.location.contains", "type.object.type", "type.property"),
        _row("location.location.contains", "type.object.name", "Contains", object_type="literal", language="en"),
        _row("location.location.contains", "type.property.schema", "location.location"),
        _row("location.location.contains", "type.property.expected_type", "location.location"),
        _row("m.oceania", "location.location.contains", "m.country"),
        _row("m.country", "type.object.name", "Example Country", object_type="literal", language="en"),
        _row("m.country", "type.object.type", "location.country"),
        _row("measurement_unit.dated_integer", "type.object.type", "type.type"),
        _row("measurement_unit.dated_integer", "type.object.name", "Dated Integer", object_type="literal", language="en"),
        _row("measurement_unit.dated_integer", "freebase.type_hints.mediator", "true", object_type="literal", datatype=f"{XSD}boolean"),
        _row("m.country", "location.statistical_region.population", "m.cvt"),
        _row("m.cvt", "type.object.type", "measurement_unit.dated_integer"),
        _row("m.cvt", "measurement_unit.dated_integer.number", "123", object_type="literal", datatype=f"{XSD}integer"),
        _row("m.country", "location.location.area", "42.5", object_type="literal", datatype=f"{XSD}double"),
        _row("m.country", "common.topic.image", "m.image"),
        _row("m.country", "type.object.guid", "guid-value", object_type="literal"),
    ]
    schema = pa.schema(
        [
            ("subject", pa.string()),
            ("predicate", pa.string()),
            ("object", pa.string()),
            ("object_type", pa.string()),
            ("object_datatype", pa.string()),
            ("object_language", pa.string()),
        ]
    )
    midpoint = len(rows) // 2
    for index, shard_rows in enumerate((rows[:midpoint], rows[midpoint:])):
        table = pa.Table.from_pylist(shard_rows, schema=schema)
        pq.write_table(table, parquet_dir / f"data-{index:05d}-of-00002.parquet")
    return len(rows)


def test_truth_resume_and_runtime_materialization(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "parquet"
    staging = tmp_path / "staging"
    parquet_dir.mkdir()
    raw_count = _write_fixture(parquet_dir)
    truth = tmp_path / "truth" / "freebase_truth.sqlite"

    partial = build_truth_database(
        TruthBuildOptions(
            parquet_dir=parquet_dir,
            output=truth,
            staging_dir=staging,
            stop_after_shards=1,
            batch_rows=4,
            cache_mib=8,
            scan_workers=1,
            progress_every_rows=0,
            validation_mode="structural",
        )
    )
    assert partial.exists()
    assert not truth.exists()

    published_truth = build_truth_database(
        TruthBuildOptions(
            parquet_dir=parquet_dir,
            output=truth,
            staging_dir=staging,
            resume=True,
            batch_rows=4,
            cache_mib=8,
            scan_workers=1,
            progress_every_rows=0,
        )
    )
    assert published_truth == truth
    with sqlite3.connect(truth) as connection:
        assert connection.execute("SELECT name FROM entity WHERE mid='m.oceania'").fetchone()[0] == "Oceania"
        assert connection.execute("SELECT COUNT(*) FROM triple").fetchone()[0] == 4
        assert connection.execute(
            "SELECT is_mediator FROM type_schema WHERE type_id='measurement_unit.dated_integer'"
        ).fetchone()[0] == 1
        assert connection.execute(
            "SELECT is_cvt, cvt_source FROM entity WHERE mid='m.cvt'"
        ).fetchone() == (1, "explicit_type")
        source, routed = connection.execute(
            """
            SELECT SUM(row_count), SUM(metadata_rows+edge_rows+dropped_rows)
            FROM source_shard
            """
        ).fetchone()
        assert source == raw_count
        assert routed == raw_count

    runtime = tmp_path / "runtime" / "runtime_index.sqlite"
    published_runtime = build_runtime_index(
        RuntimeBuildOptions(
            truth_db=truth,
            output=runtime,
            staging_dir=staging,
            materialize_cvt_literals=True,
            batch_rows=2,
            cache_mib=8,
            high_degree_threshold=2,
            validation_mode="structural",
        )
    )
    assert published_runtime == runtime
    with sqlite3.connect(runtime) as connection:
        cvt_row = connection.execute(
            """
            SELECT source, attribute_relation, value_relation, cvt_id, value_num
            FROM literal_attributes WHERE mode='cvt'
            """
        ).fetchone()
        assert cvt_row == (
            "m.country",
            "location.statistical_region.population",
            "measurement_unit.dated_integer.number",
            "m.cvt",
            123.0,
        )
        direct = connection.execute(
            """
            SELECT value_num FROM literal_attributes
            WHERE source='m.country' AND attribute_relation='location.location.area'
            """
        ).fetchone()
        assert direct == (42.5,)
        assert connection.execute(
            "SELECT degree FROM node_stats WHERE mid='m.country'"
        ).fetchone()[0] == 3

    inspection = inspect_database(runtime)
    assert inspection["kind"] == "runtime"
    validation = validate_database(runtime, quick=True)
    assert validation["ok"] is True
    assert inspection["metadata"]["integrity_check"] == "structural_ok"


def test_formal_query_audit(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "parquet"
    staging = tmp_path / "staging"
    parquet_dir.mkdir()
    _write_fixture(parquet_dir)
    truth = tmp_path / "truth.sqlite"
    build_truth_database(
        TruthBuildOptions(
            parquet_dir=parquet_dir,
            output=truth,
            staging_dir=staging,
            batch_rows=100,
            cache_mib=8,
            scan_workers=1,
            progress_every_rows=0,
        )
    )
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "sparql": (
                        "SELECT ?x WHERE { ns:m.oceania "
                        "ns:location.location.contains ?x . "
                        "?x ns:missing.relation ?y . }"
                    )
                }
            ]
        ),
        encoding="utf-8",
    )
    report = audit_formal_queries(truth, [dataset])
    row = report["datasets"][0]
    assert row["missing_entities"] == []
    assert row["missing_relations"] == ["missing.relation"]
