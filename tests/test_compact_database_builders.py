from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kgqa_agent_harness.db.compact_runtime_builder import (
    CompactLiteralIndexOptions,
    CompactRuntimeBuildOptions,
    build_compact_literal_indexes,
    build_compact_runtime_index,
)
from kgqa_agent_harness.db.compact_truth_builder import (
    CompactTruthBuildOptions,
    build_compact_truth_database,
)
from kgqa_agent_harness.db.diagnostics import inspect_database
from kgqa_agent_harness.db.source_profile import SourceProfileOptions, profile_freebase_source
from kgqa_agent_harness.db.cvt_repair import CVTRepairOptions, repair_cvt_metadata


NS = "http://rdf.freebase.com/ns/"
XSD = "http://www.w3.org/2001/XMLSchema#"


def _row(
    subject: str,
    relation: str,
    value: str,
    *,
    kind: str = "uri",
    datatype: str = "",
    language: str = "",
) -> dict[str, str]:
    return {
        "subject": f"{NS}{subject}",
        "predicate": f"{NS}{relation}",
        "object": f"{NS}{value}" if kind == "uri" else value,
        "object_type": kind,
        "object_datatype": datatype,
        "object_language": language,
    }


def _fixture(path: Path) -> int:
    rows = [
        _row("m.oceania", "type.object.name", "Oceania", kind="literal", language="en"),
        _row("m.oceania", "type.object.name", "Ozeanien", kind="literal", language="de"),
        _row("m.oceania", "common.topic.alias", "Oceanic region", kind="literal", language="en"),
        _row("m.oceania", "type.object.type", "location.continent"),
        _row("location.continent", "type.object.type", "type.type"),
        _row("location.region", "type.object.type", "type.type"),
        _row("location.continent", "type.type.extends", "location.region"),
        _row(
            "location.continent",
            "freebase.type_profile.strict_included_types",
            "location.location",
        ),
        _row("location.location.contains", "type.object.type", "type.property"),
        _row("location.location.contains", "type.object.name", "Contains", kind="literal", language="en"),
        _row("location.continent", "type.type.properties", "location.location.contains"),
        _row("location.location", "type.type.expected_by", "location.location.contains"),
        _row("m.oceania", "location.location.contains", "m.country"),
        _row("m.country", "type.object.name", "Example Country", kind="literal", language="en"),
        _row("m.country", "common.topic.image", "m.image"),
        _row("m.country", "user.example.domain.related", "m.other"),
        _row("m.country", "common.notable_for.display_name", "Country", kind="literal", language="en"),
        _row("m.country", "common.document.text", "large document", kind="literal", language="en"),
        _row("m.country", "location.location.description", "Beschreibung", kind="literal", language="de"),
        _row("measurement_unit.dated_integer", "type.object.type", "type.type"),
        # Real Freebase mediator hints are commonly attached to an m.* type
        # profile rather than to the executable type key.
        _row("m.type_profile", "type.object.name", "Dated Integer", kind="literal", language="en"),
        _row("m.type_profile", "freebase.type_hints.mediator", "true", kind="literal", datatype=f"{XSD}boolean"),
        _row("m.country", "location.statistical_region.population", "m.cvt"),
        _row("m.cvt", "type.object.type", "measurement_unit.dated_integer"),
        _row("m.cvt", "measurement_unit.dated_integer.number", "123", kind="literal", datatype=f"{XSD}integer"),
        _row("m.country", "location.country.iso_alpha_3", "EXP", kind="literal"),
        _row("m.country", "location.country.independence_date", "1975-09-16", kind="literal"),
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
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path / "data-00000-of-00001.parquet")
    return len(rows)


def test_compact_truth_retention_and_runtime_sidecar(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    raw_rows = _fixture(parquet_dir)
    staging = tmp_path / "staging"
    truth = tmp_path / "truth" / "compact_truth.sqlite"
    build_compact_truth_database(
        CompactTruthBuildOptions(
            parquet_dir=parquet_dir,
            output=truth,
            staging_dir=staging,
            batch_rows=5,
            cache_mib=8,
            scan_workers=1,
            validation_mode="structural",
        )
    )
    with sqlite3.connect(truth) as connection:
        assert connection.execute(
            "SELECT name FROM node JOIN entity_label USING(node_id) WHERE node_key='m.oceania'"
        ).fetchone() == ("Oceania",)
        kept_relations = {
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT r.relation FROM entity_edge e JOIN relation_schema r USING(relation_id)"
            )
        }
        assert "common.topic.image" in kept_relations
        assert "user.example.domain.related" in kept_relations
        literal_relations = {
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT r.relation FROM literal_edge e JOIN relation_schema r USING(relation_id)"
            )
        }
        assert "common.notable_for.display_name" not in literal_relations
        assert "common.document.text" not in literal_relations
        assert "location.location.description" not in literal_relations
        assert "location.country.iso_alpha_3" in literal_relations
        assert connection.execute("SELECT COUNT(*) FROM type_parent").fetchone() == (2,)
        assert connection.execute(
            """
            SELECT schema_type_key, expected_type_key
            FROM relation_schema WHERE relation='location.location.contains'
            """
        ).fetchone() == ("location.continent", "location.location")
        assert connection.execute(
            """
            SELECT value_date FROM literal_edge e
            JOIN relation_schema r USING(relation_id)
            WHERE r.relation='location.country.independence_date'
            """
        ).fetchone() == ("1975-09-16",)
        assert connection.execute("SELECT COUNT(*) FROM cvt_node").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM mediator_profile").fetchone() == (1,)
        assert connection.execute(
            "SELECT COUNT(*) FROM type_schema WHERE type_key='m.type_profile'"
        ).fetchone() == (0,)
        source, routed = connection.execute(
            """
            SELECT SUM(row_count),
                   SUM(metadata_rows+entity_edge_rows+literal_edge_rows+dropped_rows)
            FROM source_shard
            """
        ).fetchone()
        assert source == routed == raw_rows

    with pytest.raises(RuntimeError, match="repair-cvt"):
        build_compact_runtime_index(
            CompactRuntimeBuildOptions(
                truth_db=truth,
                output=tmp_path / "runtime" / "missing_cvt.sqlite",
                staging_dir=staging / "missing_cvt",
                batch_rows=2,
                cache_mib=8,
                validation_mode="structural",
            )
        )

    repair_report = repair_cvt_metadata(
        CVTRepairOptions(
            truth_db=truth,
            staging_dir=staging / "repair",
            apply=True,
            batch_nodes=10,
            cache_mib=8,
            min_type_members=1,
            min_candidate_ratio=0.95,
        )
    )
    assert repair_report["selected_cvt_count"] == 1
    assert repair_report["selected_by_source"] == {"explicit_profile": 1}
    with sqlite3.connect(truth) as connection:
        assert connection.execute("SELECT COUNT(*) FROM cvt_node").fetchone() == (1,)
        assert connection.execute(
            "SELECT is_mediator FROM type_schema WHERE type_key='measurement_unit.dated_integer'"
        ).fetchone() == (1,)

    runtime = tmp_path / "runtime" / "runtime_sidecar.sqlite"
    build_compact_runtime_index(
        CompactRuntimeBuildOptions(
            truth_db=truth,
            output=runtime,
            staging_dir=staging,
            batch_rows=2,
            cache_mib=8,
            validation_mode="structural",
        )
    )
    assert runtime.stat().st_size < truth.stat().st_size
    with sqlite3.connect(runtime) as connection:
        row = connection.execute(
            "SELECT value_num FROM cvt_literal"
        ).fetchone()
        assert row == (123.0,)
        assert connection.execute(
            "SELECT COUNT(*) FROM direct_literal_value"
        ).fetchone()[0] > 0
        index_names = {
            row[1] for row in connection.execute("PRAGMA index_list(direct_literal_value)")
        }
        assert "idx_direct_literal_relation_num" in index_names
        assert connection.execute(
            "SELECT value FROM metadata WHERE key='storage_model'"
        ).fetchone() == ("compact_sidecar",)
    assert build_compact_literal_indexes(
        CompactLiteralIndexOptions(
            runtime_db=runtime,
            staging_dir=staging / "literal-index",
            batch_rows=2,
            cache_mib=8,
        )
    ) == runtime
    assert inspect_database(truth)["kind"] == "compact_truth"
    assert inspect_database(runtime)["kind"] == "compact_runtime"


def test_source_profile_reports_blocked_formal_relations(tmp_path: Path) -> None:
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    _fixture(parquet_dir)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps(
            [{"sparql": "SELECT ?x WHERE { ns:m.country ns:common.topic.image ?x . }"}]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "profile.json"
    report = profile_freebase_source(
        SourceProfileOptions(
            parquet_dir=parquet_dir,
            output=output,
            datasets=(dataset,),
            batch_rows=5,
            scan_workers=1,
        )
    )
    assert report["retention"]["blocked_formal_relations"] == []
    assert report["totals"]["kept_entity_edges"] >= 1
    assert output.exists()
