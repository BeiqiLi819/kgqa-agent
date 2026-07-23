from __future__ import annotations

from pathlib import Path
import sqlite3

from kgqa_agent_harness.db.snapshot_sync import (
    _apply_snapshot,
    _constant_value,
    _facts_for_local_answers,
    _preview_local_delta,
    _proof_query,
    _sync_runtime,
)
from kgqa_agent_harness.store import CompactFreebaseStore


def test_proof_query_binds_answer_and_preserves_union() -> None:
    graph = {
        "nodes": [
            {"node_id": "?x", "kind": "variable"},
            {"node_id": "?value", "kind": "variable"},
            {"node_id": "m.seed", "kind": "entity", "value": "m.seed"},
        ],
        "answer_slots": ["?x"],
        "edges": [
            {"head": "?x", "relation": "stats.value", "tail": "?value", "group": "main"},
            {"head": "m.seed", "relation": "left.path", "tail": "?x", "group": "union_0"},
            {"head": "m.seed", "relation": "right.path", "tail": "?x", "group": "union_1"},
        ],
        "union_groups": ["union_0", "union_1"],
        "type_constraints": [
            {"source": "?x", "value": "location.country"},
        ],
    }

    query = _proof_query(graph, {"m.answer"}, 100)

    assert "VALUES ?x { ns:m.answer }" in query
    assert "?x ns:stats.value ?value" in query
    assert "UNION" in query
    assert "?x ns:type.object.type ns:location.country" in query
    assert query.endswith("LIMIT 101")


def test_literal_query_node_stays_literal_after_normalization() -> None:
    nodes = {
        '"4-0"@en': {
            "node_id": '"4-0"@en', "kind": "literal", "value": "4-0", "value_type": "string"
        }
    }

    value = _constant_value('"4-0"@en', nodes)

    assert isinstance(value, dict)
    assert value["value_text"] == "4-0"
    assert value["language"] == "en"


def test_grail_attribute_placeholder_is_rendered_as_variable() -> None:
    graph = {
        "nodes": [
            {"node_id": "?n0", "kind": "variable", "roles": ["answer"]},
            {
                "node_id": "literal_1", "kind": "literal", "value": "0",
                "value_type": "http://www.w3.org/2001/XMLSchema#int",
                "roles": ["attribute_value"],
            },
        ],
        "answer_slots": ["?n0"],
        "edges": [
            {
                "head": "?n0", "relation": "business.location.opening_date",
                "tail": "literal_1", "group": "main",
            }
        ],
        "union_groups": [],
        "type_constraints": [
            {"source": "?n0", "value": "business.location"},
            {"source": "literal_1", "value": "type.int"},
        ],
    }

    query = _proof_query(graph, {"m.answer"}, 20)

    assert "?n0 ns:business.location.opening_date ?literal_1" in query
    assert "ns:type.int" not in query


def test_local_answer_facts_accept_standardized_proof_edge_fields() -> None:
    execution = {
        "tool_plan": {"query_graph": {"nodes": [], "answer_slots": [], "edges": []}},
        "execution": {
            "proof_bundles": [
                {
                    "answer": "m.answer",
                    "edges": [
                        {
                            "source_id": "m.answer",
                            "relation": "common.topic.notable_types",
                            "target_id": "m.type",
                        }
                    ],
                    "attributes": [],
                }
            ],
            "bindings": [],
        },
    }

    facts = _facts_for_local_answers(execution, {"m.answer"})

    assert facts == [
        {
            "kind": "entity_edge",
            "head": "m.answer",
            "relation": "common.topic.notable_types",
            "tail": "m.type",
        }
    ]


def test_snapshot_apply_adds_and_removes_truth_facts(
    compact_databases: tuple[Path, Path],
) -> None:
    truth, runtime = compact_databases
    fetched = {
        "additions": [
            {"kind": "entity_edge", "head": "m.region", "relation": "location.contains", "tail": "m.new"},
            {
                "kind": "literal_edge", "head": "m.c", "relation": "stats.direct",
                "value_text": "12", "value_norm": "12", "value_num": 12.0,
                "value_date": None, "datatype": "type.float", "language": "",
            },
            {
                "kind": "type_parent", "child": "location.country",
                "parent": "location.region", "relation": "type.type.extends",
            },
        ],
        "removals": [
            {"kind": "entity_edge", "head": "m.region", "relation": "location.contains", "tail": "m.c"},
            {
                "kind": "literal_edge", "head": "m.c", "relation": "stats.direct",
                "value_text": "10", "value_norm": "10", "value_num": 10.0,
                "value_date": None, "datatype": "type.float", "language": "",
            },
        ],
    }

    applied = _apply_snapshot(truth, fetched, "test_snapshot")
    _sync_runtime(runtime, truth, applied)

    connection = sqlite3.connect(truth)
    edges = connection.execute(
        "SELECT h.node_key,t.node_key FROM entity_edge e "
        "JOIN node h ON h.node_id=e.head_id JOIN node t ON t.node_id=e.tail_id "
        "JOIN relation_schema r ON r.relation_id=e.relation_id "
        "WHERE r.relation='location.contains' ORDER BY t.node_key"
    ).fetchall()
    assert edges == [("m.region", "m.b"), ("m.region", "m.new")]
    assert connection.execute(
        "SELECT value_text FROM literal_edge e JOIN relation_schema r ON r.relation_id=e.relation_id "
        "WHERE r.relation='stats.direct'"
    ).fetchall() == [("12",)]
    assert connection.execute(
        "SELECT 1 FROM type_parent tp JOIN type_schema child ON child.type_id=tp.child_type_id "
        "JOIN type_schema parent ON parent.type_id=tp.parent_type_id "
        "WHERE child.type_key='location.country' AND parent.type_key='location.region' AND (tp.source_mask&1)!=0"
    ).fetchone() == (1,)
    connection.close()

    assert len(applied["inserted_entity_edge_ids"]) == 1
    assert len(applied["deleted_entity_edges"]) == 1
    assert len(applied["inserted_literal_edge_ids"]) == 1
    assert len(applied["deleted_literal_edges"]) == 1


def test_snapshot_preview_reports_only_real_local_changes(
    compact_databases: tuple[Path, Path],
) -> None:
    truth, _ = compact_databases
    fetched = {
        "additions": [
            {"kind": "entity_edge", "head": "m.region", "relation": "location.contains", "tail": "m.c"},
            {"kind": "entity_edge", "head": "m.region", "relation": "location.contains", "tail": "m.new"},
        ],
        "removals": [
            {"kind": "entity_edge", "head": "m.region", "relation": "location.contains", "tail": "m.c"},
            {"kind": "entity_edge", "head": "m.region", "relation": "location.contains", "tail": "m.missing"},
        ],
    }

    preview = _preview_local_delta(truth, fetched)

    assert preview["addition_counts"] == {"entity_edge": 1}
    assert preview["removal_counts"] == {"entity_edge": 1}
    assert preview["additions"][0]["tail"] == "m.new"
    assert preview["removals"][0]["tail"] == "m.c"


def test_snapshot_literal_removal_is_lexically_exact(
    compact_databases: tuple[Path, Path],
) -> None:
    truth, _ = compact_databases
    fetched = {
        "additions": [],
        "removals": [
            {
                "kind": "literal_edge", "head": "m.c", "relation": "stats.direct",
                "value_text": "1 0", "value_norm": "1 0", "value_num": None,
                "value_date": None, "datatype": "type.float", "language": "",
            }
        ],
    }

    applied = _apply_snapshot(truth, fetched, "exact_literal")

    assert applied["deleted_literal_edges"] == []
    connection = sqlite3.connect(truth)
    assert connection.execute("SELECT value_text FROM literal_edge WHERE edge_id=2").fetchone() == ("10",)
    connection.close()


def test_type_parent_is_exposed_as_relation(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    with CompactFreebaseStore(runtime) as store:
        forward = store.expand_forward(["location.special_country"], "type.type.extends")
        reverse = store.expand_reverse(["location.country"], "type.type.extends")

    assert forward.output_ids == ["location.country"]
    assert reverse.output_ids == ["location.special_country"]
