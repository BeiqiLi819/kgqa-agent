from __future__ import annotations

from pathlib import Path
import sqlite3

from kgqa_agent_harness.db.qlever_patch import _apply_truth_patch


def test_qlever_patch_adds_external_uri_edge_and_updates_stats(
    compact_databases: tuple[Path, Path],
) -> None:
    truth, _ = compact_databases
    fetched = {
        "entities": [],
        "relations": [
            {
                "relation": "film.film.trailers",
                "entity_edges": [
                    ["m.c", "film.film.trailers", "https://example.test/second-trailer"]
                ],
                "literal_edges": [],
                "qlever_binding_count": 1,
            }
        ],
    }

    result = _apply_truth_patch(truth, fetched, "test_patch")

    assert len(result["inserted_node_ids"]) == 1
    assert len(result["inserted_entity_edge_ids"]) == 1
    connection = sqlite3.connect(truth)
    assert connection.execute(
        "SELECT COUNT(*) FROM entity_edge e JOIN relation_schema r "
        "ON r.relation_id=e.relation_id JOIN node t ON t.node_id=e.tail_id "
        "WHERE r.relation='film.film.trailers' AND t.node_key='https://example.test/second-trailer'"
    ).fetchone()[0] == 1
    assert connection.execute(
        "SELECT s.entity_edge_count FROM relation_stats s JOIN relation_schema r "
        "ON r.relation_id=s.relation_id WHERE r.relation='film.film.trailers'"
    ).fetchone()[0] == 2
    connection.close()
