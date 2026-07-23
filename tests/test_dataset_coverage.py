from __future__ import annotations

import json
from pathlib import Path

import yaml

from kgqa_agent_harness.datasets.coverage import audit_dataset_manifest_coverage
from kgqa_agent_harness.datasets.audit import extract_formal_query_symbols
from kgqa_agent_harness.models import FormalQuery


def test_webqsp_none_relation_sentinel_is_ignored() -> None:
    formal = FormalQuery(
        kind="webqsp_parse",
        value={
            "TopicEntityMid": "m.topic",
            "InferentialChain": [None, "null", "location.contains"],
            "Constraints": [{"NodePredicate": None, "Argument": "value"}],
        },
    )

    assert extract_formal_query_symbols(formal).relations == {"location.contains"}


def test_dataset_coverage_emits_qlever_ready_missing_patterns(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    dataset = tmp_path / "cwq.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "ID": "present",
                    "question": "present",
                    "sparql": "SELECT ?x WHERE { ns:m.region ns:location.contains ?x . }",
                    "answers": [{"answer_id": "m.b", "answer": "Beta"}],
                },
                {
                    "ID": "missing",
                    "question": "missing",
                    "sparql": "SELECT ?x WHERE { ns:m.missing ns:missing.relation ?x . }",
                    "answers": [{"answer_id": "m.answer", "answer": "Answer"}],
                },
            ]
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "datasets.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "datasets": {
                    "cwq": {
                        "train": {
                            "path": str(dataset),
                            "format": "cwq",
                            "role": "train",
                            "formal_query_access": True,
                            "answer_access": True,
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "coverage.json"

    report = audit_dataset_manifest_coverage(
        runtime_db=runtime,
        manifest=manifest,
        output=output,
    )

    assert report["summary"]["missing_topic_entities"] == 1
    assert report["summary"]["missing_relations"] == 1
    assert report["missing_topic_entities"][0]["id"] == "m.missing"
    assert report["missing_topic_entities"][0]["edge_patterns"][0]["direction"] == "forward"
    assert report["missing_relations"][0]["id"] == "missing.relation"
    assert "SELECT DISTINCT ?head ?tail" in report["missing_relations"][0]["qlever_relation_query"]
    assert report["qlever_patch_candidates"]["relations"][0]["id"] == "missing.relation"
    assert output.is_file()
