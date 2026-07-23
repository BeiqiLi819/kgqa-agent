from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sqlite3

import pytest
import yaml

from kgqa_agent_harness.agent import GroundingEvaluationOptions, evaluate_relation_grounding
from kgqa_agent_harness.memory import (
    MemoryQuery,
    MemoryRetriever,
    RetrievalEvaluationOptions,
    TrustedMemoryBuildOptions,
    build_trusted_memory,
)
from kgqa_agent_harness.memory.evaluation import evaluate_memory_retrieval
from kgqa_agent_harness.memory.builder import _replace_mentions
from kgqa_agent_harness.store import CompactFreebaseStore
from kgqa_agent_harness.workflows import _plan_fingerprint


def _manifest(path: Path) -> Path:
    payload = {
        "version": 1,
        "datasets": {
            "cwq": {
                "train": {"role": "train"},
                "dev": {"role": "validation"},
            },
            "webqsp": {"train": {"role": "train"}},
        },
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _plan(
    *,
    sample_id: str,
    question: str,
    entity: str,
    relation: str,
    value: str = "10",
    tool: str = "filter_by_literal",
) -> dict:
    calls = [
        {
            "call_id": "call_0",
            "tool": "seed_entity",
            "inputs": [],
            "output": "slot_0",
            "relation_path": [],
            "directions": [],
            "operator": "",
            "value": "",
            "value_type": "",
            "arguments": {"variable": entity, "value": entity},
            "depends_on": [],
        },
        {
            "call_id": "call_1",
            "tool": tool,
            "inputs": ["slot_0"],
            "output": "slot_1",
            "relation_path": [relation],
            "directions": ["forward"],
            "operator": "<",
            "value": value,
            "value_type": "number",
            "arguments": {
                "source_variable": entity,
                "target_variable": "?value",
                "value": value,
            },
            "depends_on": ["call_0"],
        },
        {
            "call_id": "call_2",
            "tool": "project",
            "inputs": ["slot_1"],
            "output": "slot_2",
            "relation_path": [],
            "directions": [],
            "operator": "",
            "value": "",
            "value_type": "",
            "arguments": {"answer_variables": [entity], "distinct": True},
            "depends_on": ["call_1"],
        },
    ]
    graph = {
        "dataset": "cwq",
        "split": "train",
        "sample_id": sample_id,
        "question": question,
        "nodes": [
            {
                "node_id": entity,
                "kind": "entity",
                "value": entity,
                "value_type": "",
                "label": "Beta" if entity == "m.b" else "Gamma",
                "roles": ["anchor", "answer"],
            },
            {
                "node_id": "?value",
                "kind": "literal",
                "value": value,
                "value_type": "number",
                "label": "",
                "roles": ["constraint_value"],
            },
        ],
        "edges": [
            {
                "edge_id": "edge_0",
                "head": entity,
                "relation": relation,
                "tail": "?value",
                "group": "main",
            }
        ],
        "answer_slots": [entity],
        "anchors": [entity],
        "type_constraints": [],
        "literal_constraints": [
            {
                "constraint_id": "literal_0",
                "kind": "literal",
                "source": "?value",
                "operator": "<",
                "value": value,
                "value_type": "number",
                "relation_path": [relation],
                "allow_missing": False,
                "values": [],
            }
        ],
        "temporal_constraints": [],
        "union_groups": [],
        "ordering": [],
        "aggregation": "",
        "limit": None,
        "distinct": True,
        "source_formal_kind": "sparql",
        "source_formal": f"SELECT ?x WHERE {{ ns:{entity} ns:{relation} {value} }}",
        "metadata": {"gold_answers": [{"value": entity}]},
    }
    return {
        "dataset": "cwq",
        "split": "train",
        "sample_id": sample_id,
        "question": question,
        "calls": calls,
        "projection": [entity],
        "distinct": True,
        "query_graph": graph,
        "metadata": {"sparql_cross_check": "gold query"},
    }


def _execution_row(
    *,
    sample_id: str,
    parent_id: str,
    question: str,
    entity: str = "m.b",
    relation: str = "stats.direct",
    value: str = "10",
    dataset: str = "cwq",
    split: str = "train",
) -> dict:
    plan = _plan(
        sample_id=sample_id,
        question=question,
        entity=entity,
        relation=relation,
        value=value,
    )
    plan["dataset"] = dataset
    plan["split"] = split
    plan["query_graph"]["dataset"] = dataset
    plan["query_graph"]["split"] = split
    row = {
        "dataset": dataset,
        "split": split,
        "sample_id": sample_id,
        "parent_sample_id": parent_id,
        "question": question,
        "status": "success",
        "gold_status": "available",
        "gold_answers": [{"value": entity, "kind": "entity", "label": "Beta"}],
        "tool_plan": plan,
        "execution": {
            "status": "success",
            "answers": [entity],
            "answer_labels": ["Beta"],
            "bindings": [{entity: entity, "?value": value}],
            "proof_bundles": [
                {
                    "answer": entity,
                    "edges": [
                        {
                            "head": entity,
                            "relation": relation,
                            "tail": value,
                            "direction": "forward",
                        }
                    ],
                    "attributes": [],
                }
            ],
            "trace": [
                {
                    "call_id": call["call_id"],
                    "tool": call["tool"],
                    "input_count": 0 if index == 0 else 1,
                    "output_count": 1,
                    "elapsed_ms": 0.1,
                    "status": "success",
                    "samples": [{entity: entity}],
                    "error": "",
                }
                for index, call in enumerate(plan["calls"])
            ],
            "metrics": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0},
        },
    }
    row["plan_fingerprint"] = _plan_fingerprint(row)
    return row


def _build_fixture_memory(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> tuple[Path, Path, list[dict]]:
    _, runtime = compact_databases
    manifest = _manifest(tmp_path / "datasets.yaml")
    rows = [
        _execution_row(
            sample_id="q1.p0",
            parent_id="q1",
            question="Which Beta country has population below 10?",
            relation="stats.population",
        ),
        _execution_row(
            sample_id="q1.p1",
            parent_id="q1",
            question="Which Beta country has direct value below 10?",
            relation="stats.direct",
        ),
        _execution_row(
            sample_id="q2",
            parent_id="q2",
            question="Which Gamma place has a direct score below 5?",
            entity="m.c",
            relation="stats.direct",
            value="5",
        ),
    ]
    executions = tmp_path / "executions.jsonl"
    executions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "memory"
    build_trusted_memory(
        TrustedMemoryBuildOptions(
            manifest=str(manifest),
            runtime_db=str(runtime),
            executions=(str(executions),),
            output_dir=str(output),
            expected_episode_count=3,
        )
    )
    return output / "memory.sqlite", executions, rows


def test_get_entity_types_preserves_ownership(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    with CompactFreebaseStore(runtime) as store:
        result = store.get_entity_types(["m.b", "m.c", "m.unknown"])
    assert result.input_count == 3
    assert {(row["source_id"], row["type_id"]) for row in result.binding_rows} == {
        ("m.b", "location.country"),
        ("m.c", "location.special_country"),
    }


def test_delexicalization_matches_entity_label_punctuation_variants() -> None:
    assert _replace_mentions(
        "what inspired M.C. Escher to become an artist?",
        {"M. C. Escher": "$ENTITY_0"},
    ) == "what inspired $ENTITY_0 to become an artist?"


def test_trusted_builder_filters_and_sanitizes(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    manifest = _manifest(tmp_path / "datasets.yaml")
    trusted = _execution_row(
        sample_id="q1",
        parent_id="q1",
        question="Does Beta have a value below 10 in 2010?",
    )
    dev = deepcopy(trusted)
    dev.update({"sample_id": "q-dev", "parent_sample_id": "q-dev", "split": "dev"})
    dev["tool_plan"]["split"] = "dev"
    dev["tool_plan"]["query_graph"]["split"] = "dev"
    dev["plan_fingerprint"] = _plan_fingerprint(dev)
    tampered = deepcopy(trusted)
    tampered.update({"sample_id": "q-bad", "parent_sample_id": "q-bad"})
    tampered["plan_fingerprint"] = "bad"
    failed_trace = deepcopy(trusted)
    failed_trace.update({"sample_id": "q-trace", "parent_sample_id": "q-trace"})
    failed_trace["execution"]["trace"][1]["status"] = "execution_empty"
    optimizer_trace = deepcopy(trusted)
    optimizer_trace.update({"sample_id": "q-opt", "parent_sample_id": "q-opt"})
    optimizer_trace["execution"]["trace"].insert(
        0,
        {
            "call_id": "__anchor_optimizer__",
            "tool": "optimize_anchor",
            "input_count": 1,
            "output_count": 1,
            "elapsed_ms": 0.1,
            "status": "success",
            "samples": [],
            "error": "",
        },
    )
    source = tmp_path / "executions.jsonl"
    source.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (trusted, optimizer_trace, dev, tampered, failed_trace)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "memory"
    report = build_trusted_memory(
        TrustedMemoryBuildOptions(
            manifest=str(manifest),
            runtime_db=str(runtime),
            executions=(str(source),),
            output_dir=str(output),
            expected_episode_count=2,
        )
    )
    assert report["trusted_episodes"] == 2
    assert report["counts"]["rejected_non_train_split"] == 1
    assert report["counts"]["rejected_plan_fingerprint_mismatch"] == 1
    assert report["counts"]["rejected_failed_trace"] == 1
    episode = json.loads(
        (output / "trusted_episodes.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert episode["anchor_types"] == ["location.country"]
    assert "$ENTITY_0" in episode["delexicalized_question"]
    assert "$VALUE_0" in episode["delexicalized_question"]
    assert "2010" in episode["delexicalized_question"]
    with MemoryRetriever.open(output / "memory.sqlite") as retriever:
        planner_json = retriever.connection.execute("SELECT planner_json FROM episode").fetchone()[0]
        with pytest.raises(sqlite3.OperationalError):
            retriever.connection.execute("DELETE FROM episode")
    assert "m.b" not in planner_json
    assert "Beta" not in planner_json
    assert "gold_answers" not in planner_json
    assert "source_formal" not in planner_json
    assert "bindings" not in planner_json
    assert '"10"' not in planner_json


def test_memory_retrieval_hybrid_filters_and_parent_diversity(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    memory_db, _, _ = _build_fixture_memory(compact_databases, tmp_path)
    query = MemoryQuery(
        question="country population below a value",
        pattern_hint="constraint_filter",
        operator_hints=("filter_by_literal", "<"),
        topic_types=("location.country",),
        observed_relations=("stats.population",),
    )
    with MemoryRetriever.open(memory_db) as retriever:
        hits = retriever.retrieve(query, top_k=3, candidate_pool=20)
        assert hits[0].planner_example["relation_paths"][0]["relations"] == [
            "stats.population"
        ]
        assert len([hit for hit in hits if hit.parent_sample_id == "q1"]) == 1
        cwq_hits = retriever.retrieve(
            MemoryQuery(question="direct score", dataset_filter=("cwq",)), top_k=3
        )
        excluded = retriever.retrieve(
            MemoryQuery(question="population", exclude_parent_ids=("q1",)), top_k=3
        )
        structural_fallback = retriever.retrieve(
            MemoryQuery(question="text_that_does_not_exist", pattern_hint="constraint_filter"),
            top_k=3,
        )
        no_signal = retriever.retrieve(MemoryQuery(question=""), top_k=3)
    assert cwq_hits and all(hit.dataset == "cwq" for hit in cwq_hits)
    assert all(hit.parent_sample_id != "q1" for hit in excluded)
    assert structural_fallback
    assert no_signal == []


def test_two_stage_retrieval_keeps_structural_hints_out_of_coarse_pool(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    memory_db, _, _ = _build_fixture_memory(compact_databases, tmp_path)
    base = MemoryQuery(question="country population below a value")
    hinted = MemoryQuery(
        question=base.question,
        pattern_hint="set_then_filter",
        operator_hints=("filter_by_literal", "<"),
        observed_relations=("stats.direct",),
    )
    with MemoryRetriever.open(memory_db) as retriever:
        plain_coarse = retriever.retrieve_coarse(base, top_k=10, candidate_pool=10)
        hinted_coarse = retriever.retrieve_coarse(hinted, top_k=10, candidate_pool=10)
        reranked = retriever.rerank_structured(
            MemoryQuery(
                question=base.question,
                pattern_hint="set_then_filter",
                operator_hints=("filter_by_literal", "<"),
                observed_relations=("stats.population",),
            ),
            plain_coarse,
            top_k=2,
            structural_candidate_pool=10,
        )
    assert [hit.episode_id for hit in plain_coarse] == [
        hit.episode_id for hit in hinted_coarse
    ]
    assert reranked[0].planner_example["relation_paths"][0]["relations"] == [
        "stats.population"
    ]


def test_builder_rejects_empty_missing_gold_and_mismatch(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    manifest = _manifest(tmp_path / "datasets.yaml")
    base = _execution_row(
        sample_id="q1", parent_id="q1", question="Does Beta have direct value 10?"
    )
    missing_gold = deepcopy(base)
    missing_gold.update({"sample_id": "q2", "parent_sample_id": "q2", "gold_answers": []})
    mismatch = deepcopy(base)
    mismatch.update({"sample_id": "q3", "parent_sample_id": "q3"})
    mismatch["execution"]["metrics"]["exact_match"] = 0.0
    empty = deepcopy(base)
    empty.update({"sample_id": "q4", "parent_sample_id": "q4"})
    empty["status"] = "execution_empty"
    source = tmp_path / "rejected.jsonl"
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in (missing_gold, mismatch, empty)),
        encoding="utf-8",
    )
    report = build_trusted_memory(
        TrustedMemoryBuildOptions(
            manifest=str(manifest),
            runtime_db=str(runtime),
            executions=(str(source),),
            output_dir=str(tmp_path / "rejected-memory"),
            expected_episode_count=0,
        )
    )
    assert report["counts"]["rejected_gold_unavailable"] == 1
    assert report["counts"]["rejected_not_exact_match"] == 1
    assert report["counts"]["rejected_outer_status"] == 1


def test_repeated_build_has_stable_episode_order(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    memory_db, executions, _ = _build_fixture_memory(compact_databases, tmp_path)
    first = [
        json.loads(line)["episode_id"]
        for line in (memory_db.parent / "trusted_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    _, runtime = compact_databases
    second_output = tmp_path / "memory-second"
    build_trusted_memory(
        TrustedMemoryBuildOptions(
            manifest=str(tmp_path / "datasets.yaml"),
            runtime_db=str(runtime),
            executions=(str(executions),),
            output_dir=str(second_output),
            expected_episode_count=3,
        )
    )
    second = [
        json.loads(line)["episode_id"]
        for line in (second_output / "trusted_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert first == second


def test_memory_evaluation_runs_leave_one_parent_out(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    memory_db, executions, _ = _build_fixture_memory(compact_databases, tmp_path)
    report = evaluate_memory_retrieval(
        RetrievalEvaluationOptions(
            memory_db=str(memory_db),
            queries=(str(executions),),
            output=str(tmp_path / "retrieval_report.json"),
            top_k=(1, 2),
            candidate_pool=20,
        )
    )
    assert report["processed"] == 3
    assert report["leave_one_parent_out_for_train"] is True
    assert set(report["modes"]) == {"bm25", "predicted_hybrid"}
    assert report["structural_hint_mode"] == "predicted"
    assert report["oracle_structural_hints_used"] is False
    assert report["predicted_rerank_requires_live_grounding"] is True
    assert report["predicted_structural_hints"]["analyzer"] == "rule_v1"
    assert report["predicted_structural_hints"]["structured_rerank_coverage"] == 0.0
    assert report["modes"]["predicted_hybrid"] == report["modes"]["bm25"]
    assert (tmp_path / "retrieval_report.json").is_file()


def test_relation_grounding_evaluation_uses_live_options_without_oracle_ranking(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    memory_db, _, _ = _build_fixture_memory(compact_databases, tmp_path)
    _, runtime = compact_databases
    row = _execution_row(
        sample_id="dev-direct",
        parent_id="dev-direct",
        question="Which Gamma place has a direct score below 10?",
        entity="m.c",
        relation="stats.direct",
        value="10",
        split="dev",
    )
    source = tmp_path / "dev-grounding.jsonl"
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = evaluate_relation_grounding(
        GroundingEvaluationOptions(
            runtime_db=str(runtime),
            memory_db=str(memory_db),
            queries=(str(source),),
            output=str(tmp_path / "grounding-report.json"),
            top_k=(1, 5),
            candidate_pool=20,
        )
    )
    assert report["evaluation_protocol"] == (
        "teacher_forced_source_sets_predicted_sketch_live_options"
    )
    assert report["uses_gold_relation_for_ranking"] is False
    assert report["slots"] == 1
    assert report["gold_option_coverage"] == 1.0
    assert report["live_gold_option_coverage"] == 1.0
    assert report["executable_gold_option_coverage"] == 1.0
    assert report["slot_relation_path_recall"]["1"] == 1.0


def test_relation_grounding_separates_schema_optional_time_relation(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    memory_db, _, _ = _build_fixture_memory(compact_databases, tmp_path)
    _, runtime = compact_databases
    row = _execution_row(
        sample_id="dev-optional",
        parent_id="dev-optional",
        question="Which Gamma place existed after 1900?",
        entity="m.c",
        relation="stats.direct",
        value="10",
        split="dev",
    )
    call = row["tool_plan"]["calls"][1]
    call.update(
        {
            "tool": "filter_by_time",
            "relation_path": ["radio.radio_program.final_broadcast"],
            "operator": ">",
            "value": "1900",
            "value_type": "date",
            "arguments": {
                "source_variable": "m.c",
                "allow_missing": True,
            },
        }
    )
    source = tmp_path / "optional-grounding.jsonl"
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = evaluate_relation_grounding(
        GroundingEvaluationOptions(
            runtime_db=str(runtime),
            memory_db=str(memory_db),
            queries=(str(source),),
            output=str(tmp_path / "optional-grounding-report.json"),
            top_k=(1, 5),
            candidate_pool=20,
        )
    )
    assert report["slots"] == 1
    assert report["live_gold_option_coverage"] == 0.0
    assert report["executable_gold_option_coverage"] == 1.0
    assert report["diagnostics"]["schema_optional_options"] == 1
