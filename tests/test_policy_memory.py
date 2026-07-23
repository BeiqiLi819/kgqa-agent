from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import yaml

from kgqa_agent_harness.memory import TrustedMemoryBuildOptions, build_trusted_memory
from kgqa_agent_harness.policy import (
    AgentStateSignature,
    JointActionEvaluationOptions,
    OperationSketchEvaluationOptions,
    PolicyMemoryBuildOptions,
    PolicyOptionRepairOptions,
    PolicyMemoryRetriever,
    build_policy_memory,
    evaluate_joint_action,
    evaluate_operation_sketch,
    repair_policy_memory_options,
)
from kgqa_agent_harness.policy.builder import (
    _schema_literal_options_for_type,
    _schema_options_for_source_types,
)
from kgqa_agent_harness.store import CompactFreebaseStore
from kgqa_agent_harness.workflows import _plan_fingerprint


def _plan(sample_id: str, split: str, question: str) -> dict:
    entity = "m.c"
    relation = "stats.direct"
    graph = {
        "dataset": "cwq",
        "split": split,
        "sample_id": sample_id,
        "question": question,
        "nodes": [
            {
                "node_id": entity,
                "kind": "entity",
                "value": entity,
                "value_type": "",
                "label": "Gamma",
                "roles": ["anchor", "answer"],
            },
            {
                "node_id": "?value",
                "kind": "literal",
                "value": "11",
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
                "value": "11",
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
        "source_formal": "SELECT ?x WHERE { ... }",
        "metadata": {},
    }
    return {
        "dataset": "cwq",
        "split": split,
        "sample_id": sample_id,
        "question": question,
        "calls": [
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
                "tool": "expand_literal",
                "inputs": ["slot_0"],
                "output": "slot_1",
                "relation_path": [relation],
                "directions": ["forward"],
                "operator": "<",
                "value": "11",
                "value_type": "number",
                "arguments": {
                    "source_variable": entity,
                    "target_variable": "?value",
                    "literal_value": "11",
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
        ],
        "projection": [entity],
        "distinct": True,
        "query_graph": graph,
        "metadata": {"parent_sample_id": sample_id},
    }


def _execution(sample_id: str, split: str, question: str) -> dict:
    plan = _plan(sample_id, split, question)
    row = {
        "dataset": "cwq",
        "split": split,
        "sample_id": sample_id,
        "parent_sample_id": sample_id,
        "question": question,
        "gold_answers": [{"value": "m.c", "kind": "entity", "label": "Gamma"}],
        "tool_plan": plan,
        "execution": {
            "status": "success",
            "answers": ["m.c"],
            "answer_labels": ["Gamma"],
            "bindings": [{"m.c": "m.c", "?value": "10"}],
            "proof_bundles": [],
            "trace": [
                {
                    "call_id": call["call_id"],
                    "tool": call["tool"],
                    "input_count": 0 if index == 0 else 1,
                    "output_count": 1,
                    "elapsed_ms": 0.1,
                    "status": "success",
                    "samples": [],
                    "error": "",
                }
                for index, call in enumerate(plan["calls"])
            ],
            "metrics": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0},
        },
        "status": "success",
        "gold_status": "available",
    }
    row["plan_fingerprint"] = _plan_fingerprint(row)
    return row


def _artifacts(
    compact_databases: tuple[Path, Path],
    tmp_path: Path,
    *,
    include_train_execution: bool = False,
    trace_output_count: int = 1,
    live_observation_max_sources: int = 10_000,
) -> tuple[Path, Path, Path, Path] | tuple[Path, Path, Path, Path, Path]:
    _, runtime = compact_databases
    question = "Which Gamma place has a direct score below 11?"
    train_data = tmp_path / "cwq_train.json"
    dev_data = tmp_path / "cwq_dev.json"
    train_data.write_text(
        json.dumps([{"ID": "train-1", "question": question, "answers": []}]),
        encoding="utf-8",
    )
    dev_data.write_text(
        json.dumps([{"ID": "dev-1", "question": question, "answers": []}]),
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
                            "role": "train",
                            "path": str(train_data),
                            "format": "cwq",
                            "formal_query_access": True,
                        },
                        "dev": {
                            "role": "validation",
                            "path": str(dev_data),
                            "format": "cwq",
                            "formal_query_access": True,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    train_execution = tmp_path / "train.jsonl"
    dev_execution = tmp_path / "dev.jsonl"
    train_row = _execution("train-1", "train", question)
    if trace_output_count != 1:
        train_row["execution"]["trace"][1]["output_count"] = trace_output_count
        train_row["execution"]["trace"][2]["input_count"] = trace_output_count
    train_execution.write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    dev_execution.write_text(
        json.dumps(_execution("dev-1", "dev", question)) + "\n", encoding="utf-8"
    )
    trusted = tmp_path / "trusted"
    build_trusted_memory(
        TrustedMemoryBuildOptions(
            manifest=str(manifest),
            runtime_db=str(runtime),
            executions=(str(train_execution),),
            output_dir=str(trusted),
            expected_episode_count=1,
        )
    )
    policy = tmp_path / "policy"
    build_policy_memory(
        PolicyMemoryBuildOptions(
            trusted_memory=str(trusted / "memory.sqlite"),
            runtime_db=str(runtime),
            executions=(str(train_execution),),
            output_dir=str(policy),
            live_observation_max_sources=live_observation_max_sources,
        )
    )
    result = (manifest, runtime, policy, dev_execution)
    return (*result, train_execution) if include_train_execution else result


def test_policy_builder_replays_trusted_plan_and_keeps_relation_out_of_sketch(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, _, policy, _ = _artifacts(compact_databases, tmp_path)
    report = json.loads((policy / "build_report.json").read_text(encoding="utf-8"))
    assert report["counts"]["accepted_plans"] == 1
    assert report["counts"]["steps"] == 1
    assert report["counts"].get("replay_errors", 0) == 0
    assert report["schema_version"] == "2"
    plan = json.loads((policy / "plan_episodes.jsonl").read_text().splitlines()[0])
    step = json.loads((policy / "step_episodes.jsonl").read_text().splitlines()[0])
    assert "Gamma" not in json.dumps(plan)
    assert "m.c" not in json.dumps(plan)
    assert '"11"' not in json.dumps(plan)
    assert "stats.direct" not in json.dumps(plan["sketch"])
    planner_payload = json.dumps(plan["sketch"])
    assert "Gamma" not in planner_payload
    assert "m.c" not in planner_payload
    assert '"11"' not in planner_payload
    assert "$ENTITY_0" in planner_payload
    assert step["action"]["relation_path"] == ["stats.direct"]
    assert step["gold_option_provenance"] == "live_edge_option"
    assert step["input_arity"] == 1
    assert step["source_kinds"] == ["entity"]
    # A state with mixed live entity/literal options is direct; candidate-level
    # output-kind features distinguish the literal action without gold leakage.
    assert step["decision_stage"] == "direct"

    connection = sqlite3.connect(policy / "policy_memory.sqlite")
    try:
        option_count = int(connection.execute("SELECT COUNT(*) FROM state_option").fetchone()[0])
        recorded_count = int(
            connection.execute(
                "SELECT SUM(observed_option_count) FROM step_episode"
            ).fetchone()[0]
        )
    finally:
        connection.close()
    assert option_count == recorded_count

    with PolicyMemoryRetriever.open(policy / "policy_memory.sqlite") as retriever:
        plans = retriever.retrieve_plans("Gamma direct score below", top_k=3)
        state = AgentStateSignature.from_dict(step["state"])
        steps = retriever.retrieve_steps("Gamma direct score below", state, top_k=3)
    assert plans and plans[0].sketch.pattern == "constraint_filter"
    assert steps and steps[0].action.relation_path == ("stats.direct",)


def test_policy_builder_reuses_verified_trace_after_large_intermediate_result(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, _, policy, _ = _artifacts(
        compact_databases,
        tmp_path,
        trace_output_count=20,
        live_observation_max_sources=10,
    )
    report = json.loads((policy / "build_report.json").read_text(encoding="utf-8"))
    assert report["counts"]["accepted_plans"] == 1
    assert report["counts"]["symbolic_trace_reused_plans"] == 1
    assert report["counts"]["symbolic_trace_reused_calls"] == 2
    assert report["verified_trace_reuse"]["materialization_threshold"] == 10
    step = json.loads((policy / "step_episodes.jsonl").read_text().splitlines()[0])
    assert step["postcondition"]["output_cardinality"] == "11-100"


def test_schema_options_use_universal_type_membership_as_safe_supertype(
    compact_databases: tuple[Path, Path]
) -> None:
    truth, runtime = compact_databases
    connection = sqlite3.connect(truth)
    connection.executemany(
        "INSERT INTO type_schema VALUES (?,?,?,?,?)",
        [
            (4, "sports.specific_player", "Specific player", "specific player", 0),
            (5, "people.person", "Person", "person", 0),
        ],
    )
    connection.execute("INSERT INTO node VALUES (6,'m.player','entity')")
    connection.executemany("INSERT INTO entity_type VALUES (?,?)", [(6, 4), (6, 5)])
    connection.execute(
        "INSERT INTO relation_schema VALUES (7,'people.person.height_meters',"
        "'height','height','people.person','type.float','','',0)"
    )
    connection.execute(
        "INSERT INTO literal_edge VALUES (4,6,7,'1.8','1.8',1.8,NULL,'type.float','')"
    )
    connection.execute("INSERT INTO relation_stats VALUES (7,0,1)")
    connection.commit()
    connection.close()
    connection = sqlite3.connect(runtime)
    connection.execute("INSERT INTO relation_stats VALUES (7,0,1)")
    connection.commit()
    connection.close()

    with CompactFreebaseStore(runtime) as store:
        exact = _schema_options_for_source_types(
            store, ("sports.specific_player",)
        )
        compatible = _schema_options_for_source_types(
            store,
            ("sports.specific_player",),
            include_empirical_supertypes=True,
        )
    assert "people.person.height_meters" not in {
        relation for option in exact for relation in option.relation_path
    }
    assert "people.person.height_meters" in {
        relation for option in compatible for relation in option.relation_path
    }

    with CompactFreebaseStore(runtime) as store:
        literal_options = _schema_literal_options_for_type(
            store, "location.special_country"
        )
    assert (
        "stats.population",
        "measurement.value.number",
    ) in {option.relation_path for option in literal_options}


def test_policy_option_repair_is_dry_run_then_updates_missing_state(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime, policy, _ = _artifacts(compact_databases, tmp_path)
    policy_db = policy / "policy_memory.sqlite"
    connection = sqlite3.connect(policy_db)
    connection.row_factory = sqlite3.Row
    step = connection.execute(
        "SELECT step_pk,state_json FROM step_episode"
    ).fetchone()
    state = json.loads(str(step["state_json"]))
    state["source_types"] = ["location.special_country"]
    connection.execute("DELETE FROM state_option WHERE step_pk=?", (step["step_pk"],))
    connection.execute("DELETE FROM step_source_type WHERE step_pk=?", (step["step_pk"],))
    connection.execute(
        "INSERT INTO step_source_type VALUES (?,?)",
        (step["step_pk"], "location.special_country"),
    )
    connection.execute(
        "UPDATE step_episode SET state_json=?,observed_option_count=0,"
        "gold_option_provenance='missing_option' WHERE step_pk=?",
        (json.dumps(state), step["step_pk"]),
    )
    connection.commit()
    connection.close()

    dry_run = repair_policy_memory_options(
        PolicyOptionRepairOptions(
            policy_memory=str(policy_db), runtime_db=str(runtime)
        )
    )
    assert dry_run["missing_before"] == 1
    assert dry_run["repaired"] == 1
    connection = sqlite3.connect(policy_db)
    assert connection.execute(
        "SELECT gold_option_provenance FROM step_episode"
    ).fetchone()[0] == "missing_option"
    connection.close()

    applied = repair_policy_memory_options(
        PolicyOptionRepairOptions(
            policy_memory=str(policy_db), runtime_db=str(runtime), apply=True
        )
    )
    assert applied["repaired"] == 1
    assert applied["remaining_missing"] == 0
    connection = sqlite3.connect(policy_db)
    assert connection.execute(
        "SELECT gold_option_provenance FROM step_episode"
    ).fetchone()[0] == "schema_optional_option"
    assert connection.execute(
        "SELECT COUNT(*) FROM state_option WHERE is_gold=1"
    ).fetchone()[0] == 1
    connection.close()
    exported = json.loads((policy / "step_episodes.jsonl").read_text().splitlines()[0])
    assert exported["gold_option_provenance"] == "schema_optional_option"


def test_policy_phase_three_evaluators_use_predicted_sketch_and_live_options(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, runtime, policy, dev_execution = _artifacts(compact_databases, tmp_path)
    sketch_report = evaluate_operation_sketch(
        OperationSketchEvaluationOptions(
            manifest=str(manifest),
            policy_memory=str(policy / "policy_memory.sqlite"),
            queries=(str(dev_execution),),
            output=str(tmp_path / "sketch-report.json"),
            top_k=(1, 5),
            candidate_pool=20,
        )
    )
    assert sketch_report["questions"] == 1
    assert sketch_report["sketch_recall"]["1"] == 1.0

    action_report = evaluate_joint_action(
        JointActionEvaluationOptions(
            manifest=str(manifest),
            runtime_db=str(runtime),
            policy_memory=str(policy / "policy_memory.sqlite"),
            queries=(str(dev_execution),),
            output=str(tmp_path / "action-report.json"),
            top_k=(1, 5),
            candidate_pool=20,
            plan_top_k=5,
            step_memory_top_k=10,
        )
    )
    assert action_report["diagnostics"]["teacher_replay_errors"] == 0
    assert action_report["executable_action_option_coverage"] == 1.0
    assert action_report["joint_action_recall"]["1"] == 1.0
    assert action_report["full_plan_joint_recall"]["1"] == 1.0
