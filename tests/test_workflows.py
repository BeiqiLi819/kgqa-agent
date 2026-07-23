from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from kgqa_agent_harness.models import ToolCall, ToolPlan
from kgqa_agent_harness.workflows import (
    _execution_rows,
    _load_invalidated_relations,
    _plan_fingerprint,
    _plan_relations,
    execute_formal_plans,
    summarize_execution_file,
)


def _seed_plan(entity_id: str) -> dict:
    return ToolPlan(
        dataset="cwq",
        split="train",
        sample_id="q1",
        question="Which entity?",
        calls=[
            ToolCall(
                call_id="c0",
                tool="seed_entity",
                inputs=(),
                output="s0",
                arguments={"variable": "?x", "value": entity_id},
            ),
            ToolCall(
                call_id="c1",
                tool="project",
                inputs=("s0",),
                output="s1",
                arguments={"answer_variables": ["?x"], "distinct": True},
            ),
        ],
        projection=["?x"],
    ).to_dict()


def _execution_cache_row(plan: dict) -> dict:
    return {
        "dataset": "cwq",
        "split": "train",
        "sample_id": "q1",
        "parent_sample_id": "q1",
        "question": "Which entity?",
        "status": "success",
        "gold_answers": [{"value": "m.b"}],
        "tool_plan": plan,
        "execution": {
            "status": "success",
            "answers": ["m.b"],
            "metrics": {
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "exact_match": 1.0,
            },
        },
    }


def test_plan_fingerprint_ignores_new_empty_ir_defaults() -> None:
    old_plan = _seed_plan("m.b")
    old_plan["query_graph"] = {"answer_slots": ["?x"], "ordering": []}
    new_plan = deepcopy(old_plan)
    new_plan["query_graph"]["group_by"] = []
    new_plan["query_graph"]["having_constraints"] = []

    assert _plan_fingerprint({"tool_plan": old_plan}) == _plan_fingerprint(
        {"tool_plan": new_plan}
    )

    new_plan["query_graph"]["group_by"] = ["?x"]
    assert _plan_fingerprint({"tool_plan": old_plan}) != _plan_fingerprint(
        {"tool_plan": new_plan}
    )


def test_execute_formal_reuses_only_identical_success(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    plan = _seed_plan("m.b")
    plans = tmp_path / "plans.jsonl"
    previous = tmp_path / "previous.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    source = {
        "dataset": "cwq",
        "split": "train",
        "sample_id": "q1",
        "parent_sample_id": "q1",
        "question": "Which entity?",
        "status": "success",
        "gold_answers": [{"value": "m.b"}],
        "tool_plan": plan,
    }
    plans.write_text(json.dumps(source) + "\n", encoding="utf-8")
    previous.write_text(json.dumps(_execution_cache_row(plan)) + "\n", encoding="utf-8")

    report = execute_formal_plans(
        runtime_db=runtime,
        plans=plans,
        output=output,
        report=report_path,
        reuse_success_from=(previous,),
    )

    row = json.loads(output.read_text(encoding="utf-8"))
    assert report["reused_success"] == 1
    assert report["executed_this_run"] == 0
    assert row["reused_execution"] is True
    assert row["execution"]["answers"] == ["m.b"]


def test_execute_formal_accepts_multiple_success_caches(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    plan = _seed_plan("m.b")
    plans = tmp_path / "plans.jsonl"
    unrelated = tmp_path / "unrelated.jsonl"
    matching = tmp_path / "matching.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    source = {
        "dataset": "cwq",
        "split": "train",
        "sample_id": "q1",
        "parent_sample_id": "q1",
        "question": "Which entity?",
        "status": "success",
        "gold_answers": [{"value": "m.b"}],
        "tool_plan": plan,
    }
    plans.write_text(json.dumps(source) + "\n", encoding="utf-8")
    unrelated.write_text(
        json.dumps(_execution_cache_row(_seed_plan("m.c"))) + "\n", encoding="utf-8"
    )
    matching.write_text(json.dumps(_execution_cache_row(plan)) + "\n", encoding="utf-8")

    report = execute_formal_plans(
        runtime_db=runtime,
        plans=plans,
        output=output,
        report=report_path,
        reuse_success_from=(unrelated, matching),
    )

    assert report["reused_success"] == 1
    assert report["executed_this_run"] == 0


def test_execute_formal_reruns_when_compiled_plan_changes(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    old_plan = _seed_plan("m.b")
    changed_plan = _seed_plan("m.c")
    plans = tmp_path / "plans.jsonl"
    previous = tmp_path / "previous.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    source = {
        "dataset": "cwq",
        "split": "train",
        "sample_id": "q1",
        "parent_sample_id": "q1",
        "question": "Which entity?",
        "status": "success",
        "gold_answers": [{"value": "m.b"}],
        "tool_plan": changed_plan,
    }
    plans.write_text(json.dumps(source) + "\n", encoding="utf-8")
    previous.write_text(json.dumps(_execution_cache_row(old_plan)) + "\n", encoding="utf-8")

    report = execute_formal_plans(
        runtime_db=runtime,
        plans=plans,
        output=output,
        report=report_path,
        reuse_success_from=(previous,),
    )

    row = json.loads(output.read_text(encoding="utf-8"))
    assert report["reused_success"] == 0
    assert report["executed_this_run"] == 1
    assert row["reused_execution"] is False
    assert row["status"] == "gold_mismatch"


def test_execute_formal_resume_reuses_only_exact_success(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    plan = _seed_plan("m.b")
    plans = tmp_path / "plans.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    source = {
        "dataset": "cwq",
        "split": "train",
        "sample_id": "q1",
        "parent_sample_id": "q1",
        "question": "Which entity?",
        "status": "success",
        "gold_answers": [{"value": "m.b"}],
        "tool_plan": plan,
    }
    plans.write_text(json.dumps(source) + "\n", encoding="utf-8")
    output.write_text(json.dumps(_execution_cache_row(plan)) + "\n", encoding="utf-8")

    report = execute_formal_plans(
        runtime_db=runtime,
        plans=plans,
        output=output,
        report=report_path,
        resume=True,
    )

    rows = output.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    assert report["skipped_resume"] == 1
    assert report["reused_success"] == 1
    assert report["executed_this_run"] == 0


def test_execute_formal_resume_reruns_previous_failure(
    compact_databases: tuple[Path, Path], tmp_path: Path
) -> None:
    _, runtime = compact_databases
    plan = _seed_plan("m.b")
    plans = tmp_path / "plans.jsonl"
    output = tmp_path / "output.jsonl"
    report_path = tmp_path / "report.json"
    source = {
        "dataset": "cwq",
        "split": "train",
        "sample_id": "q1",
        "parent_sample_id": "q1",
        "question": "Which entity?",
        "status": "success",
        "gold_answers": [{"value": "m.b"}],
        "tool_plan": plan,
    }
    failed = {**source, "status": "execution_empty", "execution": {"status": "execution_empty"}}
    plans.write_text(json.dumps(source) + "\n", encoding="utf-8")
    output.write_text(json.dumps(failed) + "\n", encoding="utf-8")

    report = execute_formal_plans(
        runtime_db=runtime,
        plans=plans,
        output=output,
        report=report_path,
        resume=True,
    )

    row = json.loads(output.read_text(encoding="utf-8"))
    assert report["skipped_resume"] == 0
    assert report["executed_this_run"] == 1
    assert row["status"] == "success"
    assert row["execution"]["answers"] == ["m.b"]


def test_relation_delta_invalidates_only_plans_using_changed_relations(tmp_path: Path) -> None:
    delta = tmp_path / "delta.json"
    delta.write_text(
        json.dumps(
            {
                "additions": [
                    {"kind": "entity_edge", "relation": "stats.population"}
                ],
                "removals": [
                    {"kind": "literal_edge", "relation": "stats.capacity"}
                ],
            }
        ),
        encoding="utf-8",
    )
    plan = _seed_plan("m.b")
    plan["calls"][0]["relation_path"] = ["location.contains"]
    plan["calls"][1]["arguments"]["relation"] = "stats.population"

    invalidated = _load_invalidated_relations((delta,))

    assert invalidated == {"stats.population", "stats.capacity"}
    assert _plan_relations({"tool_plan": plan}) & invalidated == {"stats.population"}


def test_operator_stratification_round_robins_successful_plans(tmp_path: Path) -> None:
    plans = tmp_path / "plans.jsonl"
    rows = [
        {"status": "success", "sample_id": "chain-1", "gold_answers": [{"value": "1"}], "tool_plan": {"calls": [{"tool": "expand_forward"}]}},
        {"status": "success", "sample_id": "chain-2", "gold_answers": [{"value": "2"}], "tool_plan": {"calls": [{"tool": "expand_reverse"}]}},
        {"status": "success", "sample_id": "count-1", "gold_answers": [{"value": "1"}], "tool_plan": {"calls": [{"tool": "count"}]}},
        {"status": "success", "sample_id": "count-2", "gold_answers": [{"value": "2"}], "tool_plan": {"calls": [{"tool": "count"}]}},
        {"status": "success", "sample_id": "union-1", "gold_answers": [{"value": "1"}], "tool_plan": {"calls": [{"tool": "union"}]}},
        {"status": "success", "sample_id": "empty-gold", "gold_answers": [], "tool_plan": {"calls": [{"tool": "argmax"}]}},
        {"status": "compile_unsupported", "sample_id": "bad"},
    ]
    plans.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    selected = _execution_rows(plans, stratify_operators=True, limit=5)

    assert [row["sample_id"] for row in selected] == [
        "chain-1",
        "count-1",
        "union-1",
        "chain-2",
        "count-2",
    ]


def test_operator_stratification_limit_is_total_subset_size(tmp_path: Path) -> None:
    plans = tmp_path / "plans.jsonl"
    rows = [
        {"status": "success", "sample_id": "chain-1", "gold_answers": [{"value": "1"}], "tool_plan": {"calls": [{"tool": "expand_forward"}]}},
        {"status": "success", "sample_id": "chain-2", "gold_answers": [{"value": "2"}], "tool_plan": {"calls": [{"tool": "expand_forward"}]}},
        {"status": "success", "sample_id": "union-1", "gold_answers": [{"value": "3"}], "tool_plan": {"calls": [{"tool": "union"}]}},
        {"status": "success", "sample_id": "union-2", "gold_answers": [{"value": "4"}], "tool_plan": {"calls": [{"tool": "union"}]}},
    ]
    plans.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    selected = _execution_rows(plans, stratify_operators=True, limit=3)

    assert [row["sample_id"] for row in selected] == ["chain-1", "union-1", "chain-2"]


def test_execution_summary_merges_multiple_plans_by_parent_question(tmp_path: Path) -> None:
    execution = tmp_path / "execution.jsonl"
    rows = [
        {
            "dataset": "webqsp",
            "split": "train",
            "sample_id": "q1.p0",
            "parent_sample_id": "q1",
            "status": "success",
            "gold_answers": [{"value": "m.a"}],
            "execution": {
                "answers": ["m.a"],
                "metrics": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0},
            },
        },
        {
            "dataset": "webqsp",
            "split": "train",
            "sample_id": "q1.p1",
            "parent_sample_id": "q1",
            "status": "gold_mismatch",
            "gold_answers": [{"value": "m.b"}],
            "execution": {
                "answers": ["m.c"],
                "metrics": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": 0.0},
            },
        },
        {
            "dataset": "webqsp",
            "split": "train",
            "sample_id": "q2.p0",
            "parent_sample_id": "q2",
            "status": "compile_unsupported",
            "gold_answers": [{"value": "m.d"}],
            "execution_status": "not_executed",
        },
    ]
    execution.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    report = summarize_execution_file(execution)

    assert report["formal_plans"] == 3
    assert report["plan_level"]["answer_found"] == 1
    assert report["question_level"] == {
        "evaluated": 2,
        "answer_found": 1,
        "answer_found_rate": 0.5,
        "all_gold_found": 0,
        "all_gold_found_rate": 0.0,
        "exact_match": 0,
        "exact_match_rate": 0.0,
        "mean_precision": 0.25,
        "mean_recall": 0.25,
        "mean_f1": 0.25,
    }
