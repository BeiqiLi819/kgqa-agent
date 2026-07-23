from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from .compiler import CompileError, compile_formal_query, compile_query_graph_to_tool_plan
from .datasets import iter_dataset_records, prepare_dataset_manifest
from .executor import ToolPlanExecutor
from .models import GoldAnswer, ToolPlan
from .store import CompactFreebaseStore


def _answer_dict(answer: GoldAnswer) -> dict[str, Any]:
    return asdict(answer)


def _fingerprint(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_plan_value(value: Any) -> Any:
    """Remove serialization-only defaults without changing executable semantics."""
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, item in value.items():
            canonical = _canonical_plan_value(item)
            if canonical is None or canonical == "" or canonical == [] or canonical == {}:
                continue
            output[str(key)] = canonical
        return output
    if isinstance(value, list):
        return [_canonical_plan_value(item) for item in value]
    return value


def _plan_fingerprint(row: dict[str, Any]) -> str:
    # Recompute from content instead of trusting a persisted fingerprint. This
    # keeps reuse safe when an older artifact was edited or produced by an
    # earlier fingerprint implementation.
    return _fingerprint(_canonical_plan_value(row.get("tool_plan") or {}))


def _gold_fingerprint(row: dict[str, Any]) -> str:
    return _fingerprint(row.get("gold_answers") or [])


def _load_successful_executions(
    paths: tuple[Path, ...],
) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in _iter_plan_rows(path):
            if str(row.get("status")) != "success" or not row.get("gold_answers"):
                continue
            execution = row.get("execution") or {}
            if str(execution.get("status", "success")) != "success":
                continue
            metrics = execution.get("metrics") or {}
            if float(metrics.get("exact_match", -1.0)) != 1.0:
                continue
            key = (
                str(row.get("dataset", "")),
                str(row.get("split", "")),
                str(row.get("sample_id", "")),
                _plan_fingerprint(row),
                _gold_fingerprint(row),
            )
            cache[key] = row
    return cache


def _load_invalidated_relations(paths: tuple[Path, ...]) -> set[str]:
    relations: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for section in ("additions", "removals"):
            for row in payload.get(section, []):
                relation = str(row.get("relation", ""))
                if relation:
                    relations.add(relation)
    return relations


def _plan_relations(row: dict[str, Any]) -> set[str]:
    relations: set[str] = set()
    for call in (row.get("tool_plan") or {}).get("calls", []):
        relations.update(str(value) for value in call.get("relation_path", []) if value)
        arguments = call.get("arguments") or {}
        relation = str(arguments.get("relation", ""))
        if relation:
            relations.add(relation)
    return relations


def compile_formal_dataset(
    *,
    manifest: Path,
    dataset: str,
    split: str,
    output: Path,
    limit: int | None = None,
    progress_every: int = 100,
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial_output = output.with_name(output.name + ".partial")
    counts: Counter[str] = Counter()
    formal_count = 0
    record_count = 0
    started = time.perf_counter()
    with partial_output.open("w", encoding="utf-8") as handle:
        for record in iter_dataset_records(manifest, dataset, split, view="offline_gold"):
            if limit is not None and record_count >= limit:
                break
            record_count += 1
            if not record.formal_queries:
                row = {
                    "status": "compile_unsupported",
                    "dataset": dataset,
                    "split": split,
                    "sample_id": record.sample_id,
                    "reason": "record has no gold formal query",
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[row["status"]] += 1
                continue
            for formal in record.formal_queries:
                formal_count += 1
                plan_id = formal.query_id or record.sample_id
                if "answers" in formal.metadata:
                    gold_answers = list(formal.metadata.get("answers") or [])
                    gold_source = "formal_query"
                else:
                    gold_answers = [_answer_dict(answer) for answer in record.answers]
                    gold_source = "record"
                gold_status = "available" if gold_answers else "unavailable"
                try:
                    graph = compile_formal_query(record, formal)
                    plan = compile_query_graph_to_tool_plan(graph)
                    row = {
                        "status": "success",
                        "dataset": dataset,
                        "split": split,
                        "sample_id": plan_id,
                        "parent_sample_id": record.sample_id,
                        "question": record.question,
                        "gold_answers": gold_answers,
                        "gold_status": gold_status,
                        "gold_source": gold_source,
                        "query_graph": graph.to_dict(),
                        "tool_plan": plan.to_dict(),
                    }
                    row["plan_fingerprint"] = _fingerprint(row["tool_plan"])
                except CompileError as exc:
                    row = {
                        **exc.to_dict(),
                        "dataset": dataset,
                        "split": split,
                        "sample_id": plan_id,
                        "parent_sample_id": record.sample_id,
                        "question": record.question,
                        "gold_answers": gold_answers,
                        "gold_status": gold_status,
                        "gold_source": gold_source,
                    }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[str(row["status"])] += 1
            if progress_every > 0 and record_count % progress_every == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"[compile] records={record_count} formal={formal_count} "
                    f"success={counts['success']} unsupported={formal_count-counts['success']} "
                    f"elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    partial_output.replace(output)
    elapsed = time.perf_counter() - started
    return {
        "dataset": dataset,
        "split": split,
        "records": record_count,
        "formal_queries": formal_count,
        "counts": dict(counts),
        "compile_rate": counts["success"] / formal_count if formal_count else 0.0,
        "elapsed_seconds": round(elapsed, 3),
        "output": str(output.resolve()),
    }


def _normalize_answer(value: str) -> str:
    normalized = " ".join(str(value).casefold().strip().split())
    date_time = re.fullmatch(r"(-?\d{4}-\d{2}-\d{2})[t ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?", normalized)
    return date_time.group(1) if date_time else normalized


def _score(predicted: list[str], gold_rows: list[dict[str, Any]]) -> dict[str, float]:
    predicted_set = {_normalize_answer(value) for value in predicted if str(value)}
    gold_set = {
        _normalize_answer(str(row.get("value") or row.get("answer_id") or row.get("answer") or ""))
        for row in gold_rows
        if row.get("value") or row.get("answer_id") or row.get("answer")
    }
    if not gold_set:
        return {}
    overlap = len(predicted_set & gold_set)
    precision = overlap / len(predicted_set) if predicted_set else 0.0
    recall = overlap / len(gold_set)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": float(predicted_set == gold_set),
    }


def _operator_signature(source: dict[str, Any]) -> str:
    if source.get("status") != "success":
        return str(source.get("status", "compile_unsupported"))
    tools = [str(call.get("tool", "")) for call in source.get("tool_plan", {}).get("calls", [])]
    for tool in (
        "group_count_filter",
        "count",
        "argmax",
        "argmin",
        "union",
        "filter_by_time",
        "expand_literal",
        "filter_by_entity",
        "filter_by_type",
    ):
        if tool in tools:
            return tool
    return "chain"


def _iter_plan_rows(plans: Path):
    with plans.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {plans}:{line_number}: {exc}") from exc


def _execution_rows(
    plans: Path,
    *,
    stratify_operators: bool,
    limit: int | None = None,
):
    if not stratify_operators:
        return _iter_plan_rows(plans)
    if limit is None:
        raise ValueError("--stratify-operators requires --limit")
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in _iter_plan_rows(plans):
        if row.get("status") != "success" or not row.get("gold_answers"):
            continue
        bucket = buckets.setdefault(_operator_signature(row), [])
        if len(bucket) < limit:
            bucket.append(row)
    ordered: list[dict[str, Any]] = []
    while buckets:
        for signature in list(buckets):
            bucket = buckets[signature]
            ordered.append(bucket.pop(0))
            if not bucket:
                del buckets[signature]
    return ordered[:limit]


def execute_formal_plans(
    *,
    runtime_db: Path,
    plans: Path,
    output: Path,
    report: Path,
    resume: bool = False,
    limit: int | None = None,
    timeout_ms: int = 30_000,
    progress_every: int = 10,
    stratify_operators: bool = False,
    reuse_success_from: tuple[Path, ...] = (),
    reuse_invalidation_from: tuple[Path, ...] = (),
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    partial_output = output.with_name(output.name + ".partial")
    resume_paths = tuple(
        path for path in (output, partial_output) if resume and path.is_file()
    )
    resume_cache = _load_successful_executions(resume_paths)
    external_success_cache = _load_successful_executions(reuse_success_from)
    counts: Counter[str] = Counter()
    metric_totals: Counter[str] = Counter()
    metric_samples = 0
    processed = 0
    selected = 0
    skipped_resume = 0
    reused_success = 0
    executed_plans = 0
    invalidated_cached_success = 0
    invalidated_relations = _load_invalidated_relations(reuse_invalidation_from)
    started = time.perf_counter()
    with CompactFreebaseStore(runtime_db) as store, partial_output.open("w", encoding="utf-8") as handle:
        executor = ToolPlanExecutor(store, timeout_ms=timeout_ms)
        for source in _execution_rows(
            plans,
            stratify_operators=stratify_operators,
            limit=limit,
        ):
            if limit is not None and selected >= limit:
                break
            selected += 1
            sample_id = str(source.get("sample_id", ""))
            processed += 1
            if source.get("status") != "success":
                row = dict(source)
                row["execution_status"] = "not_executed"
                status = str(source.get("status", "compile_unsupported"))
            else:
                reuse_key = (
                    str(source.get("dataset", "")),
                    str(source.get("split", "")),
                    sample_id,
                    _plan_fingerprint(source),
                    _gold_fingerprint(source),
                )
                cached = resume_cache.get(reuse_key)
                resumed = cached is not None
                if cached is None:
                    cached = external_success_cache.get(reuse_key)
                if cached is not None and _plan_relations(source) & invalidated_relations:
                    cached = None
                    resumed = False
                    invalidated_cached_success += 1
                if cached is not None:
                    row = {
                        **cached,
                        "parent_sample_id": source.get("parent_sample_id"),
                        "question": source.get("question"),
                        "gold_answers": source.get("gold_answers", []),
                        "gold_status": source.get("gold_status", "available"),
                        "tool_plan": source.get("tool_plan"),
                        "plan_fingerprint": _plan_fingerprint(source),
                        "reused_execution": True,
                    }
                    status = "success"
                    reused_success += 1
                    if resumed:
                        skipped_resume += 1
                else:
                    plan = ToolPlan.from_dict(source["tool_plan"])
                    executed_plans += 1
                    result = executor.execute(plan)
                    metrics = _score(result.answers, list(source.get("gold_answers", [])))
                    status = result.status
                    if status == "success" and metrics and metrics["exact_match"] == 0.0:
                        status = "gold_mismatch"
                    result.status = status
                    result.metrics = metrics
                    row = {
                        "dataset": source.get("dataset"),
                        "split": source.get("split"),
                        "sample_id": sample_id,
                        "parent_sample_id": source.get("parent_sample_id"),
                        "question": source.get("question"),
                        "gold_answers": source.get("gold_answers", []),
                        "gold_status": source.get(
                            "gold_status",
                            "available" if source.get("gold_answers") else "unavailable",
                        ),
                        "evaluation_status": (
                            "evaluated" if source.get("gold_answers") else "gold_unavailable"
                        ),
                        "tool_plan": source.get("tool_plan"),
                        "plan_fingerprint": _plan_fingerprint(source),
                        "execution": result.to_dict(),
                        "status": status,
                        "reused_execution": False,
                    }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            counts[status] += 1
            if progress_every > 0 and processed % progress_every == 0:
                print(
                    f"[execute] processed={processed} success={counts['success']} "
                    f"mismatch={counts['gold_mismatch']} empty={counts['execution_empty']} "
                    f"timeout={counts['execution_timeout']} reused={reused_success} "
                    f"elapsed={time.perf_counter()-started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    partial_output.replace(output)
    summary = summarize_execution_file(output)
    summary.update(
        {
            "processed_this_run": processed,
            "selected_this_run": selected,
            "skipped_resume": skipped_resume,
            "reused_success": reused_success,
            "executed_this_run": executed_plans,
            "not_executed_this_run": processed - reused_success - executed_plans,
            "reuse_success_from": [str(path.resolve()) for path in reuse_success_from],
            "reuse_invalidation_from": [
                str(path.resolve()) for path in reuse_invalidation_from
            ],
            "invalidated_relation_count": len(invalidated_relations),
            "invalidated_cached_success": invalidated_cached_success,
            "elapsed_seconds_this_run": round(time.perf_counter() - started, 3),
            "stratified_operators": stratify_operators,
            "plans": str(plans.resolve()),
            "output": str(output.resolve()),
        }
    )
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _answer_values(rows: list[dict[str, Any]]) -> set[str]:
    return {
        _normalize_answer(str(row.get("value") or row.get("answer_id") or row.get("answer") or ""))
        for row in rows
        if row.get("value") or row.get("answer_id") or row.get("answer")
    }


def summarize_execution_file(path: Path) -> dict[str, Any]:
    status_counts: Counter[str] = Counter()
    metric_totals: Counter[str] = Counter()
    metric_samples = 0
    plan_answer_found = 0
    plan_exact = 0
    formal_plans = 0
    questions: dict[str, dict[str, Any]] = {}
    dataset = ""
    split = ""
    for row in _iter_plan_rows(path):
        formal_plans += 1
        dataset = dataset or str(row.get("dataset", ""))
        split = split or str(row.get("split", ""))
        status_counts[str(row.get("status", "unknown"))] += 1
        parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
        question = questions.setdefault(parent_id, {"gold": set(), "predicted": set(), "statuses": []})
        question["gold"].update(_answer_values(list(row.get("gold_answers", []))))
        execution = row.get("execution") or {}
        predicted = {
            _normalize_answer(str(value)) for value in execution.get("answers", []) if str(value)
        }
        question["predicted"].update(predicted)
        question["statuses"].append(str(row.get("status", "unknown")))
        metrics = execution.get("metrics") or {}
        if metrics:
            metric_samples += 1
            for key in ("precision", "recall", "f1", "exact_match"):
                metric_totals[key] += float(metrics.get(key, 0.0))
            plan_answer_found += int(float(metrics.get("recall", 0.0)) > 0.0)
            plan_exact += int(float(metrics.get("exact_match", 0.0)) == 1.0)

    evaluated_questions = 0
    question_answer_found = 0
    question_all_gold_found = 0
    question_exact = 0
    question_precision_total = 0.0
    question_recall_total = 0.0
    question_f1_total = 0.0
    for values in questions.values():
        gold = values["gold"]
        predicted = values["predicted"]
        if not gold:
            continue
        evaluated_questions += 1
        overlap = len(gold & predicted)
        precision = overlap / len(predicted) if predicted else 0.0
        recall = overlap / len(gold)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        question_answer_found += int(overlap > 0)
        question_all_gold_found += int(gold <= predicted)
        question_exact += int(gold == predicted)
        question_precision_total += precision
        question_recall_total += recall
        question_f1_total += f1
    return {
        "path": str(path.resolve()),
        "dataset": dataset,
        "split": split,
        "formal_plans": formal_plans,
        "questions": len(questions),
        "status_counts": dict(status_counts),
        "plan_level": {
            "evaluated": metric_samples,
            "answer_found": plan_answer_found,
            "answer_found_rate": plan_answer_found / metric_samples if metric_samples else 0.0,
            "exact_match": plan_exact,
            "exact_match_rate": plan_exact / metric_samples if metric_samples else 0.0,
            "mean_metrics": {
                key: metric_totals[key] / metric_samples for key in metric_totals
            } if metric_samples else {},
        },
        "question_level": {
            "evaluated": evaluated_questions,
            "answer_found": question_answer_found,
            "answer_found_rate": question_answer_found / evaluated_questions if evaluated_questions else 0.0,
            "all_gold_found": question_all_gold_found,
            "all_gold_found_rate": question_all_gold_found / evaluated_questions if evaluated_questions else 0.0,
            "exact_match": question_exact,
            "exact_match_rate": question_exact / evaluated_questions if evaluated_questions else 0.0,
            "mean_precision": question_precision_total / evaluated_questions if evaluated_questions else 0.0,
            "mean_recall": question_recall_total / evaluated_questions if evaluated_questions else 0.0,
            "mean_f1": question_f1_total / evaluated_questions if evaluated_questions else 0.0,
        },
    }


def summarize_formal_executions(executions: list[Path], output: Path) -> dict[str, Any]:
    reports = [summarize_execution_file(path) for path in executions]
    overall_evaluated = sum(report["question_level"]["evaluated"] for report in reports)
    overall_found = sum(report["question_level"]["answer_found"] for report in reports)
    overall_all_gold = sum(report["question_level"]["all_gold_found"] for report in reports)
    overall_exact = sum(report["question_level"]["exact_match"] for report in reports)
    summary = {
        "splits": reports,
        "overall_question_level": {
            "evaluated": overall_evaluated,
            "answer_found": overall_found,
            "answer_found_rate": overall_found / overall_evaluated if overall_evaluated else 0.0,
            "all_gold_found": overall_all_gold,
            "all_gold_found_rate": overall_all_gold / overall_evaluated if overall_evaluated else 0.0,
            "exact_match": overall_exact,
            "exact_match_rate": overall_exact / overall_evaluated if overall_evaluated else 0.0,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
