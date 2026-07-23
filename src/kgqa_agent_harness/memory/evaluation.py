from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
import time
from typing import Any

from ..agent import RuleBasedQueryAnalyzer
from .builder import _iter_jsonl, _operators, _pattern, _relation_paths
from .models import MemoryQuery, RetrievalEvaluationOptions, RetrievalHit
from .retriever import MemoryRetriever


LOGGER = logging.getLogger(__name__)


def _path_signatures(paths: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> set[tuple[tuple[str, ...], tuple[str, ...]]]:
    return {
        (
            tuple(str(value) for value in path.get("relations", []) if value),
            tuple(str(value) for value in path.get("directions", []) if value),
        )
        for path in paths
        if path.get("relations")
    }


def _hit_features(hit: RetrievalHit) -> tuple[str, set[str], set[str], set[tuple[tuple[str, ...], tuple[str, ...]]]]:
    example = hit.planner_example
    paths = list(example.get("relation_paths", []))
    relations = {
        str(relation)
        for path in paths
        for relation in path.get("relations", [])
        if relation
    }
    return (
        str(example.get("pattern", "")),
        {str(value) for value in example.get("operators", []) if value},
        relations,
        _path_signatures(paths),
    )


def _accumulate(
    totals: dict[str, Counter[str]],
    mode: str,
    hits: list[RetrievalHit],
    *,
    target_pattern: str,
    target_operators: set[str],
    target_relations: set[str],
    target_paths: set[tuple[tuple[str, ...], tuple[str, ...]]],
    top_ks: tuple[int, ...],
) -> None:
    counter = totals.setdefault(mode, Counter())
    counter["queries"] += 1
    first_path_rank = 0
    for rank, hit in enumerate(hits, 1):
        _, _, _, paths = _hit_features(hit)
        if target_paths & paths:
            first_path_rank = rank
            break
    if first_path_rank:
        counter["path_mrr"] += 1.0 / first_path_rank
    for k in top_ks:
        selected = hits[:k]
        features = [_hit_features(hit) for hit in selected]
        patterns = {value[0] for value in features}
        operators = set().union(*(value[1] for value in features)) if features else set()
        relations = set().union(*(value[2] for value in features)) if features else set()
        paths = set().union(*(value[3] for value in features)) if features else set()
        counter[f"pattern_recall@{k}"] += float(bool(target_pattern) and target_pattern in patterns)
        counter[f"operator_recall@{k}"] += (
            len(target_operators & operators) / len(target_operators) if target_operators else 1.0
        )
        counter[f"relation_recall@{k}"] += (
            len(target_relations & relations) / len(target_relations) if target_relations else 1.0
        )
        counter[f"relation_path_recall@{k}"] += float(bool(target_paths & paths))
        for hit in selected:
            counter[f"source:{hit.dataset}@{k}"] += 1


def _finalize(counter: Counter[str], top_ks: tuple[int, ...]) -> dict[str, Any]:
    queries = int(counter["queries"])
    output: dict[str, Any] = {
        "queries": queries,
        "mrr": counter["path_mrr"] / queries if queries else 0.0,
        "at_k": {},
    }
    for k in top_ks:
        output["at_k"][str(k)] = {
            "pattern_recall": counter[f"pattern_recall@{k}"] / queries if queries else 0.0,
            "operator_recall": counter[f"operator_recall@{k}"] / queries if queries else 0.0,
            "relation_recall": counter[f"relation_recall@{k}"] / queries if queries else 0.0,
            "relation_path_recall": counter[f"relation_path_recall@{k}"] / queries if queries else 0.0,
        }
        source_total = sum(
            value for key, value in counter.items() if key.startswith("source:") and key.endswith(f"@{k}")
        )
        output["at_k"][str(k)]["dataset_source_distribution"] = {
            key.removeprefix("source:").removesuffix(f"@{k}"): value / source_total
            for key, value in sorted(counter.items())
            if key.startswith("source:") and key.endswith(f"@{k}") and source_total
        }
    return output


def _accumulate_sketch_metrics(
    counter: Counter[str],
    *,
    predicted_pattern: str,
    predicted_operators: set[str],
    target_pattern: str,
    target_operators: set[str],
    retrieval_hints_used: bool,
    structured_rerank_applied: bool,
) -> None:
    counter["queries"] += 1
    counter["pattern_correct"] += float(predicted_pattern == target_pattern)
    counter["operator_true_positive"] += len(predicted_operators & target_operators)
    counter["operator_predicted"] += len(predicted_operators)
    counter["operator_target"] += len(target_operators)
    counter["retrieval_hints_used"] += int(retrieval_hints_used)
    counter["structured_rerank_applied"] += int(structured_rerank_applied)


def _finalize_sketch_metrics(counter: Counter[str]) -> dict[str, float | int]:
    queries = int(counter["queries"])
    true_positive = float(counter["operator_true_positive"])
    predicted = float(counter["operator_predicted"])
    target = float(counter["operator_target"])
    precision = true_positive / predicted if predicted else 1.0
    recall = true_positive / target if target else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "queries": queries,
        "pattern_accuracy": float(counter["pattern_correct"]) / queries if queries else 0.0,
        "operator_precision": precision,
        "operator_recall": recall,
        "operator_f1": f1,
        "retrieval_hint_coverage": (
            float(counter["retrieval_hints_used"]) / queries if queries else 0.0
        ),
        "structured_rerank_coverage": (
            float(counter["structured_rerank_applied"]) / queries if queries else 0.0
        ),
    }


def evaluate_memory_retrieval(options: RetrievalEvaluationOptions) -> dict[str, Any]:
    memory_db = Path(options.memory_db).expanduser().resolve()
    query_paths = tuple(Path(value).expanduser().resolve() for value in options.queries)
    output = Path(options.output).expanduser().resolve()
    for path in (memory_db, *query_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
    top_ks = tuple(sorted({int(value) for value in options.top_k if int(value) > 0}))
    if not top_ks:
        raise ValueError("at least one positive top-k value is required")
    if options.structural_hints not in {"predicted", "oracle", "both"}:
        raise ValueError("structural_hints must be predicted, oracle, or both")
    totals: dict[str, Counter[str]] = {}
    sketch_totals: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    processed = 0
    started = time.perf_counter()
    analyzer = RuleBasedQueryAnalyzer()
    with MemoryRetriever.open(memory_db) as retriever:
        for path in query_paths:
            for _, row in _iter_jsonl(path):
                if options.limit is not None and processed >= options.limit:
                    break
                plan = row.get("tool_plan")
                if not isinstance(plan, dict) or not plan.get("calls"):
                    skipped["missing_tool_plan"] += 1
                    continue
                if str(row.get("status", "success")) not in {"success", "gold_mismatch"}:
                    skipped["non_executable"] += 1
                    continue
                target_paths = _relation_paths(plan)
                target_relations = {
                    str(relation)
                    for item in target_paths
                    for relation in item.get("relations", [])
                    if relation
                }
                target_path_signatures = _path_signatures(target_paths)
                if not target_relations:
                    skipped["no_relations"] += 1
                    continue
                target_pattern = _pattern(plan)
                target_operators = set(_operators(plan))
                parent_id = str(row.get("parent_sample_id") or row.get("sample_id") or "")
                train_replay = str(row.get("split", "")) == "train"
                common = {
                    "question": str(row.get("question") or plan.get("question") or ""),
                    "dataset_filter": options.dataset_filter,
                    "exclude_parent_ids": (parent_id,) if train_replay else (),
                }
                bm25_query = MemoryQuery(**common)
                max_k = max(top_ks)
                coarse_hits = retriever.retrieve_coarse(
                    bm25_query,
                    top_k=max(options.candidate_pool, max_k),
                    candidate_pool=options.candidate_pool,
                    max_per_parent=0,
                )
                bm25_hits = retriever._select_hits(
                    coarse_hits, top_k=max_k, max_per_parent=1
                )
                _accumulate(
                    totals,
                    "bm25",
                    bm25_hits,
                    target_pattern=target_pattern,
                    target_operators=target_operators,
                    target_relations=target_relations,
                    target_paths=target_path_signatures,
                    top_ks=top_ks,
                )
                if options.structural_hints in {"predicted", "both"}:
                    sketch = analyzer.analyze(common["question"], memory_hits=coarse_hits)
                    predicted_operators = set(sketch.operator_hints())
                    retrieval_pattern, retrieval_operators = sketch.retrieval_hints()
                    # Pattern/operator predictions describe intent, but they do not
                    # identify a concrete Freebase neighborhood. Keep BM25 stable
                    # until inference supplies live topic types or observed relations.
                    # This prevents ungrounded sketch errors from changing retrieval.
                    structured_rerank_applied = False
                    _accumulate_sketch_metrics(
                        sketch_totals,
                        predicted_pattern=sketch.pattern,
                        predicted_operators=predicted_operators,
                        target_pattern=target_pattern,
                        target_operators=target_operators,
                        retrieval_hints_used=bool(retrieval_pattern or retrieval_operators),
                        structured_rerank_applied=structured_rerank_applied,
                    )
                    if structured_rerank_applied:
                        predicted_query = MemoryQuery(
                            **common,
                            pattern_hint=retrieval_pattern,
                            operator_hints=retrieval_operators,
                        )
                        predicted_hits = retriever.rerank_structured(
                            predicted_query,
                            coarse_hits,
                            top_k=max_k,
                            structural_candidate_pool=options.candidate_pool,
                            weights=options.weights,
                            allow_structural_backfill=False,
                        )
                    else:
                        predicted_hits = bm25_hits
                    _accumulate(
                        totals,
                        "predicted_hybrid",
                        predicted_hits,
                        target_pattern=target_pattern,
                        target_operators=target_operators,
                        target_relations=target_relations,
                        target_paths=target_path_signatures,
                        top_ks=top_ks,
                    )
                if options.structural_hints in {"oracle", "both"}:
                    oracle_query = MemoryQuery(
                        **common,
                        pattern_hint=target_pattern,
                        operator_hints=tuple(sorted(target_operators)),
                    )
                    oracle_hits = retriever.rerank_structured(
                        oracle_query,
                        coarse_hits,
                        top_k=max_k,
                        structural_candidate_pool=options.candidate_pool,
                        weights=options.weights,
                    )
                    _accumulate(
                        totals,
                        "oracle_hybrid",
                        oracle_hits,
                        target_pattern=target_pattern,
                        target_operators=target_operators,
                        target_relations=target_relations,
                        target_paths=target_path_signatures,
                        top_ks=top_ks,
                    )
                processed += 1
                if options.progress_every > 0 and processed % options.progress_every == 0:
                    LOGGER.info(
                        "[memory.evaluate] processed=%d skipped=%d elapsed=%.1fs",
                        processed,
                        sum(skipped.values()),
                        time.perf_counter() - started,
                    )
            if options.limit is not None and processed >= options.limit:
                break
    modes = {mode: _finalize(counter, top_ks) for mode, counter in totals.items()}
    k5 = "5" if 5 in top_ks else str(max(top_ks))
    bm25_path = modes.get("bm25", {}).get("at_k", {}).get(k5, {}).get("relation_path_recall", 0.0)
    primary_hybrid_mode = (
        "predicted_hybrid"
        if "predicted_hybrid" in modes
        else "oracle_hybrid"
    )
    hybrid_path = modes.get(primary_hybrid_mode, {}).get("at_k", {}).get(k5, {}).get("relation_path_recall", 0.0)
    report = {
        "memory_db": str(memory_db),
        "query_inputs": [str(path) for path in query_paths],
        "structural_hint_mode": options.structural_hints,
        "predicted_rerank_requires_live_grounding": True,
        "oracle_structural_hints_used": options.structural_hints in {"oracle", "both"},
        "predicted_structural_hints": (
            {"analyzer": analyzer.name, **_finalize_sketch_metrics(sketch_totals)}
            if options.structural_hints in {"predicted", "both"}
            else None
        ),
        "leave_one_parent_out_for_train": True,
        "processed": processed,
        "skipped": dict(skipped),
        "top_k": list(top_ks),
        "modes": modes,
        "primary_hybrid_mode": primary_hybrid_mode,
        "primary_hybrid_relation_path_recall_not_lower": hybrid_path >= bm25_path,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(output)
    return report
