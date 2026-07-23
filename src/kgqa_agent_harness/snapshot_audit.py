from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .datasets import iter_dataset_records


LOGGER = logging.getLogger(__name__)
FREEBASE_NS = "http://rdf.freebase.com/ns/"
MISMATCH_STATUSES = {"gold_mismatch", "execution_empty"}
AUDIT_CACHE_VERSION = 2


@dataclass(frozen=True)
class SnapshotAuditOptions:
    manifest: Path
    executions: tuple[Path, ...]
    output: Path
    report: Path
    endpoint: str = "https://qlever.dev/api/freebase"
    timeout_seconds: int = 120
    retries: int = 5
    resume: bool = False
    progress_every: int = 10
    reuse_success_from: tuple[Path, ...] = ()


def _audit_input_fingerprint(row: dict[str, Any]) -> str:
    payload = {
        "audit_cache_version": AUDIT_CACHE_VERSION,
        "dataset": str(row.get("dataset", "")),
        "split": str(row.get("split", "")),
        "sample_id": str(row.get("sample_id", "")),
        "local_status": str(row.get("local_status", "")),
        "gold_answers": sorted(_answer_set(row.get("gold_answers", []))),
        "local_answers": sorted(_answer_set(row.get("local_answers", []))),
        "formal_query": str(row.get("formal_query", "")),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _load_successful_audits(paths: tuple[Path, ...]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in _iter_jsonl(path):
            if str(row.get("qlever_status")) != "success":
                continue
            if int(row.get("audit_cache_version", 0)) != AUDIT_CACHE_VERSION:
                continue
            fingerprint = str(row.get("audit_input_fingerprint") or _audit_input_fingerprint(row))
            cache[fingerprint] = row
    return cache


def _normalize_answer(value: str) -> str:
    normalized = " ".join(str(value).casefold().strip().split())
    if normalized.startswith(FREEBASE_NS):
        normalized = normalized[len(FREEBASE_NS) :]
    date_time = re.fullmatch(
        r"(-?\d{4}-\d{2}-\d{2})[t ]\d{2}:\d{2}"
        r"(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?",
        normalized,
    )
    return date_time.group(1) if date_time else normalized


def _answer_set(values: Iterable[Any]) -> set[str]:
    answers: set[str] = set()
    for value in values:
        if isinstance(value, dict):
            value = value.get("value") or value.get("answer_id") or value.get("answer") or ""
        normalized = _normalize_answer(str(value))
        if normalized:
            answers.add(normalized)
    return answers


def _normalize_qlever_query(query: str, *, rewrite_order_casts: bool = True) -> str:
    # CWQ/WebQSP contain Virtuoso-style OR/AND keywords, while QLever expects
    # SPARQL's ||/&& operators. Word boundaries avoid touching damaged relation
    # identifiers such as ``film.act||.film``.
    normalized = re.sub(r"(?i)\bOR\b", "||", query)
    normalized = re.sub(r"(?i)\bAND\b", "&&", normalized)
    # QLever does not implement all ORDER BY casts used by the benchmarks.
    # Rewriting keeps the query executable, but the audit classifies these
    # results separately because mixed or malformed literals can reorder.
    if rewrite_order_casts:
        normalized = re.sub(
            r"(?i)xsd:(?:datetime|float|double|decimal|integer)"
            r"\s*\(\s*(\?[A-Za-z_][\w]*)\s*\)",
            r"\1",
            normalized,
        )
    if "xsd:" in normalized and not re.search(r"(?im)^\s*PREFIX\s+xsd:", normalized):
        normalized = "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n" + normalized
    normalized = re.sub(
        r"(?i)\bHAVING\s+(?!\()"
        r"(COUNT\s*\(\s*(?:DISTINCT\s+)?\?[A-Za-z_]\w*\s*\)\s*"
        r"(?:<=|>=|=|<|>)\s*\d+)",
        r"HAVING (\1)",
        normalized,
    )
    return normalized


def _post_sparql(
    options: SnapshotAuditOptions,
    query: str,
    *,
    rewrite_order_casts: bool = True,
) -> dict[str, Any]:
    body = urlencode(
        {"query": _normalize_qlever_query(query, rewrite_order_casts=rewrite_order_casts)}
    ).encode("utf-8")
    request = Request(
        options.endpoint,
        data=body,
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(1, options.retries + 1):
        try:
            with urlopen(request, timeout=options.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2_000]
            last_error = RuntimeError(f"QLever HTTP {exc.code}: {detail}")
            if 400 <= exc.code < 500 and exc.code != 429:
                break
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt < options.retries:
            time.sleep(min(2 ** (attempt - 1), 10))
    raise RuntimeError(f"QLever query failed after {options.retries} attempts: {last_error}")


def _qlever_answers(payload: dict[str, Any]) -> set[str]:
    results = payload.get("results", {})
    rows = list(results.get("bindings", []))
    variables = list(payload.get("head", {}).get("vars", []))
    preferred = next(
        (name for name in ("x", "value", "answer", "count") if name in variables),
        variables[0] if variables else "",
    )
    answers: set[str] = set()
    for row in rows:
        binding = row.get(preferred, {})
        value = str(binding.get("value", ""))
        normalized = _normalize_answer(value)
        if normalized:
            answers.add(normalized)
    return answers


def _query_is_append_safe(query: str) -> bool:
    upper = query.upper()
    non_monotonic = (
        "ORDER BY",
        "LIMIT",
        "COUNT(",
        "COUNT (",
        "MAX(",
        "MAX (",
        "MIN(",
        "MIN (",
        "AVG(",
        "AVG (",
        "SUM(",
        "SUM (",
        "NOT EXISTS",
        "MINUS",
        "GROUP BY",
        "HAVING",
    )
    return not any(token in upper for token in non_monotonic)


def _qlever_ordering_semantics_modified(query: str) -> bool:
    order_match = re.search(r"\bORDER\s+BY\b(?P<order>.*?)(?:\bLIMIT\b|\bOFFSET\b|$)", query, re.I | re.S)
    if order_match is None:
        return False
    return re.search(
        r"xsd:(?:datetime|float|double|decimal|integer)\s*\(\s*\?[A-Za-z_]\w*\s*\)",
        order_match.group("order"),
        re.I,
    ) is not None


def classify_snapshot_result(
    *,
    gold: set[str],
    local: set[str],
    qlever: set[str],
    query: str,
    qlever_semantics_modified: bool = False,
) -> tuple[str, bool]:
    if not gold:
        return "gold_unavailable", False
    if qlever_semantics_modified:
        if qlever == gold:
            return "qlever_normalized_order_matches_gold", False
        return "qlever_normalized_order_incomparable", False
    missing_local = gold - local
    extra_local = local - gold
    qlever_exact_gold = qlever == gold
    qlever_exact_local = qlever == local
    if qlever_exact_gold and not extra_local and missing_local and _query_is_append_safe(query):
        return "local_missing_qlever_patchable", True
    if qlever_exact_gold:
        if not _query_is_append_safe(query):
            return "ordered_result_diff_qlever_matches_gold", False
        return "local_db_divergence_qlever_matches_gold", False
    if qlever_exact_local:
        return "benchmark_snapshot_drift", False
    if gold <= qlever and local <= qlever:
        return "qlever_superset_snapshot_drift", False
    if missing_local and missing_local <= qlever:
        return "local_missing_qlever_contains_gold", False
    if not gold <= qlever:
        return "formal_query_or_gold_inconsistent", False
    return "three_way_disagreement", False


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc


def _collect_mismatches(executions: tuple[Path, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in executions:
        for row in _iter_jsonl(path):
            if str(row.get("status")) in MISMATCH_STATUSES and row.get("gold_answers"):
                rows.append(row)
    return rows


def _formal_query_map(
    manifest: Path, required: set[tuple[str, str, str]]
) -> dict[tuple[str, str, str], str]:
    by_split: dict[tuple[str, str], set[str]] = {}
    for dataset, split, sample_id in required:
        by_split.setdefault((dataset, split), set()).add(sample_id)
    queries: dict[tuple[str, str, str], str] = {}
    for (dataset, split), needed in by_split.items():
        for record in iter_dataset_records(manifest, dataset, split, view="offline_gold"):
            for formal in record.formal_queries:
                query_id = str(formal.query_id or record.sample_id)
                if query_id not in needed:
                    continue
                query = ""
                if formal.kind == "sparql":
                    query = str(formal.value)
                elif formal.kind == "webqsp_parse":
                    query = str(dict(formal.value).get("Sparql", ""))
                elif formal.kind == "grail_graph_query":
                    query = str(formal.metadata.get("sparql", ""))
                if query:
                    queries[(dataset, split, query_id)] = query
            if needed <= {
                key[2] for key in queries if key[0] == dataset and key[1] == split
            }:
                break
    return queries


def _completed_ids(path: Path) -> set[tuple[str, str, str]]:
    if not path.is_file():
        return set()
    return {
        (str(row.get("dataset", "")), str(row.get("split", "")), str(row.get("sample_id", "")))
        for row in _iter_jsonl(path)
        if str(row.get("qlever_status", "")) == "success"
    }


def audit_snapshot_drift(options: SnapshotAuditOptions) -> dict[str, Any]:
    mismatches = _collect_mismatches(options.executions)
    required = {
        (str(row.get("dataset", "")), str(row.get("split", "")), str(row.get("sample_id", "")))
        for row in mismatches
    }
    formal_queries = _formal_query_map(options.manifest, required)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.report.parent.mkdir(parents=True, exist_ok=True)
    completed = _completed_ids(options.output) if options.resume else set()
    audit_cache = _load_successful_audits(options.reuse_success_from)
    mode = "a" if options.resume else "w"
    counts: Counter[str] = Counter()
    patch_candidates: list[dict[str, Any]] = []
    processed = 0
    reused_success = 0
    qlever_queries = 0
    started = time.perf_counter()
    with options.output.open(mode, encoding="utf-8") as handle:
        for row in mismatches:
            key = (
                str(row.get("dataset", "")),
                str(row.get("split", "")),
                str(row.get("sample_id", "")),
            )
            if key in completed:
                continue
            processed += 1
            query = formal_queries.get(key, "")
            gold = _answer_set(row.get("gold_answers", []))
            local = _answer_set((row.get("execution") or {}).get("answers", []))
            output_row: dict[str, Any] = {
                "dataset": key[0],
                "split": key[1],
                "sample_id": key[2],
                "parent_sample_id": row.get("parent_sample_id"),
                "question": row.get("question", ""),
                "local_status": row.get("status"),
                "gold_answers": sorted(gold),
                "local_answers": sorted(local),
                "formal_query": query,
            }
            fingerprint = _audit_input_fingerprint(output_row)
            output_row["audit_input_fingerprint"] = fingerprint
            output_row["audit_cache_version"] = AUDIT_CACHE_VERSION
            cached = audit_cache.get(fingerprint)
            if cached is not None:
                for field in (
                    "qlever_status",
                    "qlever_answers",
                    "category",
                    "missing_gold_locally",
                    "extra_local_answers",
                    "qlever_exact_gold",
                    "qlever_exact_local",
                    "qlever_query_mode",
                    "qlever_semantics_modified",
                    "append_patch_candidate",
                ):
                    if field in cached:
                        output_row[field] = cached[field]
                output_row["reused_audit"] = True
                category = str(output_row.get("category", "unknown"))
                reused_success += 1
                if output_row.get("append_patch_candidate"):
                    patch_candidates.append(output_row)
            elif not query:
                category = "formal_query_unavailable"
                output_row.update(
                    {
                        "qlever_status": "not_executed",
                        "qlever_answers": [],
                        "category": category,
                        "reused_audit": False,
                    }
                )
            else:
                try:
                    qlever_queries += 1
                    semantics_modified = False
                    query_mode = "original_semantics"
                    if _qlever_ordering_semantics_modified(query):
                        try:
                            payload = _post_sparql(
                                options, query, rewrite_order_casts=False
                            )
                        except RuntimeError as exc:
                            if "QLever HTTP 400" not in str(exc):
                                raise
                            payload = _post_sparql(
                                options, query, rewrite_order_casts=True
                            )
                            semantics_modified = True
                            query_mode = "normalized_order_fallback"
                    else:
                        payload = _post_sparql(options, query)
                    qlever = _qlever_answers(payload)
                    category, patchable = classify_snapshot_result(
                        gold=gold,
                        local=local,
                        qlever=qlever,
                        query=query,
                        qlever_semantics_modified=semantics_modified,
                    )
                    output_row.update(
                        {
                            "qlever_status": "success",
                            "qlever_answers": sorted(qlever),
                            "category": category,
                            "missing_gold_locally": sorted(gold - local),
                            "extra_local_answers": sorted(local - gold),
                            "qlever_exact_gold": qlever == gold,
                            "qlever_exact_local": qlever == local,
                            "qlever_query_mode": query_mode,
                            "qlever_semantics_modified": semantics_modified,
                            "append_patch_candidate": patchable,
                            "reused_audit": False,
                        }
                    )
                    if patchable:
                        patch_candidates.append(
                            {
                                "dataset": key[0],
                                "split": key[1],
                                "sample_id": key[2],
                                "question": row.get("question", ""),
                                "missing_gold_answers": sorted(gold - local),
                                "formal_query": query,
                                "reason": category,
                            }
                        )
                except RuntimeError as exc:
                    category = "qlever_query_failed"
                    output_row.update(
                        {
                            "qlever_status": "failed",
                            "qlever_answers": [],
                            "category": category,
                            "error": str(exc),
                            "reused_audit": False,
                        }
                    )
            counts[category] += 1
            handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
            handle.flush()
            if options.progress_every > 0 and processed % options.progress_every == 0:
                LOGGER.info(
                    "[snapshot.audit] processed=%d/%d patchable=%d failed=%d elapsed=%.1fs",
                    processed,
                    len(mismatches),
                    counts["local_missing_qlever_patchable"],
                    counts["qlever_query_failed"],
                    time.perf_counter() - started,
                )
    raw_rows = list(_iter_jsonl(options.output))
    latest_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in raw_rows:
        key = (
            str(row.get("dataset", "")),
            str(row.get("split", "")),
            str(row.get("sample_id", "")),
        )
        latest_rows[key] = row
    all_rows = list(latest_rows.values())
    if len(all_rows) != len(raw_rows):
        compacted = options.output.with_name(options.output.name + ".compacted")
        with compacted.open("w", encoding="utf-8") as handle:
            for row in all_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        compacted.replace(options.output)
    final_counts = Counter(str(row.get("category", "unknown")) for row in all_rows)
    all_patch_candidates = [row for row in all_rows if row.get("append_patch_candidate")]
    report = {
        "execution_files": [str(path.resolve()) for path in options.executions],
        "audited_mismatches": len(all_rows),
        "category_counts": dict(final_counts),
        "append_patch_candidate_count": len(all_patch_candidates),
        "reused_qlever_success_this_run": reused_success,
        "qlever_queries_this_run": qlever_queries,
        "reuse_success_from": [str(path.resolve()) for path in options.reuse_success_from],
        "audit_cache_version": AUDIT_CACHE_VERSION,
        "append_patch_candidates": [
            {
                "dataset": row.get("dataset"),
                "split": row.get("split"),
                "sample_id": row.get("sample_id"),
                "question": row.get("question"),
                "missing_gold_answers": row.get("missing_gold_locally", []),
                "formal_query": row.get("formal_query", ""),
            }
            for row in all_patch_candidates
        ],
        "policy": {
            "patchable_requires": [
                "QLever answers exactly equal benchmark gold",
                "local answers contain no non-gold extras",
                "query is monotonic (no ORDER/LIMIT/COUNT/NOT EXISTS)",
            ],
            "note": "This audit never mutates the truth database. Fetch and review proof triples before applying a patch.",
        },
        "output": str(options.output.resolve()),
    }
    options.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
