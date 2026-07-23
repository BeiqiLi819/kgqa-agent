import json

from kgqa_agent_harness.snapshot_audit import (
    AUDIT_CACHE_VERSION,
    _load_successful_audits,
    _normalize_qlever_query,
    classify_snapshot_result,
)


def test_snapshot_drift_when_qlever_matches_local() -> None:
    category, patchable = classify_snapshot_result(
        gold={"m.gold"},
        local={"m.current"},
        qlever={"m.current"},
        query="SELECT ?x WHERE { ?x ns:r ns:o . }",
    )
    assert category == "benchmark_snapshot_drift"
    assert patchable is False


def test_append_patch_requires_monotonic_missing_only() -> None:
    category, patchable = classify_snapshot_result(
        gold={"m.gold"},
        local=set(),
        qlever={"m.gold"},
        query="SELECT ?x WHERE { ns:m.seed ns:r ?x . }",
    )
    assert category == "local_missing_qlever_patchable"
    assert patchable is True

    category, patchable = classify_snapshot_result(
        gold={"m.gold"},
        local=set(),
        qlever={"m.gold"},
        query="SELECT ?x WHERE { ns:m.seed ns:r ?x . } ORDER BY DESC(?x) LIMIT 1",
    )
    assert category == "ordered_result_diff_qlever_matches_gold"
    assert patchable is False


def test_snapshot_audit_does_not_classify_empty_gold_as_drift() -> None:
    category, patchable = classify_snapshot_result(
        gold=set(),
        local=set(),
        qlever=set(),
        query="SELECT ?x WHERE { ns:m.seed ns:r ?x . } ORDER BY ?x LIMIT 1",
    )
    assert category == "gold_unavailable"
    assert patchable is False


def test_snapshot_audit_marks_qlever_cast_rewrite_as_incomparable() -> None:
    category, patchable = classify_snapshot_result(
        gold={"m.gold"},
        local={"m.local"},
        qlever={"m.gold"},
        query="SELECT ?x WHERE { ?x ns:r ?v . } ORDER BY DESC(xsd:integer(?v)) LIMIT 1",
        qlever_semantics_modified=True,
    )
    assert category == "qlever_normalized_order_matches_gold"
    assert patchable is False

    category, patchable = classify_snapshot_result(
        gold={"m.gold"},
        local={"m.current"},
        qlever={"m.gold"},
        query="SELECT (MAX(?date) AS ?latest) WHERE { ?x ns:date ?date . }",
    )
    assert category == "ordered_result_diff_qlever_matches_gold"
    assert patchable is False


def test_qlever_query_normalizes_boolean_tokens_without_touching_relation() -> None:
    query = _normalize_qlever_query(
        "SELECT ?x WHERE { FILTER (?x = 1 OR ?x = 2 AND ?x > 0) "
        "?x ns:film.act||.film ?y } ORDER BY DESC(xsd:float(?x))"
    )
    assert "||" in query
    assert "&&" in query
    assert "film.act||.film" in query
    assert "xsd:float" not in query
    assert "ORDER BY DESC(?x)" in query
    assert "PREFIX xsd:" not in query


def test_qlever_query_can_preserve_order_casts_for_exact_audit() -> None:
    query = _normalize_qlever_query(
        "SELECT ?x WHERE { ?x ns:r ?value . } "
        "ORDER BY DESC(xsd:integer(?value)) LIMIT 1",
        rewrite_order_casts=False,
    )

    assert "xsd:integer(?value)" in query
    assert "PREFIX xsd:" in query


def test_qlever_query_normalizes_unparenthesized_having() -> None:
    query = _normalize_qlever_query(
        "SELECT ?city WHERE { ?event ns:host ?city . } "
        "GROUP BY ?city HAVING COUNT(?city) = 2"
    )

    assert "HAVING (COUNT(?city) = 2)" in query


def test_modified_qlever_order_is_always_incomparable() -> None:
    category, patchable = classify_snapshot_result(
        gold={"m.gold"},
        local={"m.local"},
        qlever={"m.remote"},
        query="SELECT ?x WHERE { ?x ns:r ?v . } ORDER BY xsd:integer(?v) LIMIT 1",
        qlever_semantics_modified=True,
    )

    assert category == "qlever_normalized_order_incomparable"
    assert patchable is False


def test_successful_snapshot_audit_cache_requires_identical_inputs(tmp_path) -> None:
    cache_path = tmp_path / "audit.jsonl"
    row = {
        "dataset": "cwq",
        "split": "test",
        "sample_id": "q1",
        "local_status": "gold_mismatch",
        "gold_answers": ["m.gold"],
        "local_answers": ["m.local"],
        "formal_query": "SELECT ?x WHERE { ns:m.seed ns:r ?x . }",
        "qlever_status": "success",
        "qlever_answers": ["m.gold"],
        "category": "local_db_divergence_qlever_matches_gold",
        "audit_cache_version": AUDIT_CACHE_VERSION,
    }
    cache_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    cache = _load_successful_audits((cache_path,))

    assert len(cache) == 1
    changed = {**row, "local_answers": ["m.changed"]}
    changed_path = tmp_path / "changed.jsonl"
    changed_path.write_text(json.dumps(changed) + "\n", encoding="utf-8")
    changed_cache = _load_successful_audits((changed_path,))
    assert set(cache) != set(changed_cache)
