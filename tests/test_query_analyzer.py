from __future__ import annotations

from kgqa_agent_harness.agent import RuleBasedQueryAnalyzer
from kgqa_agent_harness.memory import RetrievalHit


def test_rule_analyzer_builds_set_then_filter_without_literal_anchor() -> None:
    sketch = RuleBasedQueryAnalyzer().analyze(
        "Which countries included in Oceania had a population of less than 523000?",
        topic_entities=(
            {"mid": "m.05n2h", "name": "Oceania", "types": ["location.continent"]},
        ),
    )
    assert sketch.pattern == "set_then_filter"
    assert sketch.answer_type == "location.country"
    assert sketch.operator_hints() == ("filter_by_literal", "<")
    assert sketch.literal_values == ({"value": "523000", "value_type": "number"},)
    assert [slot.role for slot in sketch.slots] == ["set_relation", "constraint_relation"]
    assert sketch.slots[1].depends_on == ("set_1",)
    assert sketch.anchors[0]["mid"] == "m.05n2h"
    assert all(anchor.get("mid") != "523000" for anchor in sketch.anchors)


def test_rule_analyzer_recognizes_superlative_count_and_intersection() -> None:
    analyzer = RuleBasedQueryAnalyzer()
    latest = analyzer.analyze("Which museum was established most recently?")
    count = analyzer.analyze("How many films did this actor appear in?")
    intersection = analyzer.analyze("Which countries are in both Oceania and Polynesia?")
    assert latest.pattern == "argmax"
    assert latest.ordering == "desc"
    assert latest.slots[0].role == "attribute_relation"
    assert count.pattern == "count"
    assert count.answer_kind == "literal"
    assert count.operator_hints() == ("count",)
    assert intersection.pattern == "intersection"
    assert intersection.operator_hints() == ("intersect",)


def test_rule_analyzer_marks_temporal_literal_filter() -> None:
    sketch = RuleBasedQueryAnalyzer().analyze(
        "Which films were released after 2010?"
    )
    assert sketch.pattern == "set_then_filter"
    assert sketch.literal_values == ({"value": "2010", "value_type": "date"},)
    assert sketch.operator_hints() == ("filter_by_time", ">")


def test_rule_analyzer_uses_consistent_coarse_memory_without_gold_input() -> None:
    hits = [
        RetrievalHit(
            episode_id=f"episode-{index}",
            total_score=score,
            bm25_score=score,
            pattern_score=0.0,
            operator_score=0.0,
            type_score=0.0,
            relation_score=0.0,
            planner_example={
                "pattern": "set_then_filter",
                "operators": ["filter_by_entity"],
            },
            dataset="cwq",
            parent_sample_id=f"parent-{index}",
        )
        for index, score in enumerate((1.0, 0.9, 0.8), 1)
    ]
    sketch = RuleBasedQueryAnalyzer().analyze(
        "What country borders Bolivia and contains Goias?", memory_hits=hits
    )
    assert sketch.pattern == "set_then_filter"
    assert sketch.diagnostics["memory_assisted"] is True
    assert sketch.operator_hints() == ("filter_by_entity",)
    assert sketch.slots[1].operator == ""
    assert sketch.retrieval_hints() == (
        "set_then_filter",
        ("filter_by_entity",),
    )
