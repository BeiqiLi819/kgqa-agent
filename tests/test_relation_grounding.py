from __future__ import annotations

from kgqa_agent_harness.agent import RelationOption, RelationSlot, SlotRelationGrounder
from kgqa_agent_harness.memory import RetrievalHit


def _option(
    relation_path: tuple[str, ...],
    *,
    names: tuple[str, ...] = (),
    output_kind: str = "entity",
    target_type: str = "",
    value_type: str = "",
    coverage: float = 1.0,
    has_cvt: bool = False,
) -> RelationOption:
    directions = tuple("forward" for _ in relation_path)
    return RelationOption(
        option_id=RelationOption.make_id(relation_path, directions, output_kind, value_type),
        relation_path=relation_path,
        directions=directions,
        relation_names=names,
        output_kind=output_kind,
        target_type=target_type,
        value_type=value_type,
        source_count=1,
        source_coverage=coverage,
        edge_count=1,
        has_cvt=has_cvt,
    )


def test_grounder_prefers_exact_literal_path_with_memory_support() -> None:
    options = (
        _option(("location.contains",), names=("contains",), target_type="location.country"),
        _option(("stats.direct",), names=("direct",), output_kind="literal", value_type="number"),
        _option(
            ("stats.population", "measurement.value.number"),
            names=("population", "number"),
            output_kind="literal",
            value_type="number",
            coverage=0.5,
            has_cvt=True,
        ),
    )
    memory = (
        RetrievalHit(
            episode_id="population-memory",
            total_score=1.0,
            bm25_score=1.0,
            pattern_score=0.0,
            operator_score=0.0,
            type_score=0.0,
            relation_score=0.0,
            planner_example={
                "relation_paths": [
                    {
                        "relations": ["stats.population", "measurement.value.number"],
                        "directions": ["forward", "forward"],
                    }
                ]
            },
        ),
    )
    slot = RelationSlot(
        "constraint_1",
        "constraint_relation",
        "population less than",
        operator="<",
        value="523000",
        value_type="number",
    )
    result = SlotRelationGrounder().ground(slot, options, memory_hits=memory)
    assert result.candidates[0].option.relation_path == (
        "stats.population",
        "measurement.value.number",
    )
    assert result.candidates[0].memory_support_count == 1
    assert result.candidates[0].operator_score == 1.0


def test_grounder_preserves_relation_qualifier_specificity() -> None:
    options = (
        _option(("location.location.containedby",), names=("contained by",)),
        _option(
            ("location.country.second_level_divisions",),
            names=("second level divisions",),
        ),
    )
    slot = RelationSlot(
        "set_1", "set_relation", "country second level division", target_type="location.location"
    )
    result = SlotRelationGrounder().ground(slot, options)
    assert result.candidates[0].option.relation_path == (
        "location.country.second_level_divisions",
    )


def test_grounder_penalizes_unexpanded_cvt_endpoint() -> None:
    options = (
        _option(
            ("government.governmental_jurisdiction.governing_officials",),
            output_kind="cvt",
        ),
        _option(
            (
                "government.governmental_jurisdiction.governing_officials",
                "government.government_position_held.office_holder",
            ),
            names=("governing officials", "office holder"),
            has_cvt=True,
        ),
    )
    result = SlotRelationGrounder().ground(
        RelationSlot("projection_1", "projection_relation", "government office holder"),
        options,
    )
    assert result.candidates[0].option.has_cvt is True
    assert result.candidates[-1].option.output_kind == "cvt"
