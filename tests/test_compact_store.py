from __future__ import annotations

from pathlib import Path

from kgqa_agent_harness.store import CompactFreebaseStore


def test_store_expansion_type_and_cvt_literal(compact_databases: tuple[Path, Path]) -> None:
    _, runtime = compact_databases
    with CompactFreebaseStore(runtime) as store:
        expanded = store.expand_forward(["m.region"], "location.contains")
        assert expanded.output_ids == ["m.b", "m.c"]
        assert all(row["root_id"] == "m.region" for row in expanded.binding_rows)

        typed = store.filter_by_type(expanded.output_ids, "location.country")
        assert typed.output_ids == ["m.b", "m.c"]

        filtered = store.filter_by_literal(
            expanded.output_ids,
            ["stats.population", "measurement.value.number"],
            "=",
            "5",
            "number",
        )
        assert filtered.output_ids == ["m.b"]
        assert filtered.binding_rows[0]["cvt_id"] == "m.cvt"

        reverse_direct = store.lookup_entities_by_literal(
            ["stats.direct"], "=", "10", "type.float", required_type="location.country"
        )
        assert reverse_direct.output_ids == ["m.c"]
        assert reverse_direct.binding_rows[0]["edge_id"] == 2

        reverse_cvt = store.lookup_entities_by_literal(
            ["stats.population", "measurement.value.number"],
            "=",
            "5",
            "type.float",
            required_type="location.country",
        )
        assert reverse_cvt.output_ids == ["m.b"]
        assert reverse_cvt.binding_rows[0]["cvt_id"] == "m.cvt"

        reverse_year = store.lookup_entities_by_literal(
            ["radio.radio_program.final_broadcast"],
            "=",
            "1959",
            "http://www.w3.org/2001/XMLSchema#gYear",
            required_type="location.country",
        )
        assert reverse_year.output_ids == ["m.b"]
        assert reverse_year.binding_rows[0]["value_date"] == "1959"


def test_mid_and_alias_resolution(compact_databases: tuple[Path, Path]) -> None:
    _, runtime = compact_databases
    with CompactFreebaseStore(runtime) as store:
        assert store.resolve_entity("m.b").output_ids == ["m.b"]
        assert store.resolve_entity("B country").output_ids == ["m.b"]
        assert store.resolve_entity("Place").output_count == 2
        assert store.resolve_entity("Place", limit=1).output_count == 1


def test_live_relation_options_include_direct_reverse_literal_and_cvt_paths(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    with CompactFreebaseStore(runtime) as store:
        region_options = store.observe_relation_options(["m.region"])
        beta_options = store.observe_relation_options(["m.b", "m.c"])

    region_paths = {
        (tuple(row["relation_path"]), tuple(row["directions"]), row["output_kind"])
        for row in region_options.binding_rows
    }
    beta_paths = {
        (tuple(row["relation_path"]), tuple(row["directions"]), row["output_kind"])
        for row in beta_options.binding_rows
    }
    assert (("location.contains",), ("forward",), "entity") in region_paths
    assert (("location.contains",), ("reverse",), "entity") in beta_paths
    assert (("stats.direct",), ("forward",), "literal") in beta_paths
    assert (
        ("stats.population", "measurement.value.number"),
        ("forward", "forward"),
        "literal",
    ) in beta_paths
    population = next(
        row
        for row in beta_options.binding_rows
        if row["relation_path"] == ["stats.population", "measurement.value.number"]
    )
    assert population["has_cvt"] is True
    assert population["source_count"] == 1
    assert population["source_coverage"] == 0.5
    assert population["value_type"] == "number"

    with CompactFreebaseStore(runtime) as store:
        direct = store.observe_relation_options(
            ["m.b", "m.c"], include_cvt_paths=False
        )
        selected_cvt = store.observe_cvt_relation_options(
            ["m.b", "m.c"], "stats.population", "forward"
        )
    assert all(len(row["relation_path"]) == 1 for row in direct.binding_rows)
    assert {
        tuple(row["relation_path"]) for row in selected_cvt.binding_rows
    } == {("stats.population", "measurement.value.number")}
