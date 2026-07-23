from __future__ import annotations

from pathlib import Path

from kgqa_agent_harness.compiler import compile_formal_query, compile_query_graph_to_tool_plan
from kgqa_agent_harness.executor import ToolPlanExecutor
from kgqa_agent_harness.models import DatasetRecord, FormalQuery, GoldAnswer, ToolCall
from kgqa_agent_harness.store import CompactFreebaseStore


def test_sparql_chain_compiles_and_executes(compact_databases: tuple[Path, Path]) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(
        dataset="cwq",
        split="train",
        sample_id="sample",
        question="Which places are in the region?",
        formal_queries=(
            FormalQuery(
                kind="sparql",
                value="""
                PREFIX ns: <http://rdf.freebase.com/ns/>
                SELECT DISTINCT ?x WHERE {
                  FILTER (?x != ns:m.region)
                  FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
                  ns:m.region ns:location.contains ?x .
                }
                """,
            ),
        ),
        answers=(GoldAnswer("m.b"), GoldAnswer("m.c")),
    )
    graph = compile_formal_query(record, record.formal_queries[0])
    plan = compile_query_graph_to_tool_plan(graph)
    assert [call.tool for call in plan.calls] == [
        "seed_entity",
        "expand_forward",
        "filter_not_equal",
        "project",
    ]
    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.status == "success"
    assert result.answers == ["m.b", "m.c"]
    assert all(bundle.edges for bundle in result.proof_bundles)


def test_sparql_literal_filter_and_argmin_compile() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="filter", question="smallest")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ?x ns:stats.direct ?num .
          FILTER (xsd:integer(?num) >= 2)
        } ORDER BY ASC(xsd:integer(?num)) LIMIT 1
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    assert "expand_literal" in [call.tool for call in plan.calls]
    ranking = next(call for call in plan.calls if call.tool == "argmin")
    assert ranking.arguments["order_cast"].casefold() == "xsd:integer"


def test_language_tagged_literal_compiles_to_exact_match() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="literal", question="result")
    formal = FormalQuery(
        kind="sparql",
        value='''
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ?x ns:event.result "4-0"@en .
        }
        ''',
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    expansion = next(call for call in plan.calls if call.tool == "expand_literal")

    assert expansion.arguments["literal_exact"] is True
    assert expansion.arguments["literal_language"] == "en"


def test_sparql_external_iri_anchor_compiles_and_executes(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="cwq", split="train", sample_id="iri", question="film")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ?x ns:film.film.trailers <http://example.test/trailer> .
        }
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert [call.tool for call in plan.calls] == ["seed_entity", "expand_reverse", "project"]
    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.status == "success"
    assert result.answers == ["m.b"]


def test_sparql_schema_constant_is_an_entity_anchor() -> None:
    record = DatasetRecord(dataset="cwq", split="dev", sample_id="schema", question="location")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ?x ns:kg.object_profile.prominent_type ns:location.location .
        }
        """,
    )
    graph = compile_formal_query(record, formal)
    node = next(item for item in graph.nodes if item.node_id == "location.location")
    assert node.kind == "entity"
    assert "location.location" in graph.anchors
    plan = compile_query_graph_to_tool_plan(graph)
    assert any(
        call.tool == "seed_entity"
        and call.arguments["value"] == "location.location"
        for call in plan.calls
    )
    assert not any(call.tool == "expand_literal" for call in plan.calls)


def test_webqsp_topic_entity_exclusion() -> None:
    record = DatasetRecord(dataset="webqsp", split="train", sample_id="q", question="siblings")
    formal = FormalQuery(
        kind="webqsp_parse",
        query_id="q.P0",
        value={
            "TopicEntityMid": "m.topic",
            "InferentialChain": ["people.siblings"],
            "Constraints": [],
            "Time": None,
            "Order": None,
        },
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    assert "filter_not_equal" in [call.tool for call in plan.calls]


def test_webqsp_order_without_predicate_orders_the_answer_with_offset() -> None:
    record = DatasetRecord(dataset="webqsp", split="train", sample_id="q", question="second year")
    formal = FormalQuery(
        kind="webqsp_parse",
        query_id="q.P0",
        value={
            "TopicEntityMid": "m.topic",
            "InferentialChain": ["event.instances", "event.year"],
            "Constraints": [],
            "Time": None,
            "Order": {
                "SortOrder": "Ascending",
                "Start": 1,
                "Count": 1,
                "SourceNodeIndex": 0,
                "NodePredicate": None,
                "ValueType": "DateTime",
            },
            "Sparql": "",
        },
        metadata={"answers": [{"value": "2002", "kind": "literal"}]},
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    rank = next(call for call in plan.calls if call.tool == "argmin")

    assert "None" not in [relation for call in plan.calls for relation in call.relation_path]
    assert rank.arguments == {
        "value_variable": "?x",
        "limit": 1,
        "offset": 1,
        "all_ties": False,
    }


def test_webqsp_manual_sparql_is_authoritative_over_native_chain() -> None:
    record = DatasetRecord(dataset="webqsp", split="train", sample_id="q", question="places")
    formal = FormalQuery(
        kind="webqsp_parse",
        query_id="q.P0",
        value={
            "TopicEntityMid": "m.region",
            "InferentialChain": ["wrong.native.relation"],
            "Constraints": [],
            "Time": None,
            "Order": None,
            "Sparql": """#MANUAL SPARQL
                SELECT DISTINCT ?x WHERE { ns:m.region ns:location.contains ?x . }
            """,
        },
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert "location.contains" in [relation for call in plan.calls for relation in call.relation_path]
    assert "wrong.native.relation" not in [relation for call in plan.calls for relation in call.relation_path]


def test_grail_graph_query_uses_type_and_count() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="g", question="how many")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {"nid": 0, "node_type": "class", "id": "location.country", "class": "location.country", "question_node": 1},
                {"nid": 1, "node_type": "entity", "id": "m.region", "question_node": 0},
            ],
            "edges": [{"start": 1, "end": 0, "relation": "location.contains"}],
        },
        metadata={"function": "count", "s_expression": "(COUNT ... )"},
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    assert [call.tool for call in plan.calls][-2:] == ["project", "count"]
    type_filter = next(call for call in plan.calls if call.tool == "filter_by_type")
    assert type_filter.arguments["include_subtypes"] is True


def test_grail_literal_without_function_is_an_equality_constraint() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="g", question="established")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {"nid": 0, "node_type": "class", "id": "location.country", "class": "location.country", "question_node": 1},
                {"nid": 1, "node_type": "literal", "id": "1974-10-01^^http://www.w3.org/2001/XMLSchema#date", "function": "none"},
            ],
            "edges": [{"start": 0, "end": 1, "relation": "location.country.independence_date"}],
        },
        metadata={"function": "none", "s_expression": ""},
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    expansion = next(call for call in plan.calls if call.tool == "seed_literal")
    assert expansion.operator == "="
    assert expansion.value == "1974-10-01"


def test_grail_unanchored_numeric_literal_executes_literal_first(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="reverse", question="value 10")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                    {
                        "nid": 0,
                        "node_type": "class",
                        "id": "location.special_country",
                        "class": "location.special_country",
                        "question_node": 1,
                    },
                {
                    "nid": 1,
                    "node_type": "literal",
                    "id": "10^^http://www.w3.org/2001/XMLSchema#float",
                    "function": "none",
                },
            ],
            "edges": [{"start": 0, "end": 1, "relation": "stats.direct"}],
        },
        metadata={"function": "none", "s_expression": ""},
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert [call.tool for call in plan.calls] == ["seed_literal", "project"]
    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.status == "success"
    assert result.answers == ["m.c"]
    assert result.proof_bundles[0].attributes[0]["value_num"] == 10.0


def test_grail_primitive_answer_is_not_entity_type_filtered() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="g", question="stumps")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {"nid": 0, "node_type": "class", "id": "type.int", "class": "type.int", "question_node": 1},
                {"nid": 1, "node_type": "entity", "id": "m.b", "question_node": 0},
            ],
            "edges": [{"start": 1, "end": 0, "relation": "stats.direct"}],
        },
        metadata={"function": "none", "s_expression": ""},
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert not any(call.tool == "filter_by_type" for call in plan.calls)


def test_grail_superlative_preserves_ties_and_excludes_anchor() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="g", question="latest related")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {"nid": 0, "node_type": "class", "id": "location.country", "class": "location.country", "question_node": 1},
                {"nid": 1, "node_type": "entity", "id": "m.region", "question_node": 0},
                {"nid": 2, "node_type": "literal", "id": "0^^http://www.w3.org/2001/XMLSchema#int", "function": "argmax"},
            ],
            "edges": [
                {"start": 1, "end": 0, "relation": "location.contains"},
                {"start": 0, "end": 2, "relation": "stats.direct"},
            ],
        },
        metadata={"function": "argmax", "s_expression": ""},
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    ranking = next(call for call in plan.calls if call.tool == "argmax")
    assert ranking.arguments["all_ties"] is True
    assert any(
        call.tool == "filter_not_equal" and call.arguments["value"] == "m.region"
        for call in plan.calls
    )


def test_grail_unanchored_superlative_does_not_treat_zero_as_constraint() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="rank", question="largest")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {
                    "nid": 0,
                    "node_type": "class",
                    "id": "location.country",
                    "class": "location.country",
                    "question_node": 1,
                },
                {
                    "nid": 1,
                    "node_type": "literal",
                    "id": "0^^http://www.w3.org/2001/XMLSchema#float",
                    "function": "argmax",
                },
            ],
            "edges": [{"start": 0, "end": 1, "relation": "stats.direct"}],
        },
        metadata={"function": "argmax", "s_expression": ""},
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert "seed_literal" not in [call.tool for call in plan.calls]
    assert [call.tool for call in plan.calls] == ["argmax_by_type", "project"]


def test_sparql_unicode_literal_is_not_mojibake() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="unicode", question="movie")
    formal = FormalQuery(
        kind="sparql",
        value='''
        SELECT DISTINCT ?x WHERE {
          ns:m.b ns:award.notes ?x .
          ?x ns:award.description "Based on Hasbro’s G.I. JOE® Characters."@en .
        }
        ''',
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    literal_call = next(call for call in plan.calls if call.tool == "expand_literal")

    assert literal_call.arguments["literal_value"] == "Based on Hasbro’s G.I. JOE® Characters."


def test_sparql_group_count_having_compiles_and_filters(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="webqsp", split="train", sample_id="having", question="twice")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?city WHERE {
          ns:m.region ns:location.contains ?city .
        }
        GROUP BY ?city
        HAVING COUNT(?city) = 2
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    having_call = next(call for call in plan.calls if call.tool == "group_count_filter")
    slots = {
        having_call.inputs[0]: [
            {"?city": "m.b", "_proof": [], "_attributes": []},
            {"?city": "m.b", "_proof": [], "_attributes": []},
            {"?city": "m.c", "_proof": [], "_attributes": []},
        ]
    }

    with CompactFreebaseStore(runtime) as store:
        rows = ToolPlanExecutor(store)._run_call(having_call, slots)

    assert [row["?city"] for row in rows] == ["m.b", "m.b"]


def test_grail_distinct_graph_nodes_compile_pairwise_inequality() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="g", question="shared")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {"nid": 0, "node_type": "class", "id": "people.person", "class": "people.person", "question_node": 1},
                {"nid": 1, "node_type": "class", "id": "people.person", "class": "people.person", "question_node": 0},
                {"nid": 2, "node_type": "entity", "id": "m.anchor", "question_node": 0},
            ],
            "edges": [
                {"start": 0, "end": 1, "relation": "people.person.sibling_s"},
                {"start": 1, "end": 2, "relation": "people.person.sibling_s"},
            ],
        },
        metadata={"function": "none", "s_expression": ""},
    )
    graph = compile_formal_query(record, formal)
    constraints = {
        (item.kind, item.source, item.value) for item in graph.literal_constraints
    }
    assert ("not_equal_variable", "?n0", "?n1") in constraints
    assert ("not_equal_entity", "?n0", "m.anchor") in constraints
    assert ("not_equal_entity", "?n1", "m.anchor") in constraints


def test_union_ordering_is_applied_after_union() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="union", question="latest")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          { ns:m.a ns:r.one ?x . }
          UNION
          { ns:m.b ns:r.two ?x . }
          ?x ns:r.date ?d .
        } ORDER BY DESC(?d) LIMIT 1
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    tools = [call.tool for call in plan.calls]
    assert tools.count("union") == 1
    assert tools.count("argmax") == 1
    assert tools.index("union") < tools.index("argmax")


def test_disconnected_anchor_components_compile_to_binding_join() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="join", question="compare")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ?x ns:stats.population ?left .
          ns:m.b ns:stats.population ?right .
          FILTER (?left < ?right)
        }
        """,
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert "join" in [call.tool for call in plan.calls]
    compared_expansions = [
        call
        for call in plan.calls
        if call.arguments.get("target_variable") in {"?left", "?right"}
    ]
    assert len(compared_expansions) == 2
    assert all(call.tool == "expand_literal" and call.operator == "" for call in compared_expansions)


def test_date_difference_filter_compiles_to_variable_comparison() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="dates", question="successor")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:event.first ?a .
          ?a ns:event.end ?to .
          ns:m.region ns:event.second ?x .
          ?x ns:event.start ?from .
          FILTER (xsd:dateTime(?from) - xsd:dateTime(?to) > 0)
        } ORDER BY ?from LIMIT 1
        """,
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    compare = next(call for call in plan.calls if call.tool == "compare")

    assert compare.arguments == {"left_variable": "?from", "right_variable": "?to"}
    assert compare.operator == ">"


def test_optional_correlated_time_range_compiles_to_typed_filters() -> None:
    record = DatasetRecord(dataset="webqsp", split="test", sample_id="range", question="events")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?event WHERE {
          ns:m.person ns:sports.pro_athlete.teams ?roster .
          ?roster ns:sports.sports_team_roster.team ?team .
          ?team ns:sports.sports_team.championships ?event .
          ?event ns:time.event.start_date ?date .
          FILTER(NOT EXISTS {?roster ns:sports.sports_team_roster.from ?missing_from} ||
            EXISTS {?roster ns:sports.sports_team_roster.from ?from .
              FILTER(xsd:datetime(?from) - xsd:datetime(?date) <= 0) })
          FILTER(NOT EXISTS {?roster ns:sports.sports_team_roster.to ?missing_to} ||
            EXISTS {?roster ns:sports.sports_team_roster.to ?to .
              FILTER(xsd:datetime(?to) - xsd:datetime(?date) >= 0) })
        }
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    filters = [call for call in plan.calls if call.tool == "filter_by_time_variable"]
    assert [(call.relation_path, call.operator) for call in filters] == [
        (("sports.sports_team_roster.from",), "<="),
        (("sports.sports_team_roster.to",), ">="),
    ]
    assert all(call.arguments["reference_variable"] == "?date" for call in filters)
    date_expansion = next(
        call
        for call in plan.calls
        if call.tool == "expand_literal" and call.relation_path == ("time.event.start_date",)
    )
    assert date_expansion.operator == ""


def test_casted_variable_filter_compiles_to_variable_comparison() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="coordinates", question="north")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ns:m.region ns:geo.latitude ?left .
          ?x ns:geo.latitude ?right .
          FILTER (xsd:float(?right) > xsd:float(?left))
        }
        """,
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    compare = next(call for call in plan.calls if call.tool == "compare")

    assert compare.arguments == {"left_variable": "?right", "right_variable": "?left"}
    assert compare.operator == ">"


def test_untyped_leaf_relation_uses_runtime_literal_schema(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="cwq", split="train", sample_id="leaf", question="places with values")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ?x ns:stats.direct ?value .
        }
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    assert "expand_auto" in [call.tool for call in plan.calls]

    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.answers == ["m.c"]


def test_materialized_entity_name_executes_as_literal(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="webqsp", split="train", sample_id="name", question="name")
    formal = FormalQuery(
        kind="sparql",
        value="SELECT DISTINCT ?x WHERE { ns:m.region ns:type.object.name ?x . }",
        metadata={"answers": [{"value": "Region", "kind": "literal"}]},
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.answers == ["Region"]


def test_answer_variable_forward_expansion_uses_runtime_literal_schema(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="cwq", split="test", sample_id="literal-answer", question="value")
    formal = FormalQuery(
        kind="sparql",
        value="SELECT DISTINCT ?x WHERE { ns:m.c ns:stats.direct ?x . }",
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))
    assert "expand_forward" in [call.tool for call in plan.calls]

    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)

    assert result.answers == ["10"]


def test_entity_or_filter_compiles_to_bound_membership(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="cwq", split="train", sample_id="or", question="symbols")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          FILTER (?x = ns:m.b || ?x = ns:m.c)
        }
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert [call.tool for call in plan.calls][-2:] == ["filter_in", "project"]
    assert plan.calls[-2].arguments["values"] == ["m.b", "m.c"]
    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.status == "success"
    assert result.answers == ["m.b", "m.c"]


def test_parenthesized_entity_or_filter_compiles_to_bound_membership() -> None:
    record = DatasetRecord(dataset="webqsp", split="test", sample_id="or-parentheses", question="symbols")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          FILTER ((?x = ns:m.b) || (?x = ns:m.c))
        }
        """,
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert [call.tool for call in plan.calls][-2:] == ["filter_in", "project"]
    assert plan.calls[-2].arguments["values"] == ["m.b", "m.c"]


def test_union_treats_unknown_predicate_branch_as_empty(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    record = DatasetRecord(dataset="cwq", split="train", sample_id="partial-union", question="places")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          { ns:m.region ns:location.contains ?x . }
          UNION
          { ns:m.region ns:missing.predicate ?x . }
        }
        """,
    )
    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    with CompactFreebaseStore(runtime) as store:
        result = ToolPlanExecutor(store).execute(plan)
    assert result.status == "success"
    assert result.answers == ["m.b", "m.c"]
    assert any(step.status == "db_missing_branch" for step in result.trace)


def test_filter_edge_validates_bound_name_literal(
    compact_databases: tuple[Path, Path],
) -> None:
    _, runtime = compact_databases
    call = ToolCall(
        call_id="filter_name",
        tool="filter_edge",
        inputs=("rows",),
        output="filtered",
        arguments={
            "head_variable": "?entity",
            "tail_variable": "?name",
            "relation": "type.object.name",
        },
    )
    slots = {
        "rows": [
            {"?entity": "m.b", "?name": "Beta"},
            {"?entity": "m.c", "?name": "Beta"},
        ]
    }

    with CompactFreebaseStore(runtime) as store:
        filtered = ToolPlanExecutor(store)._run_call(call, slots)

    assert [(row["?entity"], row["?name"]) for row in filtered] == [("m.b", "Beta")]


def test_partial_dates_cover_their_calendar_interval() -> None:
    year = {"value_date": "2007", "value_norm": "2007", "value_num": None}
    assert CompactFreebaseStore._compare(year, ">=", "2007-01-01", "datetime")
    assert CompactFreebaseStore._compare(year, "<=", "2007-12-31", "datetime")
    assert not CompactFreebaseStore._compare(year, ">", "2007-12-31", "datetime")


def test_date_equality_preserves_calendar_precision() -> None:
    year = {"value_date": "1974", "value_norm": "1974", "value_num": None}
    exact_day = {
        "value_date": "1974-10-01",
        "value_norm": "1974-10-01",
        "value_num": None,
    }
    assert not CompactFreebaseStore._compare(year, "=", "1974-10-01", "date")
    assert CompactFreebaseStore._compare(exact_day, "=", "1974-10-01", "date")


def test_numeric_ranking_does_not_treat_four_digit_values_as_years() -> None:
    assert ToolPlanExecutor._rank_value("9999") < ToolPlanExecutor._rank_value("10000")


def test_attribute_metadata_keeps_partial_and_full_dates_on_one_scale() -> None:
    year_row = {
        "?date": "2008",
        "_attribute_values": {
            "?date": {"value_num": None, "value_date": "2008", "datatype": "xsd:date"}
        },
    }
    full_date_row = {
        "?date": "1957-04-13",
        "_attribute_values": {
            "?date": {
                "value_num": None,
                "value_date": "1957-04-13",
                "datatype": "xsd:date",
            }
        },
    }
    assert ToolPlanExecutor._rank_row(full_date_row, "?date") < ToolPlanExecutor._rank_row(
        year_row, "?date"
    )


def test_untyped_number_like_literals_follow_sparql_lexical_order() -> None:
    nine = {
        "?value": "9",
        "_attribute_values": {
            "?value": {"value_text": "9", "value_num": 9.0, "datatype": ""}
        },
    }
    ten = {
        "?value": "10",
        "_attribute_values": {
            "?value": {"value_text": "10", "value_num": 10.0, "datatype": ""}
        },
    }
    assert ToolPlanExecutor._rank_row(nine, "?value") > ToolPlanExecutor._rank_row(
        ten, "?value"
    )


def test_explicit_float_order_casts_untyped_number_like_literals() -> None:
    nine = {
        "?value": "9",
        "_attribute_values": {
            "?value": {"value_text": "9", "value_num": 9.0, "datatype": ""}
        },
    }
    ten = {
        "?value": "10",
        "_attribute_values": {
            "?value": {"value_text": "10", "value_num": 10.0, "datatype": ""}
        },
    }
    assert ToolPlanExecutor._rank_row(nine, "?value", "xsd:float") < ToolPlanExecutor._rank_row(
        ten, "?value", "xsd:float"
    )


def test_declared_value_type_ranks_literals_with_missing_db_datatype() -> None:
    nine = {
        "?value": "9",
        "_attribute_values": {
            "?value": {"value_text": "9", "value_num": 9.0, "datatype": ""}
        },
    }
    ten = {
        "?value": "10",
        "_attribute_values": {
            "?value": {"value_text": "10", "value_num": 10.0, "datatype": ""}
        },
    }
    assert ToolPlanExecutor._rank_row(
        nine, "?value", value_type="type.int"
    ) < ToolPlanExecutor._rank_row(ten, "?value", value_type="type.int")


def test_cvt_type_rank_filters_intermediate_before_ranking(compact_databases) -> None:
    _, runtime = compact_databases
    with CompactFreebaseStore(runtime) as store:
        matched = store.cvt_literal_values_by_type(
            "location.country",
            ("stats.population", "measurement.value.number"),
            intermediate_type="measurement.value",
            value_type="type.float",
            include_subtypes=True,
        )
        rejected = store.cvt_literal_values_by_type(
            "location.country",
            ("stats.population", "measurement.value.number"),
            intermediate_type="location.country",
            value_type="type.float",
            include_subtypes=True,
        )

    assert matched.output_ids == ["m.b"]
    assert matched.binding_rows[0]["cvt_id"] == "m.cvt"
    assert rejected.output_ids == []


def test_unanchored_direct_superlative_uses_value_first_type_rank() -> None:
    record = DatasetRecord(dataset="grailqa", split="dev", sample_id="rank", question="earliest")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {
                    "nid": 0,
                    "node_type": "class",
                    "id": "music.composition",
                    "class": "music.composition",
                    "question_node": 1,
                },
                {
                    "nid": 1,
                    "node_type": "literal",
                    "id": "0^^http://www.w3.org/2001/XMLSchema#int",
                    "class": "type.datetime",
                    "function": "argmin",
                },
            ],
            "edges": [
                {"start": 0, "end": 1, "relation": "music.composition.date_completed"}
            ],
        },
        metadata={"function": "argmin", "s_expression": ""},
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert [call.tool for call in plan.calls] == ["argmin_by_type", "project"]
    assert plan.calls[0].value_type == "type.datetime"


def test_unanchored_cvt_superlative_compiles_as_one_rank_bundle() -> None:
    record = DatasetRecord(dataset="grailqa", split="train", sample_id="cvt-rank", question="least tenure")
    formal = FormalQuery(
        kind="grail_graph_query",
        value={
            "nodes": [
                {"nid": 0, "node_type": "class", "id": "business.employer", "class": "business.employer", "question_node": 1},
                {"nid": 1, "node_type": "class", "id": "business.employment_tenure", "class": "business.employment_tenure", "question_node": 0},
                {"nid": 2, "node_type": "literal", "id": "0^^http://www.w3.org/2001/XMLSchema#int", "class": "type.datetime", "function": "argmin"},
            ],
            "edges": [
                {"start": 0, "end": 1, "relation": "business.employer.employees"},
                {"start": 1, "end": 2, "relation": "business.employment_tenure.from"},
            ],
        },
        metadata={"function": "argmin", "s_expression": ""},
    )

    plan = compile_query_graph_to_tool_plan(compile_formal_query(record, formal))

    assert [call.tool for call in plan.calls] == [
        "argmin_by_type",
        "filter_not_equal_variable",
        "project",
    ]
    assert plan.calls[0].relation_path == (
        "business.employer.employees",
        "business.employment_tenure.from",
    )


def test_temporal_datatypes_share_a_normalized_chronological_scale() -> None:
    year = {
        "?value": "-0009-08-01",
        "_attribute_values": {
            "?value": {
                "value_text": "-0009-08-01",
                "datatype": "xsd:gYear",
                "value_date": "-0009-08-01",
            }
        },
    }
    date = {
        "?value": "2014-08-04",
        "_attribute_values": {
            "?value": {
                "value_text": "2014-08-04",
                "datatype": "xsd:date",
                "value_date": "2014-08-04",
            }
        },
    }
    assert ToolPlanExecutor._rank_row(year, "?value") < ToolPlanExecutor._rank_row(
        date, "?value"
    )


def test_untyped_literals_sort_after_typed_dates_like_qlever() -> None:
    plain = {
        "?value": "T07:00",
        "_attribute_values": {
            "?value": {"value_text": "T07:00", "datatype": "", "value_date": None}
        },
    }
    typed_date = {
        "?value": "2014-11-15",
        "_attribute_values": {
            "?value": {
                "value_text": "2014-11-15",
                "datatype": "xsd:date",
                "value_date": "2014-11-15",
            }
        },
    }
    assert ToolPlanExecutor._rank_row(plain, "?value") > ToolPlanExecutor._rank_row(
        typed_date, "?value"
    )


def test_anchor_scores_choose_the_selective_query_anchor() -> None:
    record = DatasetRecord(dataset="cwq", split="train", sample_id="anchors", question="places")
    formal = FormalQuery(
        kind="sparql",
        value="""
        SELECT DISTINCT ?x WHERE {
          ns:m.region ns:location.contains ?x .
          ?x ns:film.film.trailers <http://example.test/trailer> .
        }
        """,
    )
    graph = compile_formal_query(record, formal)
    plan = compile_query_graph_to_tool_plan(
        graph,
        anchor_scores={"m.region": 100, "http://example.test/trailer": 1},
    )
    first_seed = next(call for call in plan.calls if call.tool == "seed_entity")
    assert first_seed.arguments["value"] == "http://example.test/trailer"
