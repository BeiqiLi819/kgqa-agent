from __future__ import annotations

from kgqa_agent_harness.datasets.registry import _cwq_record, _grail_record, _webqsp_record


def test_inference_view_removes_gold_fields() -> None:
    record = _cwq_record(
        {
            "ID": "x",
            "question": "question",
            "sparql": "SELECT ?x WHERE { ns:m.a ns:r ?x . }",
            "answers": [{"answer_id": "m.b", "answer": "B"}],
            "compositionality_type": "composition",
        },
        "test",
    )
    inference = record.for_view("inference")
    assert inference.formal_queries == ()
    assert inference.answers == ()
    assert inference.metadata == {"compositionality_type": "composition"}


def test_cwq_loader_accepts_rebuilt_kb_id_text_answers() -> None:
    record = _cwq_record(
        {
            "ID": "x",
            "question": "question",
            "sparql": "SELECT ?x WHERE { ns:m.a ns:r ?x . }",
            "answers": [{"kb_id": "m.b", "text": "B"}],
        },
        "test",
    )

    assert record.answers[0].value == "m.b"
    assert record.answers[0].label == "B"
    assert record.answers[0].kind == "entity"


def test_inference_view_drops_topics_derived_from_grail_gold_graph() -> None:
    record = _grail_record(
        {
            "qid": 1,
            "question": "question",
            "graph_query": {
                "nodes": [
                    {"nid": 0, "node_type": "entity", "id": "m.secret", "friendly_name": "Secret"},
                    {"nid": 1, "node_type": "class", "id": "people.person"},
                ],
                "edges": [],
            },
            "answer": [{"answer_argument": "m.answer", "entity_name": "Answer"}],
        },
        "dev",
    )

    inference = record.for_view("inference")
    assert inference.topic_entities == ()
    assert inference.formal_queries == ()
    assert inference.answers == ()


def test_inference_view_keeps_public_webqsp_topic_annotation() -> None:
    record = _webqsp_record(
        {
            "QuestionId": "q1",
            "RawQuestion": "question",
            "Parses": [
                {
                    "ParseId": "p1",
                    "TopicEntityMid": "m.topic",
                    "TopicEntityName": "Topic",
                    "InferentialChain": ["people.person.nationality"],
                    "Answers": [{"AnswerType": "Entity", "AnswerArgument": "m.answer"}],
                }
            ],
        },
        "test",
    )

    inference = record.for_view("inference")
    assert inference.topic_entities == ({"mid": "m.topic", "name": "Topic"},)
    assert inference.formal_queries == ()
    assert inference.answers == ()
