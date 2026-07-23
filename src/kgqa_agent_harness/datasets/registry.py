from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from ..models import DatasetRecord, DatasetView, FormalQuery, GoldAnswer


DEFAULT_DATASETS: dict[str, dict[str, dict[str, Any]]] = {
    "cwq": {
        "train": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/CWQ/ComplexWebQuestions_train.json",
            "format": "cwq",
            "role": "train",
        },
        "dev": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/CWQ/ComplexWebQuestions_dev.json",
            "format": "cwq",
            "role": "validation",
        },
        "test": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/CWQ/ComplexWebQuestions_test_with_answers.json",
            "format": "cwq",
            "role": "test",
        },
    },
    "webqsp": {
        "train": {
            "path": "/home/ubuntu/research/ssd/BeiqiLi/202607/RJE/data/datasets/WebQSP/data/WebQSP.train.json",
            "format": "webqsp",
            "role": "train",
        },
        "test": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/WebQSP/WebQSP.test.json",
            "format": "webqsp",
            "role": "test",
        },
    },
    "grailqa": {
        "train": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/GrailQA_v1.0/grailqa_v1.0_train.json",
            "format": "grailqa",
            "role": "train",
        },
        "dev": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/GrailQA_v1.0/grailqa_v1.0_dev.json",
            "format": "grailqa",
            "role": "validation",
        },
        "test_public": {
            "path": "/home/ubuntu/research/hdd01/QADatasets/GrailQA_v1.0/grailqa_v1.0_test_public.json",
            "format": "grailqa",
            "role": "inference_only",
        },
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _raw_records(path: Path, format_name: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if format_name == "webqsp":
        return list(payload.get("Questions", []))
    if not isinstance(payload, list):
        raise ValueError(f"expected a JSON list for {format_name}: {path}")
    return payload


def _sample_id(item: dict[str, Any], format_name: str) -> str:
    if format_name == "cwq":
        return str(item.get("ID", ""))
    if format_name == "webqsp":
        return str(item.get("QuestionId", ""))
    return str(item.get("qid", ""))


def prepare_dataset_manifest(output: Path, report: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {"version": 1, "datasets": {}}
    validation: dict[str, Any] = {"ok": True, "entries": [], "errors": [], "warnings": []}
    split_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    split_ids: dict[str, dict[str, str]] = defaultdict(dict)

    for dataset, splits in DEFAULT_DATASETS.items():
        manifest["datasets"][dataset] = {}
        for split, spec in splits.items():
            path = Path(spec["path"]).expanduser().resolve()
            if not path.is_file():
                validation["errors"].append(f"missing dataset file: {path}")
                continue
            rows = _raw_records(path, str(spec["format"]))
            digest = _sha256(path)
            ids = [_sample_id(item, str(spec["format"])) for item in rows]
            if not all(ids) or len(ids) != len(set(ids)):
                validation["errors"].append(f"empty or duplicate sample IDs: {dataset}/{split}")
            if dataset == "webqsp" and split == "train" and len(rows) != 3098:
                validation["errors"].append(f"WebQSP train must contain 3098 questions, found {len(rows)}")
            entry = {
                **spec,
                "path": str(path),
                "sha256": digest,
                "sample_count": len(rows),
                "formal_query_access": spec["role"] != "inference_only",
                "answer_access": spec["role"] != "inference_only",
            }
            manifest["datasets"][dataset][split] = entry
            validation["entries"].append({"dataset": dataset, "split": split, **entry})
            split_hashes[dataset].append((split, digest))
            for sample_id in ids:
                previous = split_ids[dataset].get(sample_id)
                if previous and previous != split:
                    validation["errors"].append(
                        f"cross-split sample ID collision: {dataset}/{sample_id} in {previous} and {split}"
                    )
                split_ids[dataset][sample_id] = split

    for dataset, values in split_hashes.items():
        by_hash: dict[str, list[str]] = defaultdict(list)
        for split, digest in values:
            by_hash[digest].append(split)
        for digest, splits in by_hash.items():
            if len(splits) > 1:
                validation["errors"].append(
                    f"identical files across {dataset} splits {sorted(splits)} sha256={digest}"
                )

    validation["ok"] = not validation["errors"]
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    if not validation["ok"]:
        raise ValueError("dataset validation failed: " + "; ".join(validation["errors"]))
    return validation


def load_manifest(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError(f"unsupported dataset manifest: {path}")
    return value


def _cwq_record(item: dict[str, Any], split: str) -> DatasetRecord:
    parsed_answers: list[GoldAnswer] = []
    for answer in item.get("answers", []):
        value = str(
            answer.get("answer_id")
            or answer.get("kb_id")
            or answer.get("answer")
            or answer.get("text")
            or ""
        )
        if not value:
            continue
        parsed_answers.append(
            GoldAnswer(
                value=value,
                kind="entity" if value.startswith(("m.", "g.")) else "literal",
                label=str(answer.get("answer") or answer.get("text") or ""),
                aliases=tuple(str(alias) for alias in answer.get("aliases", [])),
            )
        )
    answers = tuple(parsed_answers)
    formal = ()
    if item.get("sparql"):
        formal = (FormalQuery(kind="sparql", value=str(item["sparql"]), query_id=str(item.get("ID", ""))),)
    return DatasetRecord(
        dataset="cwq",
        split=split,
        sample_id=str(item["ID"]),
        question=str(item.get("question", "")),
        formal_queries=formal,
        answers=answers,
        metadata={
            "machine_question": item.get("machine_question"),
            "compositionality_type": item.get("compositionality_type"),
            "webqsp_ID": item.get("webqsp_ID"),
        },
    )


def _webqsp_record(item: dict[str, Any], split: str) -> DatasetRecord:
    queries: list[FormalQuery] = []
    all_answers: dict[tuple[str, str], GoldAnswer] = {}
    topic_entities: list[dict[str, Any]] = []
    for parse in item.get("Parses", []):
        if str(parse.get("AnnotatorComment", {}).get("ParseQuality", "Complete")).casefold() != "complete":
            continue
        mid = str(parse.get("TopicEntityMid", ""))
        if mid and all(existing.get("mid") != mid for existing in topic_entities):
            topic_entities.append({"mid": mid, "name": str(parse.get("TopicEntityName", ""))})
        parse_answers = []
        for answer in parse.get("Answers", []):
            kind = "entity" if str(answer.get("AnswerType", "")).casefold() == "entity" else "literal"
            gold = GoldAnswer(
                value=str(answer.get("AnswerArgument", "")),
                kind=kind,
                label=str(answer.get("EntityName", "")),
            )
            parse_answers.append(as_answer_dict(gold))
            all_answers[(gold.kind, gold.value)] = gold
        queries.append(
            FormalQuery(
                kind="webqsp_parse",
                value={
                    "TopicEntityMid": parse.get("TopicEntityMid"),
                    "InferentialChain": parse.get("InferentialChain") or [],
                    "Constraints": parse.get("Constraints") or [],
                    "Time": parse.get("Time"),
                    "Order": parse.get("Order"),
                    "Sparql": parse.get("Sparql", ""),
                },
                query_id=str(parse.get("ParseId", "")),
                metadata={"answers": parse_answers},
            )
        )
    return DatasetRecord(
        dataset="webqsp",
        split=split,
        sample_id=str(item["QuestionId"]),
        question=str(item.get("RawQuestion", "")),
        topic_entities=tuple(topic_entities),
        topic_entities_public=True,
        formal_queries=tuple(queries),
        answers=tuple(all_answers.values()),
    )


def as_answer_dict(answer: GoldAnswer) -> dict[str, Any]:
    return {
        "value": answer.value,
        "kind": answer.kind,
        "label": answer.label,
        "aliases": list(answer.aliases),
    }


def _grail_record(item: dict[str, Any], split: str) -> DatasetRecord:
    answers = tuple(
        GoldAnswer(
            value=str(answer.get("answer_argument") or answer.get("entity_name") or ""),
            kind="entity"
            if str(answer.get("answer_argument", "")).startswith(("m.", "g."))
            else "literal",
            label=str(answer.get("entity_name", "")),
        )
        for answer in item.get("answer", [])
        if answer.get("answer_argument") or answer.get("entity_name")
    )
    graph_query = item.get("graph_query")
    formal = ()
    if graph_query:
        formal = (
            FormalQuery(
                kind="grail_graph_query",
                value=graph_query,
                query_id=str(item.get("qid", "")),
                metadata={
                    "s_expression": item.get("s_expression", ""),
                    "sparql": item.get("sparql_query", ""),
                    "function": item.get("function", "none"),
                },
            ),
        )
    topics = tuple(
        {"mid": str(node["id"]), "name": str(node.get("friendly_name", ""))}
        for node in (graph_query or {}).get("nodes", [])
        if node.get("node_type") == "entity" and str(node.get("id", "")).startswith(("m.", "g."))
    )
    return DatasetRecord(
        dataset="grailqa",
        split=split,
        sample_id=str(item["qid"]),
        question=str(item.get("question", "")),
        topic_entities=topics,
        topic_entities_public=False,
        formal_queries=formal,
        answers=answers,
        metadata={"domains": item.get("domains", []), "function": item.get("function", "none")},
    )


def iter_dataset_records(
    manifest_path: Path,
    dataset: str,
    split: str,
    *,
    view: DatasetView = "offline_gold",
) -> Iterator[DatasetRecord]:
    manifest = load_manifest(manifest_path)
    try:
        entry = manifest["datasets"][dataset][split]
    except KeyError as exc:
        raise KeyError(f"dataset split not found: {dataset}/{split}") from exc
    if view == "offline_gold" and not entry.get("formal_query_access", False):
        raise ValueError(f"gold formal queries are unavailable for {dataset}/{split}")
    path = Path(entry["path"])
    rows = _raw_records(path, str(entry["format"]))
    loaders = {"cwq": _cwq_record, "webqsp": _webqsp_record, "grailqa": _grail_record}
    loader = loaders[str(entry["format"])]
    for item in rows:
        yield loader(item, split).for_view(view)
