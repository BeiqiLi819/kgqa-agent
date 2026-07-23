from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class RelationSlot:
    """A relation-shaped requirement inferred from question text.

    Relation IDs are deliberately absent. They are grounded against live KG
    observations in the next harness phase.
    """

    slot_id: str
    role: str
    phrase: str
    source: str = "topic_entities"
    target: str = ""
    operator: str = ""
    value: str = ""
    value_type: str = ""
    target_type: str = ""
    depends_on: tuple[str, ...] = ()
    direction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RelationSlot":
        return cls(
            slot_id=str(value.get("slot_id") or ""),
            role=str(value.get("role") or ""),
            phrase=str(value.get("phrase") or ""),
            source=str(value.get("source") or "topic_entities"),
            target=str(value.get("target") or ""),
            operator=str(value.get("operator") or ""),
            value=str(value.get("value") or ""),
            value_type=str(value.get("value_type") or ""),
            target_type=str(value.get("target_type") or ""),
            depends_on=tuple(str(item) for item in value.get("depends_on", ()) if item),
            direction=str(value.get("direction") or ""),
        )


@dataclass(frozen=True)
class RelationOption:
    """A relation path observed as executable for the current entity set."""

    option_id: str
    relation_path: tuple[str, ...]
    directions: tuple[str, ...]
    relation_names: tuple[str, ...] = ()
    output_kind: str = "entity"
    source_type: str = ""
    target_type: str = ""
    value_type: str = ""
    source_count: int = 0
    source_coverage: float = 0.0
    edge_count: int = 0
    has_cvt: bool = False
    provenance: str = "live_edge_option"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RelationOption":
        relations = tuple(str(item) for item in value.get("relation_path", ()) if item)
        directions = tuple(str(item) for item in value.get("directions", ()) if item)
        output_kind = str(value.get("output_kind") or "entity")
        value_type = str(value.get("value_type") or "")
        option_id = str(
            value.get("option_id")
            or cls.make_id(relations, directions, output_kind, value_type)
        )
        return cls(
            option_id=option_id,
            relation_path=relations,
            directions=directions,
            relation_names=tuple(
                str(item) for item in value.get("relation_names", ()) if item
            ),
            output_kind=output_kind,
            source_type=str(value.get("source_type") or ""),
            target_type=str(value.get("target_type") or ""),
            value_type=value_type,
            source_count=int(value.get("source_count") or 0),
            source_coverage=float(value.get("source_coverage") or 0.0),
            edge_count=int(value.get("edge_count") or 0),
            has_cvt=bool(value.get("has_cvt")),
            provenance=str(value.get("provenance") or "live_edge_option"),
        )

    @staticmethod
    def make_id(
        relation_path: tuple[str, ...],
        directions: tuple[str, ...],
        output_kind: str,
        value_type: str = "",
    ) -> str:
        payload = json.dumps(
            [list(relation_path), list(directions), output_kind, value_type],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return "relation_option_" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlotGroundingCandidate:
    slot_id: str
    option: RelationOption
    total_score: float
    phrase_score: float = 0.0
    memory_score: float = 0.0
    type_score: float = 0.0
    operator_score: float = 0.0
    direction_score: float = 0.0
    specificity_score: float = 0.0
    coverage_score: float = 0.0
    memory_support_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["option"] = self.option.to_dict()
        return value


@dataclass(frozen=True)
class SlotGroundingResult:
    slot: RelationSlot
    candidates: tuple[SlotGroundingCandidate, ...]
    observed_option_count: int
    status: str = "success"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot.to_dict(),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "observed_option_count": self.observed_option_count,
            "status": self.status,
            "error": self.error,
        }


@dataclass(frozen=True)
class QuerySketch:
    """Question-only structural prediction used before relation grounding."""

    question: str
    pattern: str
    answer_kind: str = "entity"
    answer_type: str = ""
    anchors: tuple[dict[str, Any], ...] = ()
    slots: tuple[RelationSlot, ...] = ()
    operators: tuple[str, ...] = ()
    literal_values: tuple[dict[str, str], ...] = ()
    aggregation: str = ""
    ordering: str = ""
    analyzer: str = "rule_v1"
    confidence: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QuerySketch":
        return cls(
            question=str(value.get("question") or ""),
            pattern=str(value.get("pattern") or "chain"),
            answer_kind=str(value.get("answer_kind") or "entity"),
            answer_type=str(value.get("answer_type") or ""),
            anchors=tuple(dict(item) for item in value.get("anchors", ()) if isinstance(item, dict)),
            slots=tuple(
                RelationSlot.from_dict(item)
                for item in value.get("slots", ())
                if isinstance(item, dict)
            ),
            operators=tuple(str(item) for item in value.get("operators", ()) if item),
            literal_values=tuple(
                {str(key): str(item_value) for key, item_value in item.items()}
                for item in value.get("literal_values", ())
                if isinstance(item, dict)
            ),
            aggregation=str(value.get("aggregation") or ""),
            ordering=str(value.get("ordering") or ""),
            analyzer=str(value.get("analyzer") or "rule_v1"),
            confidence=float(value.get("confidence") or 0.0),
            diagnostics=dict(value.get("diagnostics") or {}),
        )

    def operator_hints(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(value for value in self.operators if value))

    def retrieval_hints(
        self, *, min_confidence: float = 0.9
    ) -> tuple[str, tuple[str, ...]]:
        """Return only high-precision hints suitable for retrieval reranking.

        The full sketch remains available for diagnostics. Low-confidence
        rule predictions must not displace a strong question-only BM25 hit.
        """
        if self.confidence < min_confidence:
            return "", ()
        return self.pattern, self.operator_hints()
