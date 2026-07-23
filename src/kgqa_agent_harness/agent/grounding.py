from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import math
import re
from typing import Any

from .models import (
    RelationOption,
    RelationSlot,
    SlotGroundingCandidate,
    SlotGroundingResult,
)


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "in", "is", "of", "on", "or", "that",
    "the", "to", "was", "were", "what", "when", "which", "who", "with",
}
_LITERAL_TYPES = {"number", "percentage", "date", "datetime", "string", "literal"}


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall(str(value).casefold().replace("_", " "))
        if token not in _STOPWORDS
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def _type_score(expected: str, observed: str) -> float:
    expected = str(expected or "")
    observed = str(observed or "")
    if not expected or not observed:
        return 0.0
    if expected == observed:
        return 1.0
    expected_tokens = _tokens(expected)
    observed_tokens = _tokens(observed)
    if expected_tokens and observed_tokens:
        return _jaccard(expected_tokens, observed_tokens)
    return 0.0


def _value_type_score(expected: str, observed: str) -> float:
    expected = str(expected or "").casefold()
    observed = str(observed or "").casefold()
    if not expected:
        return 1.0
    if expected == observed:
        return 1.0
    if expected in {"date", "datetime", "year", "time"} and observed == "date":
        return 1.0
    if expected in {"number", "percentage", "rate", "float", "integer"} and observed == "number":
        return 1.0
    return 0.0


def _memory_path_scores(
    options: tuple[RelationOption, ...], memory_hits: Iterable[Any]
) -> tuple[dict[str, float], Counter[str]]:
    scores: dict[str, float] = {option.option_id: 0.0 for option in options}
    supports: Counter[str] = Counter()
    for rank, hit in enumerate(memory_hits, 1):
        example = getattr(hit, "planner_example", None)
        if not isinstance(example, dict):
            continue
        hit_score = float(getattr(hit, "total_score", 0.0) or 0.0)
        weight = max(hit_score, 0.05) / math.sqrt(rank)
        for path in example.get("relation_paths", []):
            relations = tuple(str(value) for value in path.get("relations", ()) if value)
            directions = tuple(str(value) for value in path.get("directions", ()) if value)
            if not relations:
                continue
            for option in options:
                if relations == option.relation_path and (
                    not directions or directions == option.directions
                ):
                    scores[option.option_id] += weight
                    supports[option.option_id] += 1
                elif (
                    option.output_kind == "cvt"
                    and relations[:1] == option.relation_path
                    and (not directions or directions[:1] == option.directions)
                ):
                    scores[option.option_id] += weight * 0.75
                    supports[option.option_id] += 1
                elif set(relations) == set(option.relation_path):
                    scores[option.option_id] += weight * 0.5
                    supports[option.option_id] += 1
    maximum = max(scores.values(), default=0.0)
    if maximum > 0.0:
        scores = {key: value / maximum for key, value in scores.items()}
    return scores, supports


@dataclass(frozen=True)
class GroundingWeights:
    phrase: float = 0.35
    memory: float = 0.25
    type: float = 0.15
    operator: float = 0.15
    direction: float = 0.05
    specificity: float = 0.03
    coverage: float = 0.02


class SlotRelationGrounder:
    """Rank only relation paths observed on the current candidate set."""

    def __init__(self, weights: GroundingWeights | None = None) -> None:
        self.weights = weights or GroundingWeights()

    @staticmethod
    def _operator_compatibility(slot: RelationSlot, option: RelationOption) -> float:
        if slot.role in {"attribute_relation", "constraint_relation"}:
            expects_literal = bool(slot.value or slot.value_type) or slot.operator in {
                "<", "<=", ">", ">=",
            }
            if expects_literal:
                if option.output_kind != "literal":
                    return 0.0
                return _value_type_score(slot.value_type, option.value_type)
            return 1.0 if option.output_kind in {"entity", "literal"} else 0.0
        if slot.role in {"set_relation", "projection_relation"}:
            return 1.0 if option.output_kind == "entity" else 0.0
        return 1.0 if option.output_kind != "cvt" else 0.0

    def ground(
        self,
        slot: RelationSlot,
        options: Iterable[RelationOption | dict[str, Any]],
        *,
        memory_hits: Iterable[Any] = (),
        top_k: int = 10,
    ) -> SlotGroundingResult:
        observed = tuple(
            option if isinstance(option, RelationOption) else RelationOption.from_dict(option)
            for option in options
        )
        if not observed:
            return SlotGroundingResult(
                slot=slot,
                candidates=(),
                observed_option_count=0,
                status="no_relation_options",
                error="the current entity set has no observed relation options",
            )
        memory_scores, support_counts = _memory_path_scores(observed, memory_hits)
        phrase_tokens = _tokens(slot.phrase)
        ranked: list[SlotGroundingCandidate] = []
        for option in observed:
            relation_text = " ".join((*option.relation_path, *option.relation_names))
            relation_tokens = _tokens(relation_text)
            phrase_score = _jaccard(phrase_tokens, relation_tokens)
            matched_phrase_tokens = len(phrase_tokens & relation_tokens)
            specificity_score = (
                matched_phrase_tokens / len(relation_tokens) if relation_tokens else 0.0
            )
            type_component = _type_score(slot.target_type, option.target_type)
            operator_component = self._operator_compatibility(slot, option)
            direction_component = (
                float(bool(option.directions) and option.directions[0] == slot.direction)
                if slot.direction
                else 0.0
            )
            coverage_component = math.sqrt(max(0.0, min(1.0, option.source_coverage)))
            components = {
                "phrase": phrase_score,
                "memory": memory_scores.get(option.option_id, 0.0),
                "type": type_component,
                "operator": operator_component,
                "direction": direction_component,
                "specificity": specificity_score,
                "coverage": coverage_component,
            }
            active = {
                "phrase": bool(phrase_tokens),
                "memory": any(memory_scores.values()),
                "type": bool(slot.target_type and option.target_type),
                "operator": slot.role in {
                    "set_relation", "projection_relation", "attribute_relation", "constraint_relation",
                },
                "direction": bool(slot.direction),
                "specificity": bool(phrase_tokens),
                "coverage": True,
            }
            denominator = sum(
                getattr(self.weights, name) for name, enabled in active.items() if enabled
            )
            total = (
                sum(
                    getattr(self.weights, name) * components[name]
                    for name, enabled in active.items()
                    if enabled
                )
                / denominator
                if denominator
                else 0.0
            )
            ranked.append(
                SlotGroundingCandidate(
                    slot_id=slot.slot_id,
                    option=option,
                    total_score=total,
                    phrase_score=phrase_score,
                    memory_score=components["memory"],
                    type_score=type_component,
                    operator_score=operator_component,
                    direction_score=direction_component,
                    specificity_score=specificity_score,
                    coverage_score=coverage_component,
                    memory_support_count=support_counts[option.option_id],
                )
            )
        ranked.sort(
            key=lambda candidate: (
                -candidate.total_score,
                -candidate.memory_score,
                -candidate.phrase_score,
                candidate.option.edge_count,
                candidate.option.option_id,
            )
        )
        if top_k > 0:
            ranked = ranked[:top_k]
        return SlotGroundingResult(
            slot=slot,
            candidates=tuple(ranked),
            observed_option_count=len(observed),
        )
