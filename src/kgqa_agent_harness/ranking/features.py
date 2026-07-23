from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
import re

from ..agent.models import SlotGroundingCandidate
from ..policy.actions import normalize_value_type
from ..policy.models import AgentStateSignature, JointActionCandidate, StepRetrievalHit
from .models import ActionFeatureVector


_TOKEN_RE = re.compile(r"[a-z0-9]+")
NUMERIC_FEATURES = (
    "sketch_rank_reciprocal",
    "phrase_overlap",
    "relation_bm25",
    "specificity",
    "source_type_match",
    "target_type_match",
    "value_type_match",
    "direction_match",
    "operator_match",
    "source_coverage",
    "log_edge_count",
    "is_cvt",
    "is_schema_optional",
    "live_statistics_available",
    "heuristic_total",
    "heuristic_phrase",
    "heuristic_type",
    "heuristic_operator",
    "heuristic_memory",
    "step_memory_max",
    "step_memory_mean",
    "step_exact_support",
    "step_prefix_support",
)
CATEGORICAL_FEATURES = (
    "dataset",
    "pattern",
    "slot_role",
    "operator",
    "value_type",
    "direction",
    "output_kind",
    "relation_prefix",
    "cardinality_bucket",
    "previous_tool",
    "previous_relation_prefix",
    "input_arity",
    "source_kind",
    "decision_stage",
    "tool",
)


@lru_cache(maxsize=100_000)
def _tokens(value: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(str(value).casefold().replace("_", " ")))


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = {str(value) for value in left if value}
    right_set = {str(value) for value in right if value}
    return len(left_set & right_set) / len(left_set | right_set) if left_set and right_set else 0.0


def relation_prefix(relation: str) -> str:
    return str(relation).split(".", 1)[0] if relation else ""


def _action_similarity(left: JointActionCandidate, hit: StepRetrievalHit) -> float:
    action = left.action
    memory = hit.action
    parts = [float(action.tool == memory.tool), float(action.slot_role == memory.slot_role)]
    if action.relation_path or memory.relation_path:
        parts.extend(
            (
                float(action.relation_path == memory.relation_path),
                float(action.directions == memory.directions),
            )
        )
    if action.operator or memory.operator:
        parts.append(float(action.operator == memory.operator))
    if action.value_type or memory.value_type:
        parts.append(
            float(
                normalize_value_type(action.value_type)
                == normalize_value_type(memory.value_type)
            )
        )
    return sum(parts) / len(parts) if parts else 0.0


class StepMemoryFeatureIndex:
    """Precompiled per-state StepMemory features.

    The exporter evaluates hundreds of legal actions against the same memory
    hits.  Normalizing and unpacking those hits once avoids repeating object
    traversal and value-type parsing for every candidate.
    """

    def __init__(self, hits: Iterable[StepRetrievalHit] = ()) -> None:
        self.hits = tuple(hits)
        self.compiled = tuple(
            (
                float(hit.total_score),
                hit.action.tool,
                hit.action.slot_role,
                hit.action.relation_path,
                hit.action.directions,
                hit.action.operator,
                normalize_value_type(hit.action.value_type),
            )
            for hit in self.hits
        )
        self.exact_scores: dict[tuple[object, ...], float] = {}
        self.relation_scores: dict[tuple[object, ...], float] = {}
        self.tool_scores: dict[str, float] = {}
        self.role_scores: dict[str, float] = {}
        self.prefix_scores: dict[str, float] = {}
        self.prefix_counts: Counter[str] = Counter()
        self.feature_cache: dict[
            tuple[object, ...], tuple[float, float, int, int]
        ] = {}
        for score, tool, role, path, directions, operator, value_type in self.compiled:
            exact = (tool, role, path, directions, operator, value_type)
            relation = (path, directions)
            self.exact_scores[exact] = max(self.exact_scores.get(exact, 0.0), score)
            self.relation_scores[relation] = max(
                self.relation_scores.get(relation, 0.0), score
            )
            self.tool_scores[tool] = max(self.tool_scores.get(tool, 0.0), score)
            self.role_scores[role] = max(self.role_scores.get(role, 0.0), score)
            prefix = relation_prefix(path[0] if path else "")
            if prefix:
                self.prefix_scores[prefix] = max(
                    self.prefix_scores.get(prefix, 0.0), score
                )
                self.prefix_counts[prefix] += 1

    @staticmethod
    def _action_key(candidate: JointActionCandidate) -> tuple[object, ...]:
        action = candidate.action
        return (
            action.tool,
            action.slot_role,
            action.relation_path,
            action.directions,
            action.operator,
            normalize_value_type(action.value_type),
        )

    def proxy_score(self, candidate: JointActionCandidate) -> float:
        """Cheap deterministic score used only for hard-negative selection."""

        action = candidate.action
        exact = self.exact_scores.get(self._action_key(candidate), 0.0)
        relation = self.relation_scores.get(
            (action.relation_path, action.directions), 0.0
        )
        prefix = relation_prefix(action.relation_path[0] if action.relation_path else "")
        return max(
            exact,
            0.8 * relation,
            0.5 * self.tool_scores.get(action.tool, 0.0),
            0.3 * self.prefix_scores.get(prefix, 0.0),
            0.2 * self.role_scores.get(action.slot_role, 0.0),
        )

    def features(
        self, candidate: JointActionCandidate
    ) -> tuple[float, float, int, int]:
        action = candidate.action
        action_key = self._action_key(candidate)
        cached = self.feature_cache.get(action_key)
        if cached is not None:
            return cached
        candidate_value_type = normalize_value_type(action.value_type)
        similarities: list[float] = []
        exact_support = 0
        for score, tool, role, path, directions, operator, value_type in self.compiled:
            parts = 2
            matches = int(action.tool == tool) + int(action.slot_role == role)
            if action.relation_path or path:
                parts += 2
                matches += int(action.relation_path == path)
                matches += int(action.directions == directions)
            if action.operator or operator:
                parts += 1
                matches += int(action.operator == operator)
            if candidate_value_type or value_type:
                parts += 1
                matches += int(candidate_value_type == value_type)
            similarity = matches / parts
            similarities.append(score * similarity)
            exact_support += int(similarity >= 0.999)
        prefix = relation_prefix(action.relation_path[0] if action.relation_path else "")
        result = (
            max(similarities, default=0.0),
            sum(similarities) / len(similarities) if similarities else 0.0,
            exact_support,
            int(self.prefix_counts.get(prefix, 0)),
        )
        self.feature_cache[action_key] = result
        return result


def build_action_features(
    dataset: str,
    state: AgentStateSignature,
    candidate: JointActionCandidate,
    *,
    grounding: SlotGroundingCandidate | None = None,
    step_hits: Iterable[StepRetrievalHit] = (),
    step_memory_index: StepMemoryFeatureIndex | None = None,
) -> ActionFeatureVector:
    action = candidate.action
    option = candidate.relation_option
    relation_text = " ".join(
        (*action.relation_path, *(option.relation_names if option else ()))
    )
    phrase_tokens = _tokens(candidate.slot.phrase)
    relation_tokens = _tokens(relation_text)
    overlaps = phrase_tokens & relation_tokens
    memory_index = step_memory_index or StepMemoryFeatureIndex(step_hits)
    memory_max, memory_mean, exact_support, prefix_support = memory_index.features(
        candidate
    )
    prefix = relation_prefix(action.relation_path[0] if action.relation_path else "")
    previous_prefix = relation_prefix(state.previous_relations[-1]) if state.previous_relations else ""
    source_kind_counts = Counter(state.source_kinds)
    numeric = {
        "sketch_rank_reciprocal": 1.0 / (1.0 + candidate.sketch_rank),
        "phrase_overlap": _jaccard(phrase_tokens, relation_tokens),
        "relation_bm25": float(grounding.phrase_score if grounding else 0.0),
        "specificity": len(overlaps) / len(relation_tokens) if relation_tokens else 0.0,
        "source_type_match": float(bool(option and option.source_type in state.source_types)),
        "target_type_match": float(
            bool(option and candidate.slot.target_type and option.target_type == candidate.slot.target_type)
        ),
        "value_type_match": float(
            bool(
                option
                and candidate.slot.value_type
                and normalize_value_type(option.value_type)
                == normalize_value_type(candidate.slot.value_type)
            )
        ),
        "direction_match": float(
            not candidate.slot.direction
            or bool(action.directions and action.directions[0] == candidate.slot.direction)
        ),
        "operator_match": float(
            not candidate.slot.operator or action.operator == candidate.slot.operator
        ),
        "source_coverage": float(option.source_coverage if option else 1.0),
        "log_edge_count": __import__("math").log1p(option.edge_count if option else 0),
        "is_cvt": float(bool(option and (option.output_kind == "cvt" or option.has_cvt))),
        "is_schema_optional": float(bool(option and option.provenance.startswith("schema_"))),
        "live_statistics_available": float(
            bool(option and option.provenance != "live_edge_option_unweighted")
        ),
        "heuristic_total": float(grounding.total_score if grounding else 0.0),
        "heuristic_phrase": float(grounding.phrase_score if grounding else 0.0),
        "heuristic_type": float(grounding.type_score if grounding else 0.0),
        "heuristic_operator": float(grounding.operator_score if grounding else 0.0),
        "heuristic_memory": float(grounding.memory_score if grounding else 0.0),
        "step_memory_max": memory_max,
        "step_memory_mean": memory_mean,
        "step_exact_support": float(exact_support),
        "step_prefix_support": float(prefix_support),
    }
    categorical = {
        "dataset": dataset,
        "pattern": state.pattern,
        "slot_role": candidate.slot.role,
        "operator": action.operator or candidate.slot.operator,
        "value_type": normalize_value_type(
            action.value_type or candidate.slot.value_type
        ),
        "direction": action.directions[0] if action.directions else "none",
        "output_kind": action.output_kind or "structural",
        "relation_prefix": prefix,
        "cardinality_bucket": state.cardinality_bucket,
        "previous_tool": state.previous_tool or "none",
        "previous_relation_prefix": previous_prefix or "none",
        "input_arity": str(state.input_arity),
        "source_kind": source_kind_counts.most_common(1)[0][0] if source_kind_counts else "none",
        "decision_stage": state.decision_stage,
        "tool": action.tool,
    }
    return ActionFeatureVector(numeric=numeric, categorical=categorical)


def feature_schema() -> dict[str, object]:
    return {
        "version": "1",
        "numeric": list(NUMERIC_FEATURES),
        "categorical": list(CATEGORICAL_FEATURES),
        "contains_raw_relation_id": False,
    }


__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "StepMemoryFeatureIndex",
    "build_action_features",
    "feature_schema",
    "relation_prefix",
]
