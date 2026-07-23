from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import json
from typing import Any

from ..agent.models import QuerySketch, RelationOption, RelationSlot


def _stable_id(prefix: str, value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class AgentStateSignature:
    pattern: str
    slot_id: str
    slot_role: str
    slot_phrase: str
    operator: str = ""
    value_type: str = ""
    source_types: tuple[str, ...] = ()
    previous_relations: tuple[str, ...] = ()
    cardinality_bucket: str = "0"
    observed_relation_prefixes: tuple[str, ...] = ()
    input_arity: int = 0
    source_kinds: tuple[str, ...] = ()
    previous_tool: str = ""
    decision_stage: str = "direct"

    @property
    def state_id(self) -> str:
        return _stable_id("state_", self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AgentStateSignature":
        return cls(
            pattern=str(value.get("pattern") or ""),
            slot_id=str(value.get("slot_id") or ""),
            slot_role=str(value.get("slot_role") or ""),
            slot_phrase=str(value.get("slot_phrase") or ""),
            operator=str(value.get("operator") or ""),
            value_type=str(value.get("value_type") or ""),
            source_types=tuple(str(item) for item in value.get("source_types", ()) if item),
            previous_relations=tuple(
                str(item) for item in value.get("previous_relations", ()) if item
            ),
            cardinality_bucket=str(value.get("cardinality_bucket") or "0"),
            observed_relation_prefixes=tuple(
                str(item)
                for item in value.get("observed_relation_prefixes", ())
                if item
            ),
            input_arity=int(value.get("input_arity") or 0),
            source_kinds=tuple(
                str(item) for item in value.get("source_kinds", ()) if item
            ),
            previous_tool=str(value.get("previous_tool") or ""),
            decision_stage=str(value.get("decision_stage") or "direct"),
        )


@dataclass(frozen=True)
class JointAction:
    tool: str
    slot_role: str
    relation_path: tuple[str, ...] = ()
    directions: tuple[str, ...] = ()
    operator: str = ""
    value_type: str = ""
    output_kind: str = ""
    target_type: str = ""
    allow_missing: bool = False

    @property
    def action_id(self) -> str:
        return _stable_id("action_", self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "JointAction":
        return cls(
            tool=str(value.get("tool") or ""),
            slot_role=str(value.get("slot_role") or ""),
            relation_path=tuple(str(item) for item in value.get("relation_path", ()) if item),
            directions=tuple(str(item) for item in value.get("directions", ()) if item),
            operator=str(value.get("operator") or ""),
            value_type=str(value.get("value_type") or ""),
            output_kind=str(value.get("output_kind") or ""),
            target_type=str(value.get("target_type") or ""),
            allow_missing=bool(value.get("allow_missing")),
        )


@dataclass(frozen=True)
class PostconditionSummary:
    status: str
    input_cardinality: str
    output_cardinality: str
    output_kind: str = ""
    target_type: str = ""
    constraint_proved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PostconditionSummary":
        return cls(
            status=str(value.get("status") or ""),
            input_cardinality=str(value.get("input_cardinality") or "0"),
            output_cardinality=str(value.get("output_cardinality") or "0"),
            output_kind=str(value.get("output_kind") or ""),
            target_type=str(value.get("target_type") or ""),
            constraint_proved=bool(value.get("constraint_proved")),
        )


@dataclass(frozen=True)
class PlanMemoryEpisode:
    episode_id: str
    trusted_episode_id: str
    dataset: str
    split: str
    sample_id: str
    parent_sample_id: str
    question: str
    normalized_question: str
    delexicalized_question: str
    plan_fingerprint: str
    sketch: QuerySketch

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["sketch"] = self.sketch.to_dict()
        return value


@dataclass(frozen=True)
class StepMemoryEpisode:
    episode_id: str
    plan_episode_id: str
    trusted_episode_id: str
    dataset: str
    parent_sample_id: str
    question: str
    delexicalized_question: str
    step_index: int
    state: AgentStateSignature
    slot: RelationSlot
    action: JointAction
    postcondition: PostconditionSummary
    observed_option_count: int
    gold_option_provenance: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["state"] = self.state.to_dict()
        value["slot"] = self.slot.to_dict()
        value["action"] = self.action.to_dict()
        value["postcondition"] = self.postcondition.to_dict()
        return value


@dataclass(frozen=True)
class PolicyMemoryBuildOptions:
    trusted_memory: str
    runtime_db: str
    executions: tuple[str, ...]
    output_dir: str
    resume: bool = False
    progress_every: int = 1000
    timeout_ms: int = 30_000
    observation_cache_size: int = 20_000
    live_observation_max_sources: int = 10_000


@dataclass(frozen=True)
class PolicyOptionRepairOptions:
    policy_memory: str
    runtime_db: str
    apply: bool = False
    progress_every: int = 100


@dataclass(frozen=True)
class PlanRetrievalHit:
    episode_id: str
    dataset: str
    parent_sample_id: str
    score: float
    bm25_score: float
    sketch: QuerySketch


@dataclass(frozen=True)
class StepRetrievalHit:
    episode_id: str
    dataset: str
    parent_sample_id: str
    total_score: float
    bm25_score: float
    state_score: float
    action: JointAction
    state: AgentStateSignature


@dataclass(frozen=True)
class OperationSketchEvaluationOptions:
    manifest: str
    policy_memory: str
    queries: tuple[str, ...]
    output: str
    top_k: tuple[int, ...] = (1, 5, 10)
    candidate_pool: int = 200
    limit: int | None = None
    progress_every: int = 100
    dataset_filter: tuple[str, ...] = ()


@dataclass(frozen=True)
class JointActionEvaluationOptions:
    manifest: str
    runtime_db: str
    policy_memory: str
    queries: tuple[str, ...]
    output: str
    top_k: tuple[int, ...] = (1, 5, 10)
    candidate_pool: int = 200
    plan_top_k: int = 5
    step_memory_top_k: int = 50
    limit: int | None = None
    progress_every: int = 25
    dataset_filter: tuple[str, ...] = ()


@dataclass(frozen=True)
class RankedJointAction:
    action: JointAction
    relation_option: RelationOption | None
    total_score: float
    grounding_score: float = 0.0
    step_memory_score: float = 0.0
    memory_support_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "relation_option": self.relation_option.to_dict() if self.relation_option else None,
            "total_score": self.total_score,
            "grounding_score": self.grounding_score,
            "step_memory_score": self.step_memory_score,
            "memory_support_count": self.memory_support_count,
        }


@dataclass(frozen=True)
class JointActionCandidate:
    action: JointAction
    relation_option: RelationOption | None
    slot: RelationSlot
    sketch_rank: int = 0

    @cached_property
    def candidate_id(self) -> str:
        return _stable_id(
            "candidate_",
            {
                "action": self.action.to_dict(),
                "option_id": self.relation_option.option_id
                if self.relation_option
                else "__none__",
                "slot_id": self.slot.slot_id,
                "sketch_rank": self.sketch_rank,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "action": self.action.to_dict(),
            "relation_option": (
                self.relation_option.to_dict() if self.relation_option else None
            ),
            "slot": self.slot.to_dict(),
            "sketch_rank": self.sketch_rank,
        }
