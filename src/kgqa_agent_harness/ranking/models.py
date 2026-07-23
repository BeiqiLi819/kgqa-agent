from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..policy.models import AgentStateSignature, JointAction


@dataclass(frozen=True)
class RankingGroup:
    group_id: str
    partition: str
    dataset: str
    parent_sample_id: str
    plan_episode_id: str
    step_episode_id: str
    step_index: int
    delexicalized_question: str
    state: AgentStateSignature
    gold_action: JointAction
    candidate_count: int
    positive_count: int
    training_eligible: bool
    failure_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["state"] = self.state.to_dict()
        value["gold_action"] = self.gold_action.to_dict()
        return value


@dataclass(frozen=True)
class ActionFeatureVector:
    numeric: dict[str, float]
    categorical: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {"numeric": dict(self.numeric), "categorical": dict(self.categorical)}


@dataclass(frozen=True)
class RankingCandidate:
    group_id: str
    candidate_id: str
    action: JointAction
    option_id: str
    label: int
    hard_negative: bool
    selected_for_training: bool
    features: ActionFeatureVector

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "candidate_id": self.candidate_id,
            "action": self.action.to_dict(),
            "option_id": self.option_id,
            "label": self.label,
            "hard_negative": self.hard_negative,
            "selected_for_training": self.selected_for_training,
            "features": self.features.to_dict(),
        }


@dataclass(frozen=True)
class RankingExportOptions:
    manifest: str
    policy_memory: str
    executions: tuple[str, ...]
    validation_executions: tuple[str, ...]
    output_dir: str
    plan_top_k: int = 5
    candidate_pool: int = 200
    step_memory_top_k: int = 64
    max_ordinary_negatives: int = 256
    seed: int = 17
    progress_every: int = 1000
    limit: int | None = None


@dataclass(frozen=True)
class RankingValidationExportOptions:
    manifest: str
    policy_memory: str
    validation_executions: tuple[str, ...]
    output_dir: str
    plan_top_k: int = 5
    candidate_pool: int = 200
    step_memory_top_k: int = 64
    seed: int = 17
    progress_every: int = 1000
    limit: int | None = None


@dataclass(frozen=True)
class RankerTrainingOptions:
    ranking_data: str
    output_dir: str
    validation_ranking_data: str = ""
    scope: str = "global-and-domain"
    oof_folds: int = 5
    num_threads: int = 8
    seed: int = 17


@dataclass(frozen=True)
class RankerEvaluationOptions:
    manifest: str
    runtime_db: str
    policy_memory: str
    ranker_dir: str
    queries: tuple[str, ...]
    output: str
    top_k: tuple[int, ...] = (1, 5, 10)
    plan_top_k: int = 5
    candidate_pool: int = 200
    step_memory_top_k: int = 64
    bootstrap_samples: int = 1000
    seed: int = 17
    progress_every: int = 25
    limit: int | None = None


__all__ = [
    "ActionFeatureVector",
    "RankerEvaluationOptions",
    "RankerTrainingOptions",
    "RankingCandidate",
    "RankingExportOptions",
    "RankingValidationExportOptions",
    "RankingGroup",
]
