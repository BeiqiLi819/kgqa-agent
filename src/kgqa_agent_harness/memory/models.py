from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MemoryEpisode:
    episode_id: str
    dataset: str
    split: str
    sample_id: str
    parent_sample_id: str
    question: str
    normalized_question: str
    delexicalized_question: str
    anchors: tuple[dict[str, Any], ...]
    pattern: str
    operators: tuple[str, ...]
    tool_sequence: tuple[str, ...]
    relation_paths: tuple[dict[str, Any], ...]
    relation_prefixes: tuple[str, ...]
    anchor_types: tuple[str, ...]
    answer_types: tuple[str, ...]
    value_types: tuple[str, ...]
    max_hops: int
    has_cvt: bool
    query_graph_template: dict[str, Any]
    tool_plan_template: dict[str, Any]
    trace_summary: tuple[dict[str, Any], ...]
    proof_template: tuple[dict[str, Any], ...]
    plan_fingerprint: str
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryQuery:
    question: str
    dataset_filter: tuple[str, ...] = ()
    pattern_hint: str = ""
    operator_hints: tuple[str, ...] = ()
    topic_types: tuple[str, ...] = ()
    observed_relations: tuple[str, ...] = ()
    exclude_parent_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalHit:
    episode_id: str
    total_score: float
    bm25_score: float
    pattern_score: float
    operator_score: float
    type_score: float
    relation_score: float
    planner_example: dict[str, Any]
    dataset: str = ""
    parent_sample_id: str = ""


@dataclass(frozen=True)
class RetrievalWeights:
    bm25: float = 0.55
    pattern: float = 0.15
    operator: float = 0.15
    type: float = 0.10
    relation: float = 0.05

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class TrustedMemoryBuildOptions:
    manifest: str
    runtime_db: str
    executions: tuple[str, ...]
    output_dir: str
    progress_every: int = 1000
    expected_episode_count: int | None = None


@dataclass(frozen=True)
class RetrievalEvaluationOptions:
    memory_db: str
    queries: tuple[str, ...]
    output: str
    top_k: tuple[int, ...] = (1, 5, 10)
    candidate_pool: int = 200
    limit: int | None = None
    progress_every: int = 100
    dataset_filter: tuple[str, ...] = ()
    weights: RetrievalWeights = field(default_factory=RetrievalWeights)
    structural_hints: str = "predicted"
