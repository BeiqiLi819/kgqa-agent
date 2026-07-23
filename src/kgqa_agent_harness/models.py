from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


DatasetView = Literal["offline_gold", "inference"]


@dataclass(frozen=True)
class GoldAnswer:
    value: str
    kind: str = "entity"
    label: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormalQuery:
    kind: str
    value: Any
    query_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetRecord:
    dataset: str
    split: str
    sample_id: str
    question: str
    topic_entities: tuple[dict[str, Any], ...] = ()
    topic_entities_public: bool = False
    formal_queries: tuple[FormalQuery, ...] = ()
    answers: tuple[GoldAnswer, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def for_view(self, view: DatasetView) -> "DatasetRecord":
        if view == "offline_gold":
            return self
        if view != "inference":
            raise ValueError(f"unknown dataset view: {view}")
        return DatasetRecord(
            dataset=self.dataset,
            split=self.split,
            sample_id=self.sample_id,
            question=self.question,
            topic_entities=self.topic_entities if self.topic_entities_public else (),
            topic_entities_public=self.topic_entities_public,
            metadata={
                key: value
                for key, value in self.metadata.items()
                if key in {"compositionality_type", "domains", "difficulty"}
            },
        )


@dataclass(frozen=True)
class QueryNode:
    node_id: str
    kind: str
    value: str = ""
    value_type: str = ""
    label: str = ""
    roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryEdge:
    edge_id: str
    head: str
    relation: str
    tail: str
    group: str = "main"


@dataclass(frozen=True)
class QueryConstraint:
    constraint_id: str
    kind: str
    source: str
    operator: str
    value: str
    value_type: str = ""
    relation_path: tuple[str, ...] = ()
    allow_missing: bool = False
    values: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryOrdering:
    variable: str
    direction: str
    value_type: str = ""
    cast: str = ""


@dataclass
class QueryGraph:
    dataset: str
    split: str
    sample_id: str
    question: str
    nodes: list[QueryNode]
    edges: list[QueryEdge]
    answer_slots: list[str]
    anchors: list[str]
    type_constraints: list[QueryConstraint] = field(default_factory=list)
    literal_constraints: list[QueryConstraint] = field(default_factory=list)
    temporal_constraints: list[QueryConstraint] = field(default_factory=list)
    union_groups: list[str] = field(default_factory=list)
    ordering: list[QueryOrdering] = field(default_factory=list)
    aggregation: str = ""
    group_by: list[str] = field(default_factory=list)
    having_constraints: list[QueryConstraint] = field(default_factory=list)
    limit: int | None = None
    offset: int = 0
    distinct: bool = True
    source_formal_kind: str = ""
    source_formal: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QueryGraph":
        return cls(
            dataset=str(value["dataset"]),
            split=str(value["split"]),
            sample_id=str(value["sample_id"]),
            question=str(value.get("question", "")),
            nodes=[QueryNode(**item) for item in value.get("nodes", [])],
            edges=[QueryEdge(**item) for item in value.get("edges", [])],
            answer_slots=list(value.get("answer_slots", [])),
            anchors=list(value.get("anchors", [])),
            type_constraints=[QueryConstraint(**item) for item in value.get("type_constraints", [])],
            literal_constraints=[QueryConstraint(**item) for item in value.get("literal_constraints", [])],
            temporal_constraints=[QueryConstraint(**item) for item in value.get("temporal_constraints", [])],
            union_groups=list(value.get("union_groups", [])),
            ordering=[QueryOrdering(**item) for item in value.get("ordering", [])],
            aggregation=str(value.get("aggregation", "")),
            group_by=list(value.get("group_by", [])),
            having_constraints=[
                QueryConstraint(**item) for item in value.get("having_constraints", [])
            ],
            limit=value.get("limit"),
            offset=int(value.get("offset", 0)),
            distinct=bool(value.get("distinct", True)),
            source_formal_kind=str(value.get("source_formal_kind", "")),
            source_formal=value.get("source_formal"),
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    tool: str
    inputs: tuple[str, ...]
    output: str
    relation_path: tuple[str, ...] = ()
    directions: tuple[str, ...] = ()
    operator: str = ""
    value: str = ""
    value_type: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()


@dataclass
class ToolPlan:
    dataset: str
    split: str
    sample_id: str
    question: str
    calls: list[ToolCall]
    projection: list[str]
    distinct: bool = True
    query_graph: QueryGraph | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ToolPlan":
        graph = value.get("query_graph")
        return cls(
            dataset=str(value["dataset"]),
            split=str(value["split"]),
            sample_id=str(value["sample_id"]),
            question=str(value.get("question", "")),
            calls=[
                ToolCall(
                    call_id=str(item["call_id"]),
                    tool=str(item["tool"]),
                    inputs=tuple(item.get("inputs", [])),
                    output=str(item.get("output", "")),
                    relation_path=tuple(item.get("relation_path", [])),
                    directions=tuple(item.get("directions", [])),
                    operator=str(item.get("operator", "")),
                    value=str(item.get("value", "")),
                    value_type=str(item.get("value_type", "")),
                    arguments=dict(item.get("arguments", {})),
                    depends_on=tuple(item.get("depends_on", [])),
                )
                for item in value.get("calls", [])
            ],
            projection=list(value.get("projection", [])),
            distinct=bool(value.get("distinct", True)),
            query_graph=QueryGraph.from_dict(graph) if graph else None,
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True)
class ProofBundle:
    answer: str
    edges: tuple[dict[str, Any], ...] = ()
    attributes: tuple[dict[str, Any], ...] = ()


@dataclass
class ToolResult:
    output_ids: list[str] = field(default_factory=list)
    binding_rows: list[dict[str, Any]] = field(default_factory=list)
    proof_bundles: list[ProofBundle] = field(default_factory=list)
    input_count: int = 0
    output_count: int = 0
    elapsed_ms: float = 0.0
    status: str = "success"
    error: str = ""


@dataclass(frozen=True)
class ExecutionTraceStep:
    call_id: str
    tool: str
    input_count: int
    output_count: int
    elapsed_ms: float
    status: str
    samples: tuple[dict[str, Any], ...] = ()
    error: str = ""


@dataclass
class ExecutionResult:
    sample_id: str
    status: str
    answers: list[str]
    answer_labels: list[str]
    bindings: list[dict[str, Any]]
    proof_bundles: list[ProofBundle]
    trace: list[ExecutionTraceStep]
    elapsed_ms: float
    metrics: dict[str, float] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
