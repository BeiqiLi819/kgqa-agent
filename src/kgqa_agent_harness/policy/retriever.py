from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable

from ..agent.models import QuerySketch
from .models import (
    AgentStateSignature,
    JointAction,
    PlanRetrievalHit,
    StepRetrievalHit,
)


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FTS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "with",
    }
)


def _fts_expression(value: str) -> str:
    all_tokens = list(dict.fromkeys(_TOKEN_RE.findall(str(value).casefold())))
    tokens = [token for token in all_tokens if token not in _FTS_STOPWORDS]
    if not tokens:
        tokens = all_tokens
    tokens = tokens[:48]
    return " OR ".join(f'"{token}"' for token in tokens)


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = {str(value) for value in left if str(value)}
    right_set = {str(value) for value in right if str(value)}
    return len(left_set & right_set) / len(left_set | right_set) if left_set and right_set else 0.0


class PolicyMemoryRetriever:
    def __init__(self, connection: sqlite3.Connection, path: Path) -> None:
        self.connection = connection
        self.path = path
        self._plan_candidate_cache_key: tuple[object, ...] | None = None
        self._plan_candidate_cache: tuple[tuple[str, float], ...] = ()

    @classmethod
    def open(cls, path: str | Path, *, read_only: bool = True) -> "PolicyMemoryRetriever":
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if read_only:
            connection = sqlite3.connect(
                f"file:{resolved}?mode=ro&immutable=1", uri=True
            )
        else:
            connection = sqlite3.connect(resolved)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA cache_size=-262144")
        connection.execute("PRAGMA mmap_size=2147483648")
        return cls(connection, resolved)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "PolicyMemoryRetriever":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def metadata(self) -> dict[str, str]:
        return {
            str(row["key"]): str(row["value"])
            for row in self.connection.execute("SELECT key,value FROM metadata ORDER BY key")
        }

    @staticmethod
    def _filters(
        dataset_filter: tuple[str, ...], exclude_parent_ids: tuple[str, ...], alias: str
    ) -> tuple[list[str], list[str]]:
        clauses: list[str] = []
        params: list[str] = []
        if dataset_filter:
            clauses.append(
                f"{alias}.dataset IN ({','.join('?' for _ in dataset_filter)})"
            )
            params.extend(dataset_filter)
        if exclude_parent_ids:
            clauses.append(
                f"{alias}.parent_sample_id NOT IN ({','.join('?' for _ in exclude_parent_ids)})"
            )
            params.extend(exclude_parent_ids)
        return clauses, params

    def retrieve_plans(
        self,
        question: str,
        *,
        top_k: int = 5,
        candidate_pool: int = 200,
        dataset_filter: tuple[str, ...] = (),
        exclude_parent_ids: tuple[str, ...] = (),
        max_per_parent: int = 1,
    ) -> list[PlanRetrievalHit]:
        expression = _fts_expression(question)
        if not expression or top_k <= 0:
            return []
        clauses, params = self._filters(dataset_filter, exclude_parent_ids, "p")
        where = ["plan_fts MATCH ?", *clauses]
        rows = self.connection.execute(
            "SELECT p.*,plan_fts.rank bm25_rank "
            "FROM plan_fts JOIN plan_episode p ON p.episode_id=plan_fts.episode_id "
            f"WHERE {' AND '.join(where)} "
            "AND plan_fts.rank MATCH 'bm25(0.0,1.0,2.0)' "
            "ORDER BY plan_fts.rank,p.episode_id LIMIT ?",
            [expression, *params, max(top_k, candidate_pool)],
        ).fetchall()
        raw = [max(0.0, -float(row["bm25_rank"])) for row in rows]
        maximum = max(raw, default=0.0)
        self._plan_candidate_cache_key = (
            question,
            dataset_filter,
            exclude_parent_ids,
            max(top_k, candidate_pool),
        )
        self._plan_candidate_cache = tuple(
            (
                str(row["episode_id"]),
                score / maximum if maximum else 0.0,
            )
            for row, score in zip(rows, raw, strict=True)
        )
        hits: list[PlanRetrievalHit] = []
        parents: dict[str, int] = {}
        for row, score in zip(rows, raw, strict=True):
            parent = str(row["parent_sample_id"])
            if max_per_parent > 0 and parents.get(parent, 0) >= max_per_parent:
                continue
            normalized_score = score / maximum if maximum else 0.0
            hits.append(
                PlanRetrievalHit(
                    episode_id=str(row["episode_id"]),
                    dataset=str(row["dataset"]),
                    parent_sample_id=parent,
                    score=normalized_score,
                    bm25_score=normalized_score,
                    sketch=QuerySketch.from_dict(json.loads(str(row["sketch_json"]))),
                )
            )
            parents[parent] = parents.get(parent, 0) + 1
            if len(hits) >= top_k:
                break
        return hits

    def _cached_plan_step_rows(
        self,
        question: str,
        *,
        candidate_pool: int,
        dataset_filter: tuple[str, ...],
        exclude_parent_ids: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        key = self._plan_candidate_cache_key
        if (
            key is None
            or key[0] != question
            or key[1] != dataset_filter
            or key[2] != exclude_parent_ids
            or int(key[3]) < candidate_pool
        ):
            return []
        plan_scores = dict(self._plan_candidate_cache)
        plan_ids = tuple(plan_scores)
        if not plan_ids:
            return []
        rows: list[dict[str, Any]] = []
        for offset in range(0, len(plan_ids), 800):
            batch = plan_ids[offset : offset + 800]
            placeholders = ",".join("?" for _ in batch)
            for row in self.connection.execute(
                "SELECT s.* FROM step_episode s "
                f"WHERE s.plan_episode_id IN ({placeholders}) "
                "ORDER BY s.plan_episode_id,s.step_index",
                batch,
            ):
                value = dict(row)
                value["bm25_rank"] = -plan_scores.get(
                    str(row["plan_episode_id"]), 0.0
                )
                rows.append(value)
        return rows

    def _structural_step_rows(
        self,
        state: AgentStateSignature,
        *,
        candidate_pool: int,
        dataset_filter: tuple[str, ...],
        exclude_parent_ids: tuple[str, ...],
    ) -> list[sqlite3.Row]:
        clauses, params = self._filters(dataset_filter, exclude_parent_ids, "s")
        signals: list[str] = []
        if state.slot_role:
            signals.append("s.slot_role=?")
            params.insert(0, state.slot_role)
        if state.operator:
            signals.append("s.operator=?")
            params.insert(len(signals) - 1, state.operator)
        if not signals:
            return []
        where = [f"({' OR '.join(signals)})", *clauses]
        return self.connection.execute(
            "SELECT s.*,0.0 bm25_rank FROM step_episode s "
            f"WHERE {' AND '.join(where)} ORDER BY s.step_pk LIMIT ?",
            [*params, candidate_pool],
        ).fetchall()

    def retrieve_steps(
        self,
        question: str,
        state: AgentStateSignature,
        *,
        top_k: int = 50,
        candidate_pool: int = 200,
        dataset_filter: tuple[str, ...] = (),
        exclude_parent_ids: tuple[str, ...] = (),
        max_per_parent: int = 0,
    ) -> list[StepRetrievalHit]:
        if top_k <= 0 or candidate_pool <= 0:
            return []
        expression = _fts_expression(f"{question} {state.slot_phrase}")
        clauses, params = self._filters(dataset_filter, exclude_parent_ids, "s")
        rows: list[sqlite3.Row | dict[str, Any]] = self._cached_plan_step_rows(
            question,
            candidate_pool=candidate_pool,
            dataset_filter=dataset_filter,
            exclude_parent_ids=exclude_parent_ids,
        )
        if expression and not rows:
            where = ["step_fts MATCH ?", *clauses]
            rows = self.connection.execute(
                "SELECT s.*,step_fts.rank bm25_rank "
                "FROM step_fts JOIN step_episode s ON s.episode_id=step_fts.episode_id "
                f"WHERE {' AND '.join(where)} "
                "AND step_fts.rank MATCH 'bm25(0.0,1.0,2.0,1.5,0.2)' "
                "ORDER BY step_fts.rank,s.episode_id LIMIT ?",
                [expression, *params, candidate_pool],
            ).fetchall()
        if not rows:
            rows = self._structural_step_rows(
                state,
                candidate_pool=candidate_pool,
                dataset_filter=dataset_filter,
                exclude_parent_ids=exclude_parent_ids,
            )
        raw = [max(0.0, -float(row["bm25_rank"])) for row in rows]
        maximum = max(raw, default=0.0)
        hits: list[StepRetrievalHit] = []
        for row, raw_score in zip(rows, raw, strict=True):
            memory_state = AgentStateSignature.from_dict(json.loads(str(row["state_json"])))
            components = {
                "role": float(state.slot_role == memory_state.slot_role),
                "phrase": _jaccard(
                    _TOKEN_RE.findall(state.slot_phrase.casefold()),
                    _TOKEN_RE.findall(memory_state.slot_phrase.casefold()),
                ),
                "operator": float(bool(state.operator) and state.operator == memory_state.operator),
                "value_type": float(
                    bool(state.value_type) and state.value_type == memory_state.value_type
                ),
                "source_type": _jaccard(state.source_types, memory_state.source_types),
                "previous_relation": _jaccard(
                    state.previous_relations, memory_state.previous_relations
                ),
                "prefix": _jaccard(
                    state.observed_relation_prefixes,
                    memory_state.observed_relation_prefixes,
                ),
                "cardinality": float(
                    state.cardinality_bucket == memory_state.cardinality_bucket
                ),
                "source_kind": _jaccard(state.source_kinds, memory_state.source_kinds),
                "previous_tool": float(
                    bool(state.previous_tool)
                    and state.previous_tool == memory_state.previous_tool
                ),
                "input_arity": float(state.input_arity == memory_state.input_arity),
                "stage": float(state.decision_stage == memory_state.decision_stage),
            }
            active_weights = {
                "role": 0.30 if state.slot_role else 0.0,
                "phrase": 0.10 if state.slot_phrase else 0.0,
                "operator": 0.15 if state.operator else 0.0,
                "value_type": 0.10 if state.value_type else 0.0,
                "source_type": 0.15 if state.source_types else 0.0,
                "previous_relation": 0.10 if state.previous_relations else 0.0,
                "prefix": 0.10 if state.observed_relation_prefixes else 0.0,
                "cardinality": 0.06,
                "source_kind": 0.06 if state.source_kinds else 0.0,
                "previous_tool": 0.06 if state.previous_tool else 0.0,
                "input_arity": 0.04,
                "stage": 0.08 if state.decision_stage else 0.0,
            }
            denominator = sum(active_weights.values())
            state_score = (
                sum(active_weights[key] * components[key] for key in active_weights)
                / denominator
                if denominator
                else 0.0
            )
            bm25_score = raw_score / maximum if maximum else 0.0
            total = 0.55 * bm25_score + 0.45 * state_score
            hits.append(
                StepRetrievalHit(
                    episode_id=str(row["episode_id"]),
                    dataset=str(row["dataset"]),
                    parent_sample_id=str(row["parent_sample_id"]),
                    total_score=total,
                    bm25_score=bm25_score,
                    state_score=state_score,
                    action=JointAction.from_dict(json.loads(str(row["action_json"]))),
                    state=memory_state,
                )
            )
        hits.sort(
            key=lambda hit: (-hit.total_score, -hit.bm25_score, hit.episode_id)
        )
        selected: list[StepRetrievalHit] = []
        parents: dict[str, int] = {}
        for hit in hits:
            if max_per_parent > 0 and parents.get(hit.parent_sample_id, 0) >= max_per_parent:
                continue
            selected.append(hit)
            parents[hit.parent_sample_id] = parents.get(hit.parent_sample_id, 0) + 1
            if len(selected) >= top_k:
                break
        return selected


__all__ = ["PolicyMemoryRetriever"]
