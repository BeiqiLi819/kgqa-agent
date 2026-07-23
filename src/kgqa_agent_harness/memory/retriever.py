from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable

from .models import MemoryQuery, RetrievalHit, RetrievalWeights


_TOKEN_RE = re.compile(r"[0-9a-z_]+")


def _tokens(value: str) -> list[str]:
    return list(dict.fromkeys(_TOKEN_RE.findall(str(value).casefold())))


def _fts_expression(query: MemoryQuery) -> str:
    values = _tokens(query.question)
    for relation in query.observed_relations:
        values.extend(_tokens(str(relation).replace(".", " ")))
    values = list(dict.fromkeys(values))[:96]
    return " OR ".join(f'"{value.replace(chr(34), chr(34) * 2)}"' for value in values)


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _chunks(values: list[int], size: int = 800):
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


class MemoryRetriever:
    """Read-only BM25 retrieval followed by typed structural reranking."""

    def __init__(self, connection: sqlite3.Connection, path: Path) -> None:
        self.connection = connection
        self.path = path
        self.connection.row_factory = sqlite3.Row
        self._validate_schema()

    @classmethod
    def open(cls, memory_db: str | Path, *, read_only: bool = True) -> "MemoryRetriever":
        path = Path(memory_db).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if read_only:
            connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        else:
            connection = sqlite3.connect(path)
        return cls(connection, path)

    def __enter__(self) -> "MemoryRetriever":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _validate_schema(self) -> None:
        tables = {
            str(row[0])
            for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            )
        }
        required = {
            "episode",
            "episode_operator",
            "episode_relation",
            "episode_type",
            "memory_fts",
            "metadata",
        }
        missing = required - tables
        if missing:
            raise ValueError(f"invalid memory database; missing tables: {sorted(missing)}")
        version = self.connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if version is None:
            raise ValueError("memory database has no schema_version")

    def metadata(self) -> dict[str, str]:
        return {
            str(row[0]): str(row[1])
            for row in self.connection.execute("SELECT key,value FROM metadata ORDER BY key")
        }

    @staticmethod
    def _filters(query: MemoryQuery, *, alias: str = "e") -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if query.dataset_filter:
            placeholders = ",".join("?" for _ in query.dataset_filter)
            clauses.append(f"{alias}.dataset IN ({placeholders})")
            params.extend(query.dataset_filter)
        if query.exclude_parent_ids:
            placeholders = ",".join("?" for _ in query.exclude_parent_ids)
            clauses.append(f"{alias}.parent_sample_id NOT IN ({placeholders})")
            params.extend(query.exclude_parent_ids)
        return clauses, params

    def _bm25_candidates(
        self, query: MemoryQuery, candidate_pool: int
    ) -> tuple[list[dict[str, Any]], bool]:
        expression = _fts_expression(query)
        if not expression:
            return [], False
        clauses, params = self._filters(query)
        where = ["memory_fts MATCH ?", *clauses]
        sql = (
            "SELECT e.*,bm25(memory_fts,0.0,1.0,2.0,0.3) bm25_rank "
            "FROM memory_fts JOIN episode e ON e.episode_id=memory_fts.episode_id "
            f"WHERE {' AND '.join(where)} ORDER BY bm25_rank,e.episode_id LIMIT ?"
        )
        rows = self.connection.execute(
            sql, [expression, *params, max(1, int(candidate_pool))]
        ).fetchall()
        return [dict(row) for row in rows], bool(rows)

    def _structural_candidate_ids(
        self, query: MemoryQuery, candidate_pool: int
    ) -> list[int]:
        signals: list[tuple[str, str, tuple[str, ...]]] = []
        if query.pattern_hint:
            signals.append(("episode", "pattern", (str(query.pattern_hint),)))
        if query.operator_hints:
            signals.append(
                ("episode_operator", "operator", tuple(dict.fromkeys(query.operator_hints)))
            )
        if query.topic_types:
            signals.append(("episode_type", "type_id", tuple(dict.fromkeys(query.topic_types))))
        relation_values = tuple(dict.fromkeys(str(value) for value in query.observed_relations if value))
        if relation_values:
            signals.append(("episode_relation", "relation", relation_values))
            prefixes = tuple(dict.fromkeys(value.split(".", 1)[0] for value in relation_values))
            signals.append(("episode_relation", "relation_prefix", prefixes))
        if not signals:
            return []
        candidate_ids: set[int] = set()
        per_signal_limit = max(candidate_pool, 50)
        for table, column, values in signals:
            placeholders = ",".join("?" for _ in values)
            if table == "episode":
                rows = self.connection.execute(
                    f"SELECT episode_pk FROM episode WHERE {column} IN ({placeholders}) "
                    "ORDER BY episode_pk LIMIT ?",
                    [*values, per_signal_limit],
                ).fetchall()
            else:
                rows = self.connection.execute(
                    f"SELECT episode_pk FROM {table} WHERE {column} IN ({placeholders}) "
                    "ORDER BY episode_pk LIMIT ?",
                    [*values, per_signal_limit],
                ).fetchall()
            candidate_ids.update(int(row[0]) for row in rows)
        if not candidate_ids:
            return []
        ids = sorted(candidate_ids)
        selected: list[int] = []
        clauses, filter_params = self._filters(query)
        for batch in _chunks(ids):
            placeholders = ",".join("?" for _ in batch)
            where = [f"e.episode_pk IN ({placeholders})", *clauses]
            rows = self.connection.execute(
                f"SELECT e.episode_pk FROM episode e WHERE {' AND '.join(where)} "
                "ORDER BY e.episode_pk",
                [*batch, *filter_params],
            ).fetchall()
            selected.extend(int(row[0]) for row in rows)
            if len(selected) >= candidate_pool:
                break
        return selected[:candidate_pool]

    def _episode_rows(self, ids: Iterable[int]) -> list[dict[str, Any]]:
        values = list(dict.fromkeys(int(value) for value in ids))
        rows: list[dict[str, Any]] = []
        for batch in _chunks(values):
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                dict(row)
                for row in self.connection.execute(
                    f"SELECT e.*,0.0 bm25_rank FROM episode e "
                    f"WHERE e.episode_pk IN ({placeholders}) ORDER BY e.episode_pk",
                    batch,
                )
            )
        return rows

    def _episode_rows_by_episode_ids(self, episode_ids: Iterable[str]) -> list[dict[str, Any]]:
        values = list(dict.fromkeys(str(value) for value in episode_ids if str(value)))
        rows: list[dict[str, Any]] = []
        for offset in range(0, len(values), 800):
            batch = values[offset : offset + 800]
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                dict(row)
                for row in self.connection.execute(
                    f"SELECT e.*,0.0 bm25_rank FROM episode e "
                    f"WHERE e.episode_id IN ({placeholders}) ORDER BY e.episode_pk",
                    batch,
                )
            )
        return rows

    def _features(
        self, episode_ids: list[int]
    ) -> tuple[dict[int, set[str]], dict[int, set[str]], dict[int, set[str]]]:
        operators: dict[int, set[str]] = defaultdict(set)
        types: dict[int, set[str]] = defaultdict(set)
        relations: dict[int, set[str]] = defaultdict(set)
        for batch in _chunks(episode_ids):
            placeholders = ",".join("?" for _ in batch)
            for row in self.connection.execute(
                f"SELECT episode_pk,operator FROM episode_operator WHERE episode_pk IN ({placeholders})",
                batch,
            ):
                operators[int(row[0])].add(str(row[1]))
            for row in self.connection.execute(
                f"SELECT episode_pk,type_id FROM episode_type "
                f"WHERE type_role='anchor' AND episode_pk IN ({placeholders})",
                batch,
            ):
                types[int(row[0])].add(str(row[1]))
            for row in self.connection.execute(
                f"SELECT episode_pk,relation,relation_prefix FROM episode_relation "
                f"WHERE episode_pk IN ({placeholders})",
                batch,
            ):
                relations[int(row[0])].update((str(row[1]), str(row[2])))
        return operators, types, relations

    @staticmethod
    def _select_hits(
        hits: Iterable[RetrievalHit], *, top_k: int, max_per_parent: int
    ) -> list[RetrievalHit]:
        selected: list[RetrievalHit] = []
        parent_counts: dict[str, int] = defaultdict(int)
        for hit in hits:
            if max_per_parent > 0 and parent_counts[hit.parent_sample_id] >= max_per_parent:
                continue
            selected.append(hit)
            parent_counts[hit.parent_sample_id] += 1
            if len(selected) >= top_k:
                break
        return selected

    def retrieve_coarse(
        self,
        query: MemoryQuery,
        *,
        top_k: int = 200,
        candidate_pool: int = 200,
        max_per_parent: int = 0,
    ) -> list[RetrievalHit]:
        """Question-only BM25 retrieval.

        Structural fields are intentionally stripped so predicted or observed
        features cannot alter the initial textual candidate pool.
        """
        if top_k <= 0 or candidate_pool <= 0:
            return []
        text_query = MemoryQuery(
            question=query.question,
            dataset_filter=query.dataset_filter,
            exclude_parent_ids=query.exclude_parent_ids,
        )
        rows, _ = self._bm25_candidates(text_query, max(candidate_pool, top_k))
        if not rows:
            return []
        raw_relevance = [max(0.0, -float(row.get("bm25_rank", 0.0))) for row in rows]
        maximum = max(raw_relevance, default=0.0)
        hits = [
            RetrievalHit(
                episode_id=str(row["episode_id"]),
                total_score=(score / maximum if maximum > 0.0 else 0.0),
                bm25_score=(score / maximum if maximum > 0.0 else 0.0),
                pattern_score=0.0,
                operator_score=0.0,
                type_score=0.0,
                relation_score=0.0,
                planner_example=json.loads(str(row["planner_json"])),
                dataset=str(row["dataset"]),
                parent_sample_id=str(row["parent_sample_id"]),
            )
            for row, score in zip(rows, raw_relevance, strict=True)
        ]
        hits.sort(key=lambda hit: (-hit.bm25_score, hit.episode_id))
        return self._select_hits(hits, top_k=top_k, max_per_parent=max_per_parent)

    def rerank_structured(
        self,
        query: MemoryQuery,
        coarse_hits: Iterable[RetrievalHit],
        *,
        top_k: int = 5,
        structural_candidate_pool: int = 200,
        max_per_parent: int = 1,
        weights: RetrievalWeights | None = None,
        allow_structural_backfill: bool = True,
    ) -> list[RetrievalHit]:
        """Rerank a fixed textual pool with predicted/live structural signals."""
        if top_k <= 0 or structural_candidate_pool <= 0:
            return []
        weights = weights or RetrievalWeights()
        coarse = list(coarse_hits)
        coarse_scores = {hit.episode_id: hit.bm25_score for hit in coarse}
        rows = self._episode_rows_by_episode_ids(hit.episode_id for hit in coarse)
        seen_pks = {int(row["episode_pk"]) for row in rows}
        if allow_structural_backfill:
            structural_ids = self._structural_candidate_ids(query, structural_candidate_pool)
            for row in self._episode_rows(structural_ids):
                episode_pk = int(row["episode_pk"])
                if episode_pk not in seen_pks:
                    seen_pks.add(episode_pk)
                    rows.append(row)
        if not rows:
            return []

        episode_pks = [int(row["episode_pk"]) for row in rows]
        operators, types, relations = self._features(episode_pks)
        query_operators = {str(value) for value in query.operator_hints if str(value)}
        query_types = {str(value) for value in query.topic_types if str(value)}
        query_relations = {str(value) for value in query.observed_relations if str(value)}
        query_relations.update(value.split(".", 1)[0] for value in tuple(query_relations))
        active_weights = {
            "bm25": weights.bm25 if coarse_scores else 0.0,
            "pattern": weights.pattern if query.pattern_hint else 0.0,
            "operator": weights.operator if query_operators else 0.0,
            "type": weights.type if query_types else 0.0,
            "relation": weights.relation if query_relations else 0.0,
        }
        denominator = sum(active_weights.values())
        if denominator <= 0.0:
            return []

        hits: list[RetrievalHit] = []
        for row in rows:
            episode_pk = int(row["episode_pk"])
            bm25_score = coarse_scores.get(str(row["episode_id"]), 0.0)
            pattern_score = float(
                bool(query.pattern_hint) and str(row.get("pattern", "")) == query.pattern_hint
            )
            operator_score = _jaccard(query_operators, operators[episode_pk])
            type_score = _jaccard(query_types, types[episode_pk])
            relation_score = _jaccard(query_relations, relations[episode_pk])
            component = {
                "bm25": bm25_score,
                "pattern": pattern_score,
                "operator": operator_score,
                "type": type_score,
                "relation": relation_score,
            }
            total = sum(active_weights[key] * component[key] for key in active_weights) / denominator
            hits.append(
                RetrievalHit(
                    episode_id=str(row["episode_id"]),
                    total_score=total,
                    bm25_score=bm25_score,
                    pattern_score=pattern_score,
                    operator_score=operator_score,
                    type_score=type_score,
                    relation_score=relation_score,
                    planner_example=json.loads(str(row["planner_json"])),
                    dataset=str(row["dataset"]),
                    parent_sample_id=str(row["parent_sample_id"]),
                )
            )
        hits.sort(key=lambda hit: (-hit.total_score, -hit.bm25_score, hit.episode_id))
        return self._select_hits(hits, top_k=top_k, max_per_parent=max_per_parent)

    def retrieve(
        self,
        query: MemoryQuery,
        *,
        top_k: int = 5,
        candidate_pool: int = 200,
        max_per_parent: int = 1,
        weights: RetrievalWeights | None = None,
        structural_rerank: bool = True,
    ) -> list[RetrievalHit]:
        if top_k <= 0 or candidate_pool <= 0:
            return []
        pool_size = max(candidate_pool, top_k)
        coarse_hits = self.retrieve_coarse(
            query,
            top_k=pool_size,
            candidate_pool=pool_size,
            max_per_parent=0,
        )
        if not structural_rerank:
            return self._select_hits(
                coarse_hits, top_k=top_k, max_per_parent=max_per_parent
            )
        return self.rerank_structured(
            query,
            coarse_hits,
            top_k=top_k,
            structural_candidate_pool=pool_size,
            max_per_parent=max_per_parent,
            weights=weights,
        )
