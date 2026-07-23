from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import calendar
from contextlib import contextmanager
import hashlib
import itertools
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from ..literal_types import literal_value_kind
from ..models import ProofBundle, ToolResult
from ..db.retention import TYPE_PARENT_PREDICATES


_MID_RE = re.compile(r"^[mg]\.[A-Za-z0-9_]+$")
_RELATION_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_OPERATORS = {"=", "!=", "<", "<=", ">", ">="}


def normalize_text(value: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(value).casefold()).split())


class CompactFreebaseStore:
    """Read-only adapter over compact truth plus its runtime accelerator sidecar."""

    def __init__(self, runtime_db: str | Path) -> None:
        self.runtime_path = Path(runtime_db).expanduser().resolve()
        if not self.runtime_path.is_file():
            raise FileNotFoundError(self.runtime_path)
        runtime_uri = f"file:{self.runtime_path}?mode=ro&immutable=1"
        self.connection = sqlite3.connect(runtime_uri, uri=True)
        self.connection.row_factory = sqlite3.Row
        self.connection.create_function(
            "kgqa_date_start",
            1,
            self._date_start_key,
            deterministic=True,
        )
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key='source_truth_db'"
        ).fetchone()
        if row is None:
            raise ValueError("runtime index does not declare source_truth_db")
        self.truth_path = Path(str(row[0])).expanduser().resolve()
        if not self.truth_path.is_file():
            raise FileNotFoundError(self.truth_path)
        truth_uri = f"file:{self.truth_path}?mode=ro&immutable=1"
        self.connection.execute("ATTACH DATABASE ? AS truth", (truth_uri,))
        self.connection.execute("PRAGMA temp_store=MEMORY")
        self._temp_counter = itertools.count()
        self._relation_cache: dict[str, int] = {}
        self._validate_schema()

    def __enter__(self) -> "CompactFreebaseStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _validate_schema(self) -> None:
        truth_tables = {
            str(row[0])
            for row in self.connection.execute(
                "SELECT name FROM truth.sqlite_master WHERE type='table'"
            )
        }
        runtime_tables = {
            str(row[0])
            for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        missing_truth = {
            "node",
            "entity_edge",
            "literal_edge",
            "entity_label",
            "entity_alias",
            "entity_type",
            "type_schema",
            "type_parent",
            "relation_schema",
        } - truth_tables
        missing_runtime = {"metadata", "relation_lookup", "cvt_literal"} - runtime_tables
        if missing_truth or missing_runtime:
            raise ValueError(
                f"invalid compact database schema truth={sorted(missing_truth)} "
                f"runtime={sorted(missing_runtime)}"
            )

    def inspect(self) -> dict[str, Any]:
        return {
            "runtime_db": str(self.runtime_path),
            "truth_db": str(self.truth_path),
            "storage_model": "compact_sidecar",
        }

    @staticmethod
    def validate_relation(relation: str) -> str:
        value = str(relation or "")
        if not _RELATION_RE.fullmatch(value):
            raise ValueError(f"invalid relation: {relation!r}")
        return value

    def relation_id(self, relation: str) -> int:
        relation = self.validate_relation(relation)
        if relation in self._relation_cache:
            return self._relation_cache[relation]
        row = self.connection.execute(
            "SELECT relation_id FROM truth.relation_schema WHERE relation=?", (relation,)
        ).fetchone()
        if row is None:
            raise KeyError(f"relation not found: {relation}")
        relation_id = int(row[0])
        self._relation_cache[relation] = relation_id
        return relation_id

    def relation_exists(self, relation: str) -> bool:
        try:
            self.relation_id(relation)
            return True
        except KeyError:
            return False

    def existing_entity_ids(self, entity_ids: Iterable[str]) -> set[str]:
        return set(self._node_map(entity_ids))

    def relation_coverage(self, relations: Iterable[str]) -> dict[str, dict[str, Any]]:
        values = list(dict.fromkeys(self.validate_relation(value) for value in relations if str(value)))
        result: dict[str, dict[str, Any]] = {
            value: {"exists": False, "entity_edge_count": 0, "literal_edge_count": 0}
            for value in values
        }
        for offset in range(0, len(values), 800):
            batch = values[offset : offset + 800]
            placeholders = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                "SELECT rs.relation,COALESCE(st.entity_edge_count,0) entity_edge_count,"
                "COALESCE(st.literal_edge_count,0) literal_edge_count "
                "FROM truth.relation_schema rs LEFT JOIN relation_stats st "
                "ON st.relation_id=rs.relation_id "
                f"WHERE rs.relation IN ({placeholders})",
                batch,
            ).fetchall()
            for row in rows:
                result[str(row["relation"])] = {
                    "exists": True,
                    "entity_edge_count": int(row["entity_edge_count"]),
                    "literal_edge_count": int(row["literal_edge_count"]),
                }
        return result

    def estimate_expansion_count(self, entity_id: str, relation: str, direction: str) -> int | None:
        """Return the exact one-hop cardinality used to choose among query anchors."""
        if direction not in {"forward", "reverse"}:
            raise ValueError(f"invalid direction: {direction}")
        try:
            relation_id = self.relation_id(relation)
        except KeyError:
            return None
        node_id = self._node_map([entity_id]).get(str(entity_id))
        if node_id is None:
            return None
        if direction == "forward":
            entity_count = int(
                self.connection.execute(
                    "SELECT COUNT(*) FROM truth.entity_edge INDEXED BY idx_entity_edge_head "
                    "WHERE head_id=? AND relation_id=?",
                    (node_id, relation_id),
                ).fetchone()[0]
            )
            literal_count = int(
                self.connection.execute(
                    "SELECT COUNT(*) FROM truth.literal_edge WHERE head_id=? AND relation_id=?",
                    (node_id, relation_id),
                ).fetchone()[0]
            )
            return entity_count + literal_count
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM truth.entity_edge INDEXED BY idx_entity_edge_tail "
                "WHERE tail_id=? AND relation_id=?",
                (node_id, relation_id),
            ).fetchone()[0]
        )

    def _node_map(self, entity_ids: Iterable[str]) -> dict[str, int]:
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        found: dict[str, int] = {}
        for offset in range(0, len(values), 800):
            batch = values[offset : offset + 800]
            placeholders = ",".join("?" for _ in batch)
            found.update(
                (str(row["node_key"]), int(row["node_id"]))
                for row in self.connection.execute(
                    f"SELECT node_key,node_id FROM truth.node WHERE node_key IN ({placeholders})",
                    batch,
                )
            )
        return found

    @contextmanager
    def _input_table(self, entity_ids: Iterable[str]):
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        mapping = self._node_map(values)
        name = f"input_{next(self._temp_counter)}"
        self.connection.execute(
            f"CREATE TEMP TABLE {name}(position INTEGER, root_key TEXT, node_id INTEGER)"
        )
        self.connection.executemany(
            f"INSERT INTO {name}(position,root_key,node_id) VALUES (?,?,?)",
            ((position, value, mapping[value]) for position, value in enumerate(values) if value in mapping),
        )
        try:
            yield name, values, mapping
        finally:
            self.connection.execute(f"DROP TABLE IF EXISTS {name}")

    def labels(self, entity_ids: Iterable[str]) -> dict[str, str]:
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        if not values:
            return {}
        with self._input_table(values) as (table, _, _):
            rows = self.connection.execute(
                f"SELECT i.root_key,COALESCE(l.name,i.root_key) label "
                f"FROM {table} i LEFT JOIN truth.entity_label l ON l.node_id=i.node_id "
                "ORDER BY i.position, CASE WHEN l.language='en' THEN 0 ELSE 1 END"
            ).fetchall()
        result: dict[str, str] = {}
        for row in rows:
            result.setdefault(str(row["root_key"]), str(row["label"]))
        return {value: result.get(value, value) for value in values}

    def resolve_entity(self, mention: str, limit: int | None = None) -> ToolResult:
        started = time.perf_counter()
        mention = str(mention or "").strip()
        if not mention:
            return ToolResult(elapsed_ms=0.0)
        if _MID_RE.fullmatch(mention):
            rows = self.connection.execute(
                "SELECT n.node_key mid,COALESCE(l.name,n.node_key) name,'mid' source,1.0 score "
                "FROM truth.node n LEFT JOIN truth.entity_label l ON l.node_id=n.node_id "
                "WHERE n.node_key=? ORDER BY CASE WHEN l.language='en' THEN 0 ELSE 1 END LIMIT 1",
                (mention,),
            ).fetchall()
        else:
            norm = normalize_text(mention)
            query = (
                "SELECT * FROM ("
                "SELECT n.node_key mid,l.name name,'label' source,"
                "CASE WHEN l.name_norm=? THEN 1.0 ELSE 0.8 END score "
                "FROM truth.entity_label l JOIN truth.node n ON n.node_id=l.node_id "
                "WHERE l.name_norm=? "
                "UNION ALL "
                "SELECT n.node_key mid,a.alias name,'alias' source,0.75 score "
                "FROM truth.entity_alias a JOIN truth.node n ON n.node_id=a.node_id "
                "WHERE a.alias_norm=?"
                ") ORDER BY score DESC,mid"
            )
            params: list[Any] = [norm, norm, norm]
            if limit is not None:
                query += " LIMIT ?"
                params.append(max(1, int(limit)))
            rows = self.connection.execute(query, params).fetchall()
        bindings = [dict(row) for row in rows]
        ids = list(dict.fromkeys(str(row["mid"]) for row in rows))
        return ToolResult(
            output_ids=ids,
            binding_rows=bindings,
            input_count=1,
            output_count=len(ids),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def get_entity_metadata(self, entity_ids: Iterable[str]) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        with self._input_table(values) as (table, _, _):
            rows = self.connection.execute(
                f"SELECT i.root_key mid,COALESCE(l.name,i.root_key) name,n.node_kind,"
                "CASE WHEN c.node_id IS NULL THEN 0 ELSE 1 END is_cvt,c.source cvt_source,c.confidence "
                f"FROM {table} i JOIN truth.node n ON n.node_id=i.node_id "
                "LEFT JOIN truth.entity_label l ON l.node_id=n.node_id "
                "LEFT JOIN truth.cvt_node c ON c.node_id=n.node_id "
                "ORDER BY i.position,CASE WHEN l.language='en' THEN 0 ELSE 1 END"
            ).fetchall()
        dedup: dict[str, dict[str, Any]] = {}
        for row in rows:
            dedup.setdefault(str(row["mid"]), dict(row))
        bindings = list(dedup.values())
        return ToolResult(
            output_ids=list(dedup),
            binding_rows=bindings,
            input_count=len(values),
            output_count=len(bindings),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def get_entity_types(self, entity_ids: Iterable[str]) -> ToolResult:
        """Return exact Freebase types for a batch of entity IDs.

        Rows retain the caller's entity ID as ``source_id`` so downstream
        memory construction and agent tools never lose type ownership.
        """
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        if not values:
            return ToolResult(elapsed_ms=(time.perf_counter() - started) * 1000.0)
        with self._input_table(values) as (table, _, _):
            rows = self.connection.execute(
                f"SELECT i.root_key source_id,t.type_key type_id,t.name type_name,t.is_mediator "
                f"FROM {table} i JOIN truth.entity_type et ON et.node_id=i.node_id "
                "JOIN truth.type_schema t ON t.type_id=et.type_id "
                "ORDER BY i.position,t.type_key"
            ).fetchall()
        bindings = [dict(row) for row in rows]
        return ToolResult(
            output_ids=list(dict.fromkeys(str(row["source_id"]) for row in rows)),
            binding_rows=bindings,
            input_count=len(values),
            output_count=len(bindings),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def get_relation_metadata(self, relations: Iterable[str]) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(self.validate_relation(value) for value in relations))
        rows: list[sqlite3.Row] = []
        for offset in range(0, len(values), 800):
            batch = values[offset : offset + 800]
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                self.connection.execute(
                    f"SELECT * FROM truth.relation_schema WHERE relation IN ({placeholders})",
                    batch,
                ).fetchall()
            )
        bindings = [dict(row) for row in rows]
        return ToolResult(
            output_ids=[str(row["relation"]) for row in rows],
            binding_rows=bindings,
            input_count=len(values),
            output_count=len(rows),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def observe_relations(self, entity_ids: Iterable[str]) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        with self._input_table(values) as (table, _, _):
            rows = self.connection.execute(
                f"SELECT rs.relation,'forward' direction,COUNT(*) edge_count,"
                f"COUNT(DISTINCT e.head_id) source_count,rs.schema_type_key,rs.expected_type_key "
                f"FROM {table} i JOIN truth.entity_edge e ON e.head_id=i.node_id "
                "JOIN truth.relation_schema rs ON rs.relation_id=e.relation_id GROUP BY e.relation_id "
                "UNION ALL "
                f"SELECT rs.relation,'reverse' direction,COUNT(*) edge_count,"
                f"COUNT(DISTINCT e.tail_id) source_count,rs.schema_type_key,rs.expected_type_key "
                f"FROM {table} i JOIN truth.entity_edge e ON e.tail_id=i.node_id "
                "JOIN truth.relation_schema rs ON rs.relation_id=e.relation_id GROUP BY e.relation_id "
                "UNION ALL "
                f"SELECT rs.relation,'literal' direction,COUNT(*) edge_count,"
                f"COUNT(DISTINCT e.head_id) source_count,rs.schema_type_key,rs.expected_type_key "
                f"FROM {table} i JOIN truth.literal_edge e ON e.head_id=i.node_id "
                "JOIN truth.relation_schema rs ON rs.relation_id=e.relation_id GROUP BY e.relation_id "
                "ORDER BY source_count DESC,edge_count ASC,relation,direction"
            ).fetchall()
        bindings = [dict(row) for row in rows]
        return ToolResult(
            output_ids=[str(row["relation"]) for row in rows],
            binding_rows=bindings,
            input_count=len(values),
            output_count=len(rows),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _observed_literal_kind_sql(alias: str) -> str:
        return (
            f"CASE WHEN {alias}.value_date IS NOT NULL THEN 'date' "
            f"WHEN {alias}.value_num IS NOT NULL THEN 'number' ELSE 'string' END"
        )

    @staticmethod
    def _relation_option_row(
        row: sqlite3.Row,
        *,
        observed_sources: int,
        statistics_complete: bool = True,
    ) -> dict[str, Any]:
        relations = tuple(
            str(row[key]) for key in ("relation_1", "relation_2")
            if key in row.keys() and row[key]
        )
        directions = tuple(
            str(row[key]) for key in ("direction_1", "direction_2")
            if key in row.keys() and row[key]
        )
        names = tuple(
            str(row[key] or row[relation_key])
            for key, relation_key in (("name_1", "relation_1"), ("name_2", "relation_2"))
            if relation_key in row.keys() and row[relation_key]
        )
        output_kind = str(row["output_kind"])
        value_type = str(row["value_type"] or "")
        signature = "|".join((*relations, *directions, output_kind, value_type))
        source_count = int(row["source_count"])
        return {
            "option_id": "relation_option_" + hashlib.sha1(signature.encode("utf-8")).hexdigest()[:16],
            "relation_path": list(relations),
            "directions": list(directions),
            "relation_names": list(names),
            "output_kind": output_kind,
            "source_type": str(row["source_type"] or ""),
            "target_type": str(row["target_type"] or ""),
            "value_type": value_type,
            "source_count": source_count,
            "source_coverage": source_count / observed_sources if observed_sources else 0.0,
            "edge_count": int(row["edge_count"]),
            "has_cvt": bool(row["has_cvt"]),
            "provenance": (
                "live_edge_option"
                if statistics_complete
                else "live_edge_option_unweighted"
            ),
        }

    def observe_relation_options(
        self,
        entity_ids: Iterable[str],
        *,
        include_direct: bool = True,
        include_cvt_paths: bool = True,
        cvt_relation_hints: Iterable[tuple[str, str]] = (),
        collect_statistics: bool | None = None,
    ) -> ToolResult:
        """Observe executable paths without expanding their target entities.

        Agent controllers should first use ``include_cvt_paths=False``. If a
        direct option ends at a CVT, call :meth:`observe_cvt_relation_options`
        for that selected first relation instead of enumerating every CVT path.
        """
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        if not values:
            return ToolResult(elapsed_ms=(time.perf_counter() - started) * 1000.0)
        statistics_complete = (
            len(values) <= 10_000
            if collect_statistics is None
            else bool(collect_statistics)
        )
        raw_rows: list[sqlite3.Row] = []
        with self._input_table(values) as (table, _, mapping):
            observed_sources = len(mapping)
            literal_kind = self._observed_literal_kind_sql("le")
            select_keyword = "SELECT" if statistics_complete else "SELECT DISTINCT"
            edge_count_sql = "COUNT(*)" if statistics_complete else "0"
            source_count_sql = (
                "COUNT(DISTINCT i.node_id)" if statistics_complete else "0"
            )
            entity_group_sql = (
                "GROUP BY e.relation_id,CASE WHEN cvt.node_id IS NULL THEN 'entity' ELSE 'cvt' END"
                if statistics_complete
                else ""
            )
            literal_group_sql = (
                f"GROUP BY le.relation_id,{literal_kind}"
                if statistics_complete
                else ""
            )
            direct_sql = f"""
                {select_keyword} r.relation relation_1,NULL relation_2,'forward' direction_1,
                       NULL direction_2,r.name name_1,NULL name_2,
                       CASE WHEN cvt.node_id IS NULL THEN 'entity' ELSE 'cvt' END output_kind,
                       r.schema_type_key source_type,r.expected_type_key target_type,
                       '' value_type,{edge_count_sql} edge_count,{source_count_sql} source_count,
                       0 has_cvt
                FROM {table} i
                CROSS JOIN truth.entity_edge e INDEXED BY idx_entity_edge_head
                  ON e.head_id=i.node_id
                JOIN truth.relation_schema r ON r.relation_id=e.relation_id
                LEFT JOIN truth.cvt_node cvt ON cvt.node_id=e.tail_id
                {entity_group_sql}
                UNION ALL
                {select_keyword} r.relation,NULL,'reverse',NULL,r.name,NULL,
                       CASE WHEN cvt.node_id IS NULL THEN 'entity' ELSE 'cvt' END,
                       r.expected_type_key,r.schema_type_key,'',{edge_count_sql},
                       {source_count_sql},0
                FROM {table} i
                CROSS JOIN truth.entity_edge e INDEXED BY idx_entity_edge_tail
                  ON e.tail_id=i.node_id
                JOIN truth.relation_schema r ON r.relation_id=e.relation_id
                LEFT JOIN truth.cvt_node cvt ON cvt.node_id=e.head_id
                {entity_group_sql}
                UNION ALL
                {select_keyword} r.relation,NULL,'forward',NULL,r.name,NULL,'literal',
                       r.schema_type_key,r.expected_type_key,{literal_kind},{edge_count_sql},
                       {source_count_sql},0
                FROM {table} i
                CROSS JOIN truth.literal_edge le INDEXED BY idx_literal_edge_head
                  ON le.head_id=i.node_id
                JOIN truth.relation_schema r ON r.relation_id=le.relation_id
                {literal_group_sql}
            """
            if include_direct:
                raw_rows.extend(self.connection.execute(direct_sql).fetchall())

            hints = tuple(
                (self.validate_relation(relation), str(direction))
                for relation, direction in cvt_relation_hints
            )
            for _, direction in hints:
                if direction not in {"forward", "reverse"}:
                    raise ValueError(f"invalid CVT first direction: {direction}")
            forward_hint_ids = tuple(
                self.relation_id(relation) for relation, direction in hints if direction == "forward"
            )
            reverse_hint_ids = tuple(
                self.relation_id(relation) for relation, direction in hints if direction == "reverse"
            )
            if not include_cvt_paths:
                options = [
                    self._relation_option_row(
                        row,
                        observed_sources=observed_sources,
                        statistics_complete=statistics_complete,
                    )
                    for row in raw_rows
                ]
                options.sort(
                    key=lambda row: (
                        -float(row["source_coverage"]),
                        int(row["edge_count"]),
                        tuple(row["relation_path"]),
                        tuple(row["directions"]),
                        str(row["output_kind"]),
                    )
                )
                return ToolResult(
                    output_ids=[str(row["option_id"]) for row in options],
                    binding_rows=options,
                    input_count=len(values),
                    output_count=len(options),
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )

            cvt_table = f"cvt_observation_{next(self._temp_counter)}"
            self.connection.execute(
                f"CREATE TEMP TABLE {cvt_table}("
                "source_id INTEGER NOT NULL,cvt_id INTEGER NOT NULL,"
                "relation_1_id INTEGER NOT NULL,direction_1 TEXT NOT NULL,"
                "source_type TEXT NOT NULL DEFAULT '',"
                "PRIMARY KEY(source_id,cvt_id,relation_1_id,direction_1)) WITHOUT ROWID"
            )
            try:
                forward_filter = ""
                forward_params: tuple[int, ...] = ()
                if hints:
                    if forward_hint_ids:
                        forward_filter = " AND e1.relation_id IN (" + ",".join(
                            "?" for _ in forward_hint_ids
                        ) + ")"
                        forward_params = forward_hint_ids
                    else:
                        forward_filter = " AND 0"
                self.connection.execute(
                    f"""
                    INSERT OR IGNORE INTO {cvt_table}
                    SELECT i.node_id,e1.tail_id,e1.relation_id,'forward',
                           COALESCE(r1.schema_type_key,'')
                    FROM {table} i
                    LEFT JOIN truth.cvt_node source_cvt ON source_cvt.node_id=i.node_id
                    CROSS JOIN truth.entity_edge e1 INDEXED BY idx_entity_edge_head
                      ON e1.head_id=i.node_id
                    JOIN truth.cvt_node cvt ON cvt.node_id=e1.tail_id
                    JOIN truth.relation_schema r1 ON r1.relation_id=e1.relation_id
                    WHERE source_cvt.node_id IS NULL{forward_filter}
                    """,
                    forward_params,
                )
                reverse_filter = ""
                reverse_params: tuple[int, ...] = ()
                if hints:
                    if reverse_hint_ids:
                        reverse_filter = " AND e1.relation_id IN (" + ",".join(
                            "?" for _ in reverse_hint_ids
                        ) + ")"
                        reverse_params = reverse_hint_ids
                    else:
                        reverse_filter = " AND 0"
                self.connection.execute(
                    f"""
                    INSERT OR IGNORE INTO {cvt_table}
                    SELECT i.node_id,e1.head_id,e1.relation_id,'reverse',
                           COALESCE(r1.expected_type_key,'')
                    FROM {table} i
                    LEFT JOIN truth.cvt_node source_cvt ON source_cvt.node_id=i.node_id
                    CROSS JOIN truth.entity_edge e1 INDEXED BY idx_entity_edge_tail
                      ON e1.tail_id=i.node_id
                    JOIN truth.cvt_node cvt ON cvt.node_id=e1.head_id
                    JOIN truth.relation_schema r1 ON r1.relation_id=e1.relation_id
                    WHERE source_cvt.node_id IS NULL{reverse_filter}
                    """,
                    reverse_params,
                )
                # A Freebase mediator is a fact record: after reaching it in
                # either direction, its fields are read through outgoing edges.
                # Following a second reverse edge creates peer-via-mediator
                # combinations rather than an attribute path and explodes the
                # schema observation for large candidate sets.
                raw_rows.extend(
                    self.connection.execute(
                        f"""
                        SELECT r1.relation relation_1,r2.relation relation_2,
                               cf.direction_1 direction_1,'forward' direction_2,
                               r1.name name_1,r2.name name_2,
                               CASE WHEN cvt2.node_id IS NULL THEN 'entity' ELSE 'cvt' END output_kind,
                               cf.source_type source_type,r2.expected_type_key target_type,'' value_type,
                               COUNT(*) edge_count,COUNT(DISTINCT cf.source_id) source_count,1 has_cvt
                        FROM {cvt_table} cf
                        JOIN truth.relation_schema r1 ON r1.relation_id=cf.relation_1_id
                        CROSS JOIN truth.entity_edge e2 INDEXED BY idx_entity_edge_head
                          ON e2.head_id=cf.cvt_id
                        JOIN truth.relation_schema r2 ON r2.relation_id=e2.relation_id
                        LEFT JOIN truth.cvt_node cvt2 ON cvt2.node_id=e2.tail_id
                        WHERE e2.tail_id<>cf.source_id
                        GROUP BY cf.relation_1_id,e2.relation_id,cf.direction_1,
                                 CASE WHEN cvt2.node_id IS NULL THEN 'entity' ELSE 'cvt' END
                        """
                    ).fetchall()
                )
                raw_rows.extend(
                    self.connection.execute(
                        f"""
                        SELECT r1.relation relation_1,r2.relation relation_2,
                               cf.direction_1 direction_1,'forward' direction_2,
                               r1.name name_1,r2.name name_2,'literal' output_kind,
                               cf.source_type source_type,r2.expected_type_key target_type,
                               {literal_kind} value_type,COUNT(*) edge_count,
                               COUNT(DISTINCT cf.source_id) source_count,1 has_cvt
                        FROM {cvt_table} cf
                        JOIN truth.relation_schema r1 ON r1.relation_id=cf.relation_1_id
                        CROSS JOIN truth.literal_edge le INDEXED BY idx_literal_edge_head
                          ON le.head_id=cf.cvt_id
                        JOIN truth.relation_schema r2 ON r2.relation_id=le.relation_id
                        GROUP BY cf.relation_1_id,le.relation_id,cf.direction_1,{literal_kind}
                        """
                    ).fetchall()
                )
            finally:
                self.connection.execute(f"DROP TABLE IF EXISTS {cvt_table}")
            options = [
                self._relation_option_row(
                    row,
                    observed_sources=observed_sources,
                    statistics_complete=statistics_complete,
                )
                for row in raw_rows
            ]
        options.sort(
            key=lambda row: (
                -float(row["source_coverage"]),
                int(row["edge_count"]),
                tuple(row["relation_path"]),
                tuple(row["directions"]),
                str(row["output_kind"]),
            )
        )
        return ToolResult(
            output_ids=[str(row["option_id"]) for row in options],
            binding_rows=options,
            input_count=len(values),
            output_count=len(options),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def observe_cvt_relation_options(
        self,
        entity_ids: Iterable[str],
        relation: str,
        direction: str,
    ) -> ToolResult:
        """Expand the schema of one selected relation whose endpoint is a CVT."""
        return self.observe_relation_options(
            entity_ids,
            include_direct=False,
            include_cvt_paths=True,
            cvt_relation_hints=((relation, direction),),
        )

    def _expand(self, entity_ids: Iterable[str], relation: str, direction: str) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        if direction not in {"forward", "reverse"}:
            raise ValueError(f"invalid direction: {direction}")
        if relation in TYPE_PARENT_PREDICATES:
            return self._expand_type_parent(values, relation, direction, started)
        relation_id = self.relation_id(relation)
        with self._input_table(values) as (table, _, _):
            if direction == "forward":
                source_join, target_column = "e.head_id=i.node_id", "e.tail_id"
                edge_index = "idx_entity_edge_head"
            else:
                source_join, target_column = "e.tail_id=i.node_id", "e.head_id"
                edge_index = "idx_entity_edge_tail"
            rows = self.connection.execute(
                f"SELECT i.root_key root_id,src.node_key source_id,? relation,"
                f"dst.node_key target_id,? direction,e.edge_id "
                f"FROM {table} i CROSS JOIN truth.entity_edge e INDEXED BY {edge_index} ON {source_join} "
                f"JOIN truth.node src ON src.node_id=i.node_id "
                f"JOIN truth.node dst ON dst.node_id={target_column} "
                "WHERE e.relation_id=? ORDER BY i.position,e.edge_id",
                (relation, direction, relation_id),
            ).fetchall()
        bindings = [dict(row) for row in rows]
        ids = list(dict.fromkeys(str(row["target_id"]) for row in rows))
        proof_by_answer: dict[str, dict[str, Any]] = {}
        for row in bindings:
            proof_by_answer.setdefault(
                str(row["target_id"]),
                {
                    "head": row["source_id"] if direction == "forward" else row["target_id"],
                    "relation": relation,
                    "tail": row["target_id"] if direction == "forward" else row["source_id"],
                    "direction": direction,
                },
            )
        return ToolResult(
            output_ids=ids,
            binding_rows=bindings,
            proof_bundles=[
                ProofBundle(answer=answer, edges=(edge,)) for answer, edge in proof_by_answer.items()
            ],
            input_count=len(values),
            output_count=len(ids),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _expand_type_parent(
        self, values: list[str], relation: str, direction: str, started: float
    ) -> ToolResult:
        """Expose schema inheritance through the same typed edge API.

        Compact truth stores these facts in ``type_parent`` instead of
        duplicating them in ``entity_edge``. The relation-specific source bit
        preserves the original Freebase predicate.
        """
        bit = TYPE_PARENT_PREDICATES[relation]
        if not values:
            return ToolResult(elapsed_ms=(time.perf_counter() - started) * 1000.0)
        placeholders = ",".join("?" for _ in values)
        if direction == "forward":
            query = (
                "SELECT child.type_key source_id,parent.type_key target_id "
                "FROM truth.type_parent tp "
                "JOIN truth.type_schema child ON child.type_id=tp.child_type_id "
                "JOIN truth.type_schema parent ON parent.type_id=tp.parent_type_id "
                f"WHERE (tp.source_mask & ?)!=0 AND child.type_key IN ({placeholders}) "
                "ORDER BY child.type_key,parent.type_key"
            )
        else:
            query = (
                "SELECT parent.type_key source_id,child.type_key target_id "
                "FROM truth.type_parent tp "
                "JOIN truth.type_schema child ON child.type_id=tp.child_type_id "
                "JOIN truth.type_schema parent ON parent.type_id=tp.parent_type_id "
                f"WHERE (tp.source_mask & ?)!=0 AND parent.type_key IN ({placeholders}) "
                "ORDER BY parent.type_key,child.type_key"
            )
        rows = self.connection.execute(query, (bit, *values)).fetchall()
        bindings = [
            {
                "root_id": str(row["source_id"]),
                "source_id": str(row["source_id"]),
                "relation": relation,
                "target_id": str(row["target_id"]),
                "direction": direction,
                "edge_id": None,
            }
            for row in rows
        ]
        ids = list(dict.fromkeys(str(row["target_id"]) for row in rows))
        return ToolResult(
            output_ids=ids,
            binding_rows=bindings,
            proof_bundles=[
                ProofBundle(
                    answer=str(row["target_id"]),
                    edges=(
                        {
                            "head": str(row["source_id"]) if direction == "forward" else str(row["target_id"]),
                            "relation": relation,
                            "tail": str(row["target_id"]) if direction == "forward" else str(row["source_id"]),
                            "direction": direction,
                        },
                    ),
                )
                for row in rows
            ],
            input_count=len(values),
            output_count=len(ids),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def expand_forward(self, entity_ids: Iterable[str], relation: str) -> ToolResult:
        return self._expand(entity_ids, relation, "forward")

    def expand_reverse(self, entity_ids: Iterable[str], relation: str) -> ToolResult:
        return self._expand(entity_ids, relation, "reverse")

    def follow_relation_path(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        directions: Iterable[str] | None = None,
    ) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        relations = list(relation_path)
        path_directions = list(directions or ["forward"] * len(relations))
        if len(relations) != len(path_directions):
            raise ValueError("relation_path and directions must have equal lengths")
        current = [{"root_id": value, "current_id": value, "edges": []} for value in values]
        for relation, direction in zip(relations, path_directions):
            expanded = self._expand(
                list(dict.fromkeys(str(row["current_id"]) for row in current)), relation, direction
            )
            by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in expanded.binding_rows:
                by_source[str(row["source_id"])].append(row)
            next_rows: list[dict[str, Any]] = []
            for binding in current:
                for edge in by_source.get(str(binding["current_id"]), []):
                    next_rows.append(
                        {
                            "root_id": binding["root_id"],
                            "current_id": edge["target_id"],
                            "edges": [*binding["edges"], edge],
                        }
                    )
            current = next_rows
            if not current:
                break
        ids = list(dict.fromkeys(str(row["current_id"]) for row in current))
        return ToolResult(
            output_ids=ids,
            binding_rows=current,
            proof_bundles=[
                ProofBundle(answer=str(row["current_id"]), edges=tuple(row["edges"])) for row in current
            ],
            input_count=len(values),
            output_count=len(ids),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def literal_values(self, entity_ids: Iterable[str], relation_path: Iterable[str]) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(str(value) for value in entity_ids if str(value)))
        relations = list(relation_path)
        if len(relations) not in {1, 2}:
            raise ValueError("literal relation path must have one direct or two CVT relations")
        if len(relations) == 1 and relations[0] in {"type.object.name", "common.topic.alias"}:
            with self._input_table(values) as (table, _, _):
                if relations[0] == "type.object.name":
                    rows = self.connection.execute(
                        f"SELECT i.root_key root_id,i.root_key source_id,? attribute_relation,'' value_relation,"
                        "NULL cvt_id,l.name value_text,l.name value_norm,NULL value_num,NULL value_date,"
                        "'string' datatype,l.language,NULL edge_id "
                        f"FROM {table} i JOIN truth.entity_label l ON l.node_id=i.node_id "
                        "WHERE l.language IN ('','en') ORDER BY i.position,CASE WHEN l.language='en' THEN 0 ELSE 1 END",
                        (relations[0],),
                    ).fetchall()
                else:
                    rows = self.connection.execute(
                        f"SELECT i.root_key root_id,i.root_key source_id,? attribute_relation,'' value_relation,"
                        "NULL cvt_id,a.alias value_text,a.alias value_norm,NULL value_num,NULL value_date,"
                        "'string' datatype,'' language,NULL edge_id "
                        f"FROM {table} i JOIN truth.entity_alias a ON a.node_id=i.node_id "
                        "ORDER BY i.position,a.alias",
                        (relations[0],),
                    ).fetchall()
            bindings = [dict(row) for row in rows]
            return ToolResult(
                output_ids=list(dict.fromkeys(str(row["source_id"]) for row in rows)),
                binding_rows=bindings,
                input_count=len(values),
                output_count=len(bindings),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        relation_ids = [self.relation_id(relation) for relation in relations]
        with self._input_table(values) as (table, _, _):
            if len(relations) == 1:
                rows = self.connection.execute(
                    f"SELECT i.root_key root_id,i.root_key source_id,? attribute_relation,'' value_relation,"
                    "NULL cvt_id,e.value_text,e.value_norm,e.value_num,e.value_date,e.datatype,e.language,e.edge_id "
                    f"FROM {table} i JOIN truth.literal_edge e ON e.head_id=i.node_id "
                    "WHERE e.relation_id=? ORDER BY i.position,e.edge_id",
                    (relations[0], relation_ids[0]),
                ).fetchall()
            else:
                rows = self.connection.execute(
                    f"SELECT i.root_key root_id,i.root_key source_id,? attribute_relation,? value_relation,"
                    "cvt.node_key cvt_id,c.value_norm value_text,c.value_norm,c.value_num,c.value_date,"
                    "'' datatype,'' language,c.value_edge_id edge_id "
                    f"FROM {table} i JOIN cvt_literal c ON c.source_id=i.node_id "
                    "JOIN truth.node cvt ON cvt.node_id=c.cvt_id "
                    "WHERE c.attribute_relation_id=? AND c.value_relation_id=? "
                    "ORDER BY i.position,c.attribute_edge_id,c.value_edge_id",
                    (relations[0], relations[1], relation_ids[0], relation_ids[1]),
                ).fetchall()
        bindings = [dict(row) for row in rows]
        return ToolResult(
            output_ids=list(dict.fromkeys(str(row["source_id"]) for row in rows)),
            binding_rows=bindings,
            input_count=len(values),
            output_count=len(bindings),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def literal_values_by_type(
        self,
        type_id: str,
        relation: str,
        *,
        value_type: str = "",
        include_subtypes: bool = True,
        descending: bool = False,
        limit: int = 1,
        offset: int = 0,
        all_ties: bool = False,
    ) -> ToolResult:
        """Read an unanchored attribute relation value-first, then apply its entity type."""
        started = time.perf_counter()
        type_row = self.connection.execute(
            "SELECT type_id FROM truth.type_schema WHERE type_key=?", (str(type_id),)
        ).fetchone()
        if type_row is None:
            return ToolResult(status="db_missing", error=f"type not found: {type_id}")
        relation_id = self.relation_id(relation)
        normalized_type = str(value_type).casefold().rsplit("#", 1)[-1]
        if "date" in normalized_type or "time" in normalized_type:
            index_name = "idx_direct_literal_relation_date"
            value_predicate = "d.value_date IS NOT NULL"
            value_column = "value_date"
        else:
            index_name = "idx_direct_literal_relation_num"
            value_predicate = "d.value_num IS NOT NULL"
            value_column = "value_num"
        direction = "DESC" if descending else "ASC"
        query_limit = max(1, int(limit))
        query_offset = max(0, int(offset))
        accepted = (
            "WITH RECURSIVE accepted(type_id) AS (SELECT ? UNION SELECT tp.child_type_id "
            "FROM truth.type_parent tp JOIN accepted a ON tp.parent_type_id=a.type_id) "
            if include_subtypes
            else "WITH accepted(type_id) AS (SELECT ?) "
        )
        type_count = int(
            self.connection.execute(
                accepted
                + "SELECT COUNT(DISTINCT et.node_id) FROM accepted a "
                "JOIN truth.entity_type et ON et.type_id=a.type_id",
                (int(type_row[0]),),
            ).fetchone()[0]
        )
        stats_row = self.connection.execute(
            "SELECT literal_edge_count FROM relation_stats WHERE relation_id=?",
            (relation_id,),
        ).fetchone()
        relation_count = int(stats_row[0]) if stats_row is not None else 2**63 - 1
        if type_count <= relation_count:
            base_query = (
                accepted
                + "SELECT n.node_key root_id,n.node_key source_id,? attribute_relation,"
                "'' value_relation,NULL cvt_id,e.value_text,e.value_norm,e.value_num,e.value_date,"
                "e.datatype,e.language,e.edge_id,'type_first' access_path "
                "FROM accepted a "
                "CROSS JOIN truth.entity_type AS et INDEXED BY idx_entity_type_type "
                "CROSS JOIN truth.literal_edge AS e INDEXED BY idx_literal_edge_head "
                "CROSS JOIN truth.node n "
                f"WHERE et.type_id=a.type_id AND e.head_id=et.node_id AND e.relation_id=? "
                "AND n.node_id=et.node_id"
            )
            base_params: tuple[Any, ...] = (int(type_row[0]), relation, relation_id)
            rank_expression = (
                "kgqa_date_start(e.value_date)" if value_column == "value_date" else "e.value_num"
            )
            order_clause = f" ORDER BY {rank_expression} {direction},e.edge_id {direction}"
        else:
            base_query = (
                accepted
                + "SELECT n.node_key root_id,n.node_key source_id,? attribute_relation,"
                "'' value_relation,NULL cvt_id,e.value_text,e.value_norm,e.value_num,e.value_date,"
                "e.datatype,e.language,e.edge_id,'value_first' access_path "
                f"FROM direct_literal_value d INDEXED BY {index_name} "
                "JOIN truth.entity_type et ON et.node_id=d.source_id "
                "JOIN accepted a ON a.type_id=et.type_id "
                "JOIN truth.node n ON n.node_id=d.source_id "
                "JOIN truth.literal_edge e ON e.edge_id=d.edge_id "
                f"WHERE d.relation_id=? AND {value_predicate}"
            )
            base_params = (int(type_row[0]), relation, relation_id)
            rank_expression = (
                "kgqa_date_start(d.value_date)" if value_column == "value_date" else "d.value_num"
            )
            order_clause = f" ORDER BY {rank_expression} {direction},d.source_id {direction}"
        rows = self.connection.execute(
            base_query + order_clause + " LIMIT ? OFFSET ?",
            (*base_params, query_limit, query_offset),
        ).fetchall()
        if not rows and type_count > relation_count:
            base_query = (
                accepted
                + "SELECT n.node_key root_id,n.node_key source_id,? attribute_relation,"
                "'' value_relation,NULL cvt_id,e.value_text,e.value_norm,e.value_num,e.value_date,"
                "e.datatype,e.language,e.edge_id,'truth_fallback' access_path "
                "FROM accepted a "
                "CROSS JOIN truth.entity_type AS et INDEXED BY idx_entity_type_type "
                "CROSS JOIN truth.literal_edge AS e INDEXED BY idx_literal_edge_head "
                "CROSS JOIN truth.node n "
                "WHERE et.type_id=a.type_id AND e.head_id=et.node_id AND e.relation_id=? "
                "AND n.node_id=et.node_id"
            )
            base_params = (int(type_row[0]), relation, relation_id)
            rank_expression = (
                "kgqa_date_start(e.value_date)" if value_column == "value_date" else "e.value_num"
            )
            order_clause = f" ORDER BY {rank_expression} {direction},e.edge_id {direction}"
            rows = self.connection.execute(
                base_query + order_clause + " LIMIT ? OFFSET ?",
                (*base_params, query_limit, query_offset),
            ).fetchall()
        if all_ties and rows:
            winner_value = (
                self._date_start_key(rows[0][value_column])
                if value_column == "value_date"
                else rows[0][value_column]
            )
            value_owner = "e" if type_count <= relation_count else "d"
            if "truth_fallback" in str(rows[0]["access_path"]):
                value_owner = "e"
            tie_expression = (
                f"kgqa_date_start({value_owner}.value_date)"
                if value_column == "value_date"
                else f"{value_owner}.value_num"
            )
            rows = self.connection.execute(
                base_query
                + f" AND {tie_expression}=?"
                + order_clause,
                (*base_params, winner_value),
            ).fetchall()
        bindings = [dict(row) for row in rows]
        return ToolResult(
            output_ids=list(dict.fromkeys(str(row["source_id"]) for row in rows)),
            binding_rows=bindings,
            input_count=1,
            output_count=len(bindings),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def cvt_literal_values_by_type(
        self,
        type_id: str,
        relation_path: Iterable[str],
        *,
        intermediate_type: str = "",
        value_type: str = "",
        include_subtypes: bool = False,
        descending: bool = False,
        limit: int = 1,
        offset: int = 0,
        all_ties: bool = False,
    ) -> ToolResult:
        """Rank a typed source through one materialized CVT literal path in SQL."""
        started = time.perf_counter()
        relations = list(relation_path)
        if len(relations) != 2:
            raise ValueError("CVT literal rank requires a two-relation path")
        type_row = self.connection.execute(
            "SELECT type_id FROM truth.type_schema WHERE type_key=?", (str(type_id),)
        ).fetchone()
        if type_row is None:
            return ToolResult(status="db_missing", error=f"type not found: {type_id}")
        intermediate_type_row = None
        if intermediate_type:
            intermediate_type_row = self.connection.execute(
                "SELECT type_id FROM truth.type_schema WHERE type_key=?",
                (str(intermediate_type),),
            ).fetchone()
            if intermediate_type_row is None:
                return ToolResult(
                    status="db_missing",
                    error=f"type not found: {intermediate_type}",
                )
        relation_ids = [self.relation_id(relation) for relation in relations]
        normalized_type = str(value_type).casefold().rsplit("#", 1)[-1]
        if "date" in normalized_type or "time" in normalized_type:
            index_name = "idx_cvt_literal_relation_date"
            value_column = "value_date"
        else:
            index_name = "idx_cvt_literal_relation_num"
            value_column = "value_num"
        direction = "DESC" if descending else "ASC"
        accepted = (
            "WITH RECURSIVE accepted(type_id) AS (SELECT ? UNION SELECT tp.child_type_id "
            "FROM truth.type_parent tp JOIN accepted a ON tp.parent_type_id=a.type_id) "
            if include_subtypes
            else "WITH accepted(type_id) AS (SELECT ?) "
        )
        intermediate_filter = ""
        intermediate_params: tuple[Any, ...] = ()
        if intermediate_type_row is not None:
            if include_subtypes:
                intermediate_filter = (
                    " AND EXISTS (WITH RECURSIVE accepted_intermediate(type_id) AS ("
                    "SELECT ? UNION SELECT tp.child_type_id FROM truth.type_parent tp "
                    "JOIN accepted_intermediate ai ON tp.parent_type_id=ai.type_id) "
                    "SELECT 1 FROM accepted_intermediate ai "
                    "JOIN truth.entity_type iet ON iet.type_id=ai.type_id "
                    "WHERE iet.node_id={intermediate_id})"
                )
            else:
                intermediate_filter = (
                    " AND EXISTS (SELECT 1 FROM truth.entity_type iet "
                    "WHERE iet.type_id=? AND iet.node_id={intermediate_id})"
                )
            intermediate_params = (int(intermediate_type_row[0]),)
        type_count = int(
            self.connection.execute(
                accepted
                + "SELECT COUNT(DISTINCT et.node_id) FROM accepted a "
                "JOIN truth.entity_type et ON et.type_id=a.type_id",
                (int(type_row[0]),),
            ).fetchone()[0]
        )
        path_count = int(
            self.connection.execute(
                f"SELECT COUNT(*) FROM cvt_literal INDEXED BY {index_name} "
                f"WHERE attribute_relation_id=? AND value_relation_id=? AND {value_column} IS NOT NULL",
                tuple(relation_ids),
            ).fetchone()[0]
        )
        if type_count <= path_count:
            base_query = (
                accepted
                + "SELECT n.node_key root_id,n.node_key source_id,? attribute_relation,"
                "? value_relation,cvt.node_key cvt_id,e.value_text,e.value_norm,e.value_num,"
                "e.value_date,e.datatype,e.language,e.edge_id,'type_first' access_path "
                "FROM accepted a "
                "CROSS JOIN truth.entity_type AS et INDEXED BY idx_entity_type_type "
                "CROSS JOIN truth.entity_edge AS ae INDEXED BY idx_entity_edge_head "
                "CROSS JOIN truth.node n CROSS JOIN truth.node cvt "
                "CROSS JOIN truth.literal_edge AS e INDEXED BY idx_literal_edge_head "
                "WHERE et.type_id=a.type_id AND ae.head_id=et.node_id "
                "AND ae.relation_id=? AND e.head_id=ae.tail_id AND e.relation_id=? "
                "AND n.node_id=et.node_id AND cvt.node_id=ae.tail_id"
                + intermediate_filter.format(intermediate_id="ae.tail_id")
            )
            base_params: tuple[Any, ...] = (
                int(type_row[0]),
                relations[0],
                relations[1],
                *relation_ids,
                *intermediate_params,
            )
        else:
            base_query = (
                accepted
                + "SELECT n.node_key root_id,n.node_key source_id,? attribute_relation,"
                "? value_relation,cvt.node_key cvt_id,e.value_text,e.value_norm,e.value_num,"
                "e.value_date,e.datatype,e.language,e.edge_id,'value_first' access_path "
                f"FROM cvt_literal c INDEXED BY {index_name} "
                "JOIN truth.entity_type et ON et.node_id=c.source_id "
                "JOIN accepted a ON a.type_id=et.type_id "
                "JOIN truth.node n ON n.node_id=c.source_id "
                "JOIN truth.node cvt ON cvt.node_id=c.cvt_id "
                "JOIN truth.literal_edge e ON e.edge_id=c.value_edge_id "
                f"WHERE c.attribute_relation_id=? AND c.value_relation_id=? AND c.{value_column} IS NOT NULL"
                + intermediate_filter.format(intermediate_id="c.cvt_id")
            )
            base_params = (
                int(type_row[0]),
                relations[0],
                relations[1],
                *relation_ids,
                *intermediate_params,
            )
        value_owner = "e" if type_count <= path_count else "c"
        rank_expression = (
            f"kgqa_date_start({value_owner}.value_date)"
            if value_column == "value_date"
            else f"{value_owner}.value_num"
        )
        order_clause = f" ORDER BY {rank_expression} {direction},source_id {direction}"
        rows = self.connection.execute(
            base_query + order_clause + " LIMIT ? OFFSET ?",
            (*base_params, max(1, int(limit)), max(0, int(offset))),
        ).fetchall()
        if not rows and type_count > path_count:
            base_query = (
                accepted
                + "SELECT n.node_key root_id,n.node_key source_id,? attribute_relation,"
                "? value_relation,cvt.node_key cvt_id,e.value_text,e.value_norm,e.value_num,"
                "e.value_date,e.datatype,e.language,e.edge_id,'truth_fallback' access_path "
                "FROM accepted a "
                "CROSS JOIN truth.entity_type AS et INDEXED BY idx_entity_type_type "
                "CROSS JOIN truth.entity_edge AS ae INDEXED BY idx_entity_edge_head "
                "CROSS JOIN truth.node n CROSS JOIN truth.node cvt "
                "CROSS JOIN truth.literal_edge AS e INDEXED BY idx_literal_edge_head "
                "WHERE et.type_id=a.type_id AND ae.head_id=et.node_id "
                "AND ae.relation_id=? AND e.head_id=ae.tail_id AND e.relation_id=? "
                "AND n.node_id=et.node_id AND cvt.node_id=ae.tail_id"
                + intermediate_filter.format(intermediate_id="ae.tail_id")
            )
            base_params = (
                int(type_row[0]),
                relations[0],
                relations[1],
                *relation_ids,
                *intermediate_params,
            )
            value_owner = "e"
            rank_expression = (
                "kgqa_date_start(e.value_date)" if value_column == "value_date" else "e.value_num"
            )
            order_clause = f" ORDER BY {rank_expression} {direction},source_id {direction}"
            rows = self.connection.execute(
                base_query + order_clause + " LIMIT ? OFFSET ?",
                (*base_params, max(1, int(limit)), max(0, int(offset))),
            ).fetchall()
        if all_ties and rows:
            winner_value = (
                self._date_start_key(rows[0][value_column])
                if value_column == "value_date"
                else rows[0][value_column]
            )
            tie_expression = (
                f"kgqa_date_start({value_owner}.value_date)"
                if value_column == "value_date"
                else f"{value_owner}.value_num"
            )
            rows = self.connection.execute(
                base_query + f" AND {tie_expression}=?" + order_clause,
                (*base_params, winner_value),
            ).fetchall()
        bindings = [dict(row) for row in rows]
        return ToolResult(
            output_ids=list(dict.fromkeys(str(row["source_id"]) for row in rows)),
            binding_rows=bindings,
            input_count=1,
            output_count=len(bindings),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def lookup_entities_by_literal(
        self,
        relation_path: Iterable[str],
        operator: str,
        value: str,
        value_type: str = "",
        *,
        required_type: str = "",
        include_subtypes: bool = True,
    ) -> ToolResult:
        """Reverse a selective numeric/date literal before materializing a type set."""
        started = time.perf_counter()
        relations = list(relation_path)
        if len(relations) not in {1, 2}:
            raise ValueError("literal relation path must have one direct or two CVT relations")
        if operator not in _OPERATORS or operator == "!=":
            raise ValueError(f"unsupported reverse literal comparison: {operator}")
        runtime_table = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='direct_literal_value'"
        ).fetchone()
        if runtime_table is None:
            return ToolResult(
                status="db_missing",
                error="runtime has no direct_literal_value; run build-literal-index",
            )

        kind = literal_value_kind(value, value_type)
        if kind == "numeric":
            value_column = "value_num"
            try:
                query_value: Any = float(value)
            except ValueError as exc:
                raise ValueError(f"invalid numeric literal seed: {value!r}") from exc
        elif kind == "temporal":
            value_column = "value_date"
            query_value = str(value)
        else:
            return ToolResult(
                status="unsupported",
                error="reverse literal lookup currently supports numeric and date values",
            )

        relation_ids = [self.relation_id(relation) for relation in relations]
        type_cte = ""
        type_join = ""
        type_params: list[Any] = []
        if required_type:
            type_row = self.connection.execute(
                "SELECT type_id FROM truth.type_schema WHERE type_key=?", (required_type,)
            ).fetchone()
            if type_row is None:
                return ToolResult(status="db_missing", error=f"type not found: {required_type}")
            if include_subtypes:
                type_cte = (
                    "WITH RECURSIVE accepted(type_id) AS ("
                    "SELECT ? UNION SELECT tp.child_type_id FROM truth.type_parent tp "
                    "JOIN accepted a ON tp.parent_type_id=a.type_id) "
                )
                type_join = (
                    " JOIN truth.entity_type et ON et.node_id=lookup.source_id"
                    " JOIN accepted accepted_type ON accepted_type.type_id=et.type_id"
                )
            else:
                type_cte = "WITH accepted(type_id) AS (SELECT ?) "
                type_join = (
                    " JOIN truth.entity_type et ON et.node_id=lookup.source_id"
                    " JOIN accepted accepted_type ON accepted_type.type_id=et.type_id"
                )
            type_params.append(int(type_row[0]))

        if len(relations) == 1:
            source_sql = (
                "direct_literal_value lookup JOIN truth.literal_edge value_edge "
                "ON value_edge.edge_id=lookup.edge_id"
            )
            relation_where = "lookup.relation_id=?"
            relation_params: list[Any] = [relation_ids[0]]
            attribute_relation = relations[0]
            value_relation = ""
            cvt_expression = "NULL"
            attribute_edge_expression = "NULL"
        else:
            source_sql = (
                "cvt_literal lookup JOIN truth.literal_edge value_edge "
                "ON value_edge.edge_id=lookup.value_edge_id"
            )
            relation_where = (
                "lookup.attribute_relation_id=? AND lookup.value_relation_id=?"
            )
            relation_params = list(relation_ids)
            attribute_relation, value_relation = relations
            cvt_expression = "cvt.node_key"
            attribute_edge_expression = "lookup.attribute_edge_id"
            source_sql += " JOIN truth.node cvt ON cvt.node_id=lookup.cvt_id"
        query_params = (
            *type_params,
            attribute_relation,
            value_relation,
            *relation_params,
            query_value,
        )
        rows = self.connection.execute(
            type_cte
            + "SELECT DISTINCT source.node_key root_id,source.node_key source_id,"
            + "? attribute_relation,? value_relation,"
            + f"{cvt_expression} cvt_id,value_edge.value_text,value_edge.value_norm,"
            + "value_edge.value_num,value_edge.value_date,value_edge.datatype,"
            + "value_edge.language,value_edge.edge_id,"
            + f"{attribute_edge_expression} attribute_edge_id "
            + f"FROM {source_sql} JOIN truth.node source ON source.node_id=lookup.source_id"
            + type_join
            + f" WHERE {relation_where} AND lookup.{value_column} IS NOT NULL "
            + f"AND lookup.{value_column} {operator} ? ORDER BY source.node_key,value_edge.edge_id",
            query_params,
        ).fetchall()
        bindings = [dict(row) for row in rows]
        ids = list(dict.fromkeys(str(row["source_id"]) for row in rows))
        attributes_by_answer: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in bindings:
            attributes_by_answer[str(row["source_id"])].append(row)
        return ToolResult(
            output_ids=ids,
            binding_rows=bindings,
            proof_bundles=[
                ProofBundle(answer=answer, attributes=tuple(attributes))
                for answer, attributes in attributes_by_answer.items()
            ],
            input_count=1,
            output_count=len(ids),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _date_bounds(value: str) -> tuple[tuple[int, int, int, int, int, float], tuple[int, int, int, int, int, float]] | None:
        match = re.fullmatch(
            r"(-?\d{4})(?:-(\d{2}))?(?:-(\d{2}))?(?:[T ](\d{2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?(?:Z|[+-]\d{2}:?\d{2})?)?",
            str(value or "").strip(),
        )
        if match is None:
            return None
        year = int(match.group(1))
        month_text, day_text = match.group(2), match.group(3)
        hour_text, minute_text, second_text = match.group(4), match.group(5), match.group(6)
        if month_text is None:
            return (year, 1, 1, 0, 0, 0.0), (year, 12, 31, 23, 59, 59.999999)
        month = int(month_text)
        if day_text is None:
            last_day = calendar.monthrange(year, month)[1] if 1 <= year <= 9999 else 31
            return (year, month, 1, 0, 0, 0.0), (year, month, last_day, 23, 59, 59.999999)
        day = int(day_text)
        if hour_text is None:
            return (year, month, day, 0, 0, 0.0), (year, month, day, 23, 59, 59.999999)
        point = (
            year,
            month,
            day,
            int(hour_text),
            int(minute_text),
            float(second_text or 0.0),
        )
        return point, point

    @staticmethod
    def _date_start_key(value: Any) -> float | None:
        """Encode a parsed date lower bound as a SQLite-compatible sortable scalar."""
        if value is None:
            return None
        try:
            bounds = CompactFreebaseStore._date_bounds(str(value))
        except (OverflowError, ValueError):
            return None
        if bounds is None:
            return None
        year, month, day, hour, minute, second = bounds[0]
        return float(
            (((((year * 13 + month) * 32 + day) * 24 + hour) * 60 + minute) * 60)
            + second
        )

    @staticmethod
    def _compare(row: dict[str, Any], operator: str, value: str, value_type: str) -> bool:
        if operator not in _OPERATORS:
            raise ValueError(f"unsupported comparison operator: {operator}")
        kind = str(value_type or "").casefold()
        try:
            if any(token in kind for token in ("int", "float", "number", "decimal", "percent")):
                left: Any = float(row["value_num"])
                right: Any = float(value)
            elif any(token in kind for token in ("date", "time")):
                left_bounds = CompactFreebaseStore._date_bounds(
                    str(row["value_date"] or row["value_norm"] or "")
                )
                right_bounds = CompactFreebaseStore._date_bounds(str(value))
                if left_bounds is None or right_bounds is None:
                    return False
                left_low, left_high = left_bounds
                right_low, right_high = right_bounds
                return {
                    # Keep partial dates useful for ordered comparisons without
                    # treating a gYear as equal to every date inside that year.
                    "=": left_low == right_low and left_high == right_high,
                    "!=": left_low != right_low or left_high != right_high,
                    "<": left_low < right_low,
                    "<=": left_low <= right_high,
                    ">": left_high > right_high,
                    ">=": left_high >= right_low,
                }[operator]
            elif row.get("value_num") is not None and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", str(value)):
                left = float(row["value_num"])
                right = float(value)
            else:
                left = normalize_text(str(row.get("value_norm") or row.get("value_text") or ""))
                right = normalize_text(str(value))
        except (TypeError, ValueError):
            return False
        return {
            "=": left == right,
            "!=": left != right,
            "<": left < right,
            "<=": left <= right,
            ">": left > right,
            ">=": left >= right,
        }[operator]

    def filter_by_literal(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        operator: str,
        value: str,
        value_type: str = "",
        *,
        allow_missing: bool = False,
        exact: bool = False,
        language: str = "",
    ) -> ToolResult:
        started = time.perf_counter()
        candidates = list(dict.fromkeys(str(item) for item in entity_ids if str(item)))
        values = self.literal_values(candidates, relation_path)
        if exact and operator in {"=", "!="}:
            def exact_match(row: dict[str, Any]) -> bool:
                same = str(row.get("value_text", "")) == str(value)
                if language:
                    same = same and str(row.get("language", "")) == language
                return same if operator == "=" else not same

            matched_rows = [row for row in values.binding_rows if exact_match(row)]
        else:
            matched_rows = [
                row for row in values.binding_rows if self._compare(row, operator, value, value_type)
            ]
        matched = list(dict.fromkeys(str(row["source_id"]) for row in matched_rows))
        if allow_missing:
            observed = {str(row["source_id"]) for row in values.binding_rows}
            matched.extend(item for item in candidates if item not in observed)
            matched = list(dict.fromkeys(matched))
        attributes_by_answer: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in matched_rows:
            attributes_by_answer[str(row["source_id"])].append(row)
        return ToolResult(
            output_ids=matched,
            binding_rows=matched_rows,
            proof_bundles=[
                ProofBundle(answer=answer, attributes=tuple(rows))
                for answer, rows in attributes_by_answer.items()
            ],
            input_count=len(candidates),
            output_count=len(matched),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def filter_by_entity(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        target_ids: Iterable[str],
        directions: Iterable[str] | None = None,
    ) -> ToolResult:
        started = time.perf_counter()
        candidates = list(dict.fromkeys(str(item) for item in entity_ids if str(item)))
        targets = set(str(item) for item in target_ids if str(item))
        followed = self.follow_relation_path(candidates, relation_path, directions)
        rows = [row for row in followed.binding_rows if str(row["current_id"]) in targets]
        matched = list(dict.fromkeys(str(row["root_id"]) for row in rows))
        return ToolResult(
            output_ids=matched,
            binding_rows=rows,
            proof_bundles=[
                ProofBundle(answer=str(row["root_id"]), edges=tuple(row["edges"])) for row in rows
            ],
            input_count=len(candidates),
            output_count=len(matched),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def filter_by_type(
        self, entity_ids: Iterable[str], type_id: str, *, include_subtypes: bool = True
    ) -> ToolResult:
        started = time.perf_counter()
        candidates = list(dict.fromkeys(str(item) for item in entity_ids if str(item)))
        row = self.connection.execute(
            "SELECT type_id FROM truth.type_schema WHERE type_key=?", (str(type_id),)
        ).fetchone()
        if row is None:
            return ToolResult(
                input_count=len(candidates), status="db_missing", error=f"type not found: {type_id}"
            )
        target_type_id = int(row[0])
        with self._input_table(candidates) as (table, _, _):
            if include_subtypes:
                query = (
                    "WITH RECURSIVE accepted(type_id) AS (SELECT ? UNION SELECT tp.child_type_id "
                    "FROM truth.type_parent tp JOIN accepted a ON tp.parent_type_id=a.type_id) "
                    f"SELECT DISTINCT i.root_key source_id,ts.type_key matched_type FROM {table} i "
                    "JOIN truth.entity_type et ON et.node_id=i.node_id "
                    "JOIN accepted a ON a.type_id=et.type_id "
                    "JOIN truth.type_schema ts ON ts.type_id=et.type_id ORDER BY i.position"
                )
            else:
                query = (
                    f"SELECT DISTINCT i.root_key source_id,ts.type_key matched_type FROM {table} i "
                    "JOIN truth.entity_type et ON et.node_id=i.node_id "
                    "JOIN truth.type_schema ts ON ts.type_id=et.type_id "
                    "WHERE et.type_id=? ORDER BY i.position"
                )
            rows = self.connection.execute(query, (target_type_id,)).fetchall()
        bindings = [dict(row) for row in rows]
        matched = [str(row["source_id"]) for row in rows]
        return ToolResult(
            output_ids=matched,
            binding_rows=bindings,
            input_count=len(candidates),
            output_count=len(matched),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def get_entities_by_type(self, type_id: str, *, include_subtypes: bool = True) -> ToolResult:
        started = time.perf_counter()
        row = self.connection.execute(
            "SELECT type_id FROM truth.type_schema WHERE type_key=?", (str(type_id),)
        ).fetchone()
        if row is None:
            return ToolResult(status="db_missing", error=f"type not found: {type_id}")
        target = int(row[0])
        if include_subtypes:
            query = (
                "WITH RECURSIVE accepted(type_id) AS (SELECT ? UNION SELECT tp.child_type_id "
                "FROM truth.type_parent tp JOIN accepted a ON tp.parent_type_id=a.type_id) "
                "SELECT DISTINCT n.node_key source_id,ts.type_key matched_type "
                "FROM accepted a JOIN truth.entity_type et ON et.type_id=a.type_id "
                "JOIN truth.node n ON n.node_id=et.node_id "
                "JOIN truth.type_schema ts ON ts.type_id=et.type_id ORDER BY n.node_key"
            )
        else:
            query = (
                "SELECT DISTINCT n.node_key source_id,ts.type_key matched_type "
                "FROM truth.entity_type et JOIN truth.node n ON n.node_id=et.node_id "
                "JOIN truth.type_schema ts ON ts.type_id=et.type_id WHERE et.type_id=? ORDER BY n.node_key"
            )
        rows = self.connection.execute(query, (target,)).fetchall()
        bindings = [dict(row) for row in rows]
        ids = [str(row["source_id"]) for row in rows]
        return ToolResult(
            output_ids=ids,
            binding_rows=bindings,
            input_count=1,
            output_count=len(ids),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def filter_by_time(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        operator: str,
        value: str,
        *,
        allow_missing: bool = False,
    ) -> ToolResult:
        return self.filter_by_literal(
            entity_ids,
            relation_path,
            operator,
            value,
            "datetime",
            allow_missing=allow_missing,
        )

    def _rank(
        self, entity_ids: Iterable[str], relation_path: Iterable[str], descending: bool
    ) -> ToolResult:
        started = time.perf_counter()
        candidates = list(dict.fromkeys(str(item) for item in entity_ids if str(item)))
        values = self.literal_values(candidates, relation_path)

        def rank_key(row: dict[str, Any]) -> tuple[int, Any]:
            if row.get("value_num") is not None:
                return (2, float(row["value_num"]))
            if row.get("value_date"):
                return (1, str(row["value_date"]))
            return (0, str(row.get("value_norm") or row.get("value_text") or ""))

        ranked = sorted(values.binding_rows, key=rank_key, reverse=descending)
        winner_rows = ranked[:1]
        winners = [str(row["source_id"]) for row in winner_rows]
        return ToolResult(
            output_ids=winners,
            binding_rows=winner_rows,
            proof_bundles=[
                ProofBundle(answer=str(row["source_id"]), attributes=(row,)) for row in winner_rows
            ],
            input_count=len(candidates),
            output_count=len(winners),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def argmax(self, entity_ids: Iterable[str], relation_path: Iterable[str]) -> ToolResult:
        return self._rank(entity_ids, relation_path, True)

    def argmin(self, entity_ids: Iterable[str], relation_path: Iterable[str]) -> ToolResult:
        return self._rank(entity_ids, relation_path, False)

    @staticmethod
    def intersect(entity_sets: Iterable[Iterable[str]]) -> ToolResult:
        started = time.perf_counter()
        sets = [set(str(value) for value in values) for values in entity_sets]
        result = sorted(set.intersection(*sets)) if sets else []
        return ToolResult(
            output_ids=result,
            input_count=sum(len(values) for values in sets),
            output_count=len(result),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def union(entity_sets: Iterable[Iterable[str]]) -> ToolResult:
        started = time.perf_counter()
        values = [list(items) for items in entity_sets]
        result = list(dict.fromkeys(str(item) for items in values for item in items))
        return ToolResult(
            output_ids=result,
            input_count=sum(len(items) for items in values),
            output_count=len(result),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def count(entity_ids: Iterable[str]) -> ToolResult:
        started = time.perf_counter()
        values = list(dict.fromkeys(str(item) for item in entity_ids))
        result = str(len(values))
        return ToolResult(
            output_ids=[result],
            binding_rows=[{"count": len(values)}],
            input_count=len(values),
            output_count=1,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def project(entity_ids: Iterable[str]) -> ToolResult:
        values = list(dict.fromkeys(str(item) for item in entity_ids if str(item)))
        return ToolResult(output_ids=values, input_count=len(values), output_count=len(values))
