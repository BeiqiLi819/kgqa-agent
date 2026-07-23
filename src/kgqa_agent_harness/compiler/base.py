from __future__ import annotations

from typing import Any

from ..models import DatasetRecord, FormalQuery, QueryGraph


class CompileError(ValueError):
    def __init__(
        self,
        reason: str,
        *,
        status: str = "compile_unsupported",
        sample_id: str = "",
        syntax: str = "",
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.sample_id = sample_id
        self.syntax = syntax

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "sample_id": self.sample_id,
            "reason": self.reason,
            "syntax": self.syntax,
        }


def compile_formal_query(record: DatasetRecord, formal: FormalQuery) -> QueryGraph:
    try:
        if formal.kind == "sparql":
            from .sparql import compile_sparql

            return compile_sparql(record, formal)
        if formal.kind == "webqsp_parse":
            from .webqsp import compile_webqsp_parse

            return compile_webqsp_parse(record, formal)
        if formal.kind == "grail_graph_query":
            from .grail import compile_grail_graph_query

            return compile_grail_graph_query(record, formal)
        raise CompileError(f"unknown formal query kind: {formal.kind}")
    except CompileError as exc:
        if not exc.sample_id:
            exc.sample_id = record.sample_id
        raise
