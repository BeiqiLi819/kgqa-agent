from __future__ import annotations

from collections.abc import Iterable

from .models import ToolResult
from .store import CompactFreebaseStore


class KGTools:
    """Typed tool facade shared by gold execution and the later agent harness."""

    def __init__(self, store: CompactFreebaseStore) -> None:
        self.store = store

    def resolve_entity(self, mention: str, limit: int | None = None) -> ToolResult:
        return self.store.resolve_entity(mention, limit)

    def get_entity_metadata(self, entity_ids: Iterable[str]) -> ToolResult:
        return self.store.get_entity_metadata(entity_ids)

    def get_relation_metadata(self, relations: Iterable[str]) -> ToolResult:
        return self.store.get_relation_metadata(relations)

    def observe_relations(self, entity_ids: Iterable[str]) -> ToolResult:
        return self.store.observe_relations(entity_ids)

    def observe_relation_options(
        self, entity_ids: Iterable[str], *, include_cvt_paths: bool = False
    ) -> ToolResult:
        return self.store.observe_relation_options(
            entity_ids, include_cvt_paths=include_cvt_paths
        )

    def observe_cvt_relation_options(
        self, entity_ids: Iterable[str], relation: str, direction: str
    ) -> ToolResult:
        return self.store.observe_cvt_relation_options(entity_ids, relation, direction)

    def expand_forward(self, entity_ids: Iterable[str], relation: str) -> ToolResult:
        return self.store.expand_forward(entity_ids, relation)

    def expand_reverse(self, entity_ids: Iterable[str], relation: str) -> ToolResult:
        return self.store.expand_reverse(entity_ids, relation)

    def follow_relation_path(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        directions: Iterable[str] | None = None,
    ) -> ToolResult:
        return self.store.follow_relation_path(entity_ids, relation_path, directions)

    def filter_by_entity(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        target_ids: Iterable[str],
        directions: Iterable[str] | None = None,
    ) -> ToolResult:
        return self.store.filter_by_entity(entity_ids, relation_path, target_ids, directions)

    def filter_by_literal(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        operator: str,
        value: str,
        value_type: str = "",
        *,
        allow_missing: bool = False,
    ) -> ToolResult:
        return self.store.filter_by_literal(
            entity_ids, relation_path, operator, value, value_type, allow_missing=allow_missing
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
        return self.store.lookup_entities_by_literal(
            relation_path,
            operator,
            value,
            value_type,
            required_type=required_type,
            include_subtypes=include_subtypes,
        )

    def filter_by_type(
        self, entity_ids: Iterable[str], type_id: str, *, include_subtypes: bool = True
    ) -> ToolResult:
        return self.store.filter_by_type(entity_ids, type_id, include_subtypes=include_subtypes)

    def filter_by_time(
        self,
        entity_ids: Iterable[str],
        relation_path: Iterable[str],
        operator: str,
        value: str,
        *,
        allow_missing: bool = False,
    ) -> ToolResult:
        return self.store.filter_by_time(
            entity_ids, relation_path, operator, value, allow_missing=allow_missing
        )

    def intersect(self, entity_sets: Iterable[Iterable[str]]) -> ToolResult:
        return self.store.intersect(entity_sets)

    def union(self, entity_sets: Iterable[Iterable[str]]) -> ToolResult:
        return self.store.union(entity_sets)

    def count(self, entity_ids: Iterable[str]) -> ToolResult:
        return self.store.count(entity_ids)

    def argmax(self, entity_ids: Iterable[str], relation_path: Iterable[str]) -> ToolResult:
        return self.store.argmax(entity_ids, relation_path)

    def argmin(self, entity_ids: Iterable[str], relation_path: Iterable[str]) -> ToolResult:
        return self.store.argmin(entity_ids, relation_path)

    def project(self, entity_ids: Iterable[str]) -> ToolResult:
        return self.store.project(entity_ids)
