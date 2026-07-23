from __future__ import annotations

from dataclasses import dataclass


NAME_PREDICATE = "type.object.name"
ALIAS_PREDICATE = "common.topic.alias"
TYPE_PREDICATE = "type.object.type"
TYPE_EXTENDS_PREDICATE = "type.type.extends"
MEDIATOR_PREDICATE = "freebase.type_hints.mediator"

# Freebase exposes type inheritance through both the generic type relation and
# the type-profile relations used by the GrailQA Freebase setup.  They encode
# schema hierarchy, not ordinary entity edges.
TYPE_PARENT_PREDICATES = {
    TYPE_EXTENDS_PREDICATE: 1,
    "freebase.type_profile.included_types": 2,
    "freebase.type_profile.strict_included_types": 4,
}

# These are inverse schema declarations.  A row
#   <type> type.type.properties <property>
# supplies the property's domain, while expected_by supplies its range.
INVERSE_RELATION_PROPERTY_FIELDS = {
    "type.type.properties": "schema_type_key",
    "type.type.expected_by": "expected_type_key",
}

RELATION_PROPERTY_FIELDS = {
    "type.property.schema": "schema_type_key",
    "type.property.expected_type": "expected_type_key",
    "type.property.reverse_property": "reverse_relation",
    "type.property.master_property": "master_relation",
    "type.property.unique": "is_unique",
}

SPECIAL_PREDICATES = {
    NAME_PREDICATE,
    ALIAS_PREDICATE,
    TYPE_PREDICATE,
    *TYPE_PARENT_PREDICATES,
    MEDIATOR_PREDICATE,
    *RELATION_PROPERTY_FIELDS,
    *INVERSE_RELATION_PROPERTY_FIELDS,
}

# These are presentation, provenance, web-document, or build-system facts. They
# do not participate in executable CWQ/WebQSP/GrailQA graph patterns. Notably,
# common.topic.notable_for, common.notable_for.object/notable_object,
# common.topic.notable_types, kg.object_profile.prominent_type, user.*, base.*,
# and common.topic.image remain available.
DROP_EXACT = {
    "type.object.guid",
    "type.object.key",
    "type.object.permission",
    "type.object.creator",
    "type.object.timestamp",
    "type.object.attribution",
    "common.topic.webpage",
    "common.topic.topic_equivalent_webpage",
    "common.topic.description",
    "common.topic.article",
    "common.notable_for.display_name",
    "common.notable_for.predicate",
}

DROP_PREFIXES = (
    "dataworld.",
    "common.document.",
    "common.webpage.",
    "common.image.",
)


@dataclass(frozen=True)
class RetentionDecision:
    keep: bool
    category: str
    reason: str


def keep_label_language(language: str | None) -> bool:
    return str(language or "").casefold() in {"", "en"}


def classify_predicate(relation: str) -> RetentionDecision:
    if relation in SPECIAL_PREDICATES:
        return RetentionDecision(True, "metadata", "required_schema_or_entity_metadata")
    if relation in DROP_EXACT:
        return RetentionDecision(False, "drop", "technical_exact")
    if relation.startswith(DROP_PREFIXES):
        return RetentionDecision(False, "drop", "technical_prefix")
    if relation.startswith("type."):
        return RetentionDecision(False, "drop", "unhandled_type_system_metadata")
    if "." not in relation:
        return RetentionDecision(False, "drop", "not_relation_shaped")
    return RetentionDecision(True, "semantic", "semantic_relation")


def keep_semantic_literal(relation: str, language: str | None) -> RetentionDecision:
    relation_decision = classify_predicate(relation)
    if not relation_decision.keep or relation_decision.category != "semantic":
        return relation_decision
    if not keep_label_language(language):
        return RetentionDecision(False, "drop", "non_english_literal")
    return relation_decision
