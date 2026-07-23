from __future__ import annotations

import re
from typing import Any, Iterable

from .models import QuerySketch, RelationSlot


_SPACE_RE = re.compile(r"\s+")
_DATE_RE = re.compile(r"(?<![\w.])-?\d{4}-\d{1,2}(?:-\d{1,2})?(?![\w.])")
_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w.])")

_COMPARATORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:at least|no less than|not less than)\b"), ">="),
    (re.compile(r"\b(?:at most|no more than|not more than)\b"), "<="),
    (re.compile(r"\b(?:less than|fewer than|below|under)\b"), "<"),
    (re.compile(r"\b(?:greater than|more than|higher than|above|over)\b"), ">"),
    (re.compile(r"\b(?:equal to|equals|exactly)\b"), "="),
    (re.compile(r"\b(?:before|earlier than|prior to)\b"), "<"),
    (re.compile(r"\b(?:after|later than|since)\b"), ">"),
)

_ARGMAX_RE = re.compile(
    r"\b(?:latest|most recent(?:ly)?|newest|largest|highest|greatest|longest|most populous|maximum)\b"
)
_ARGMIN_RE = re.compile(
    r"\b(?:earliest|oldest|smallest|lowest|least populous|shortest|minimum)\b"
)
_COUNT_RE = re.compile(r"\b(?:how many|number of|count of|total number)\b")
_TEMPORAL_RE = re.compile(
    r"\b(?:date|year|when|before|after|during|between|since|until|born|died|"
    r"established|founded|released|published|started|ended)\b"
)
_PERCENT_RE = re.compile(r"(?:%|\bpercent(?:age)?\b|\brate\b)")

_ANSWER_TYPES: tuple[tuple[re.Pattern[str], tuple[str, str]], ...] = (
    (re.compile(r"\b(?:countries|country|nations|nation)\b"), ("entity", "location.country")),
    (re.compile(r"\b(?:cities|city|towns|town)\b"), ("entity", "location.citytown")),
    (re.compile(r"\b(?:actors|actor|people|person|who)\b"), ("entity", "people.person")),
    (re.compile(r"\b(?:films|film|movies|movie)\b"), ("entity", "film.film")),
    (re.compile(r"\b(?:languages|language)\b"), ("entity", "language.human_language")),
    (re.compile(r"\b(?:museums|museum)\b"), ("entity", "architecture.museum")),
    (re.compile(r"\b(?:teams|team)\b"), ("entity", "sports.sports_team")),
    (re.compile(r"\b(?:dates|date|years|year|when)\b"), ("literal", "date")),
)

_PHRASE_STOPWORDS = {
    "a", "an", "are", "did", "do", "does", "had", "has", "have", "in", "is", "of",
    "on", "that", "the", "to", "was", "were", "what", "when", "which", "who", "whose",
}

_BUSINESS_OPERATORS = {
    "argmax", "argmin", "count", "filter_by_entity", "filter_by_literal",
    "filter_by_time", "filter_by_type", "group_count_filter", "intersect", "union",
    "=", "<", "<=", ">", ">=",
}


def _normalize(value: str) -> str:
    return _SPACE_RE.sub(" ", str(value).casefold().strip())


def _anchor_view(topic_entities: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    anchors: list[dict[str, Any]] = []
    for index, item in enumerate(topic_entities):
        if not isinstance(item, dict):
            continue
        mid = str(item.get("mid") or item.get("id") or "")
        name = str(item.get("name") or item.get("label") or "")
        anchors.append(
            {
                "anchor_id": f"topic_{index + 1}",
                "mid": mid,
                "name": name,
                "role": str(item.get("role") or "topic_entity"),
                "types": list(item.get("types") or ()),
            }
        )
    return tuple(anchors)


def _literal_values(question: str, normalized: str) -> tuple[dict[str, str], ...]:
    seen: set[tuple[str, str]] = set()
    values: list[dict[str, str]] = []
    date_spans = {match.span() for match in _DATE_RE.finditer(question)}
    for match in _DATE_RE.finditer(question):
        value = match.group(0)
        key = (value, "date")
        if key not in seen:
            seen.add(key)
            values.append({"value": value, "value_type": "date"})
    for match in _NUMBER_RE.finditer(question):
        if any(start <= match.start() and match.end() <= end for start, end in date_spans):
            continue
        raw = match.group(0)
        value = raw.removesuffix("%").replace(",", "")
        if raw.endswith("%") or _PERCENT_RE.search(normalized):
            value_type = "percentage"
        elif len(value.lstrip("-")) == 4 and value.lstrip("-").isdigit() and _TEMPORAL_RE.search(normalized):
            value_type = "date"
        else:
            value_type = "number"
        key = (value, value_type)
        if key not in seen:
            seen.add(key)
            values.append({"value": value, "value_type": value_type})
    return tuple(values)


def _content_phrase(normalized: str, literals: tuple[dict[str, str], ...]) -> str:
    value_tokens = {
        token
        for item in literals
        for token in re.findall(r"[0-9a-z]+", str(item.get("value", "")).casefold())
    }
    tokens = [
        token
        for token in re.findall(r"[0-9a-z]+", normalized)
        if token not in _PHRASE_STOPWORDS and token not in value_tokens
    ]
    return " ".join(tokens)


def _answer_type(normalized: str, *, count: bool) -> tuple[str, str]:
    if count:
        return "literal", "number"
    for pattern, answer in _ANSWER_TYPES:
        if pattern.search(normalized):
            return answer
    return "entity", ""


def _memory_prediction(
    memory_hits: Iterable[Any], *, limit: int = 5
) -> tuple[str, tuple[str, ...], float, dict[str, Any]]:
    pattern_scores: dict[str, float] = {}
    rows: list[tuple[str, tuple[str, ...], float]] = []
    for rank, hit in enumerate(memory_hits, 1):
        if rank > limit:
            break
        example = getattr(hit, "planner_example", None)
        if not isinstance(example, dict):
            continue
        pattern = str(example.get("pattern", ""))
        if not pattern:
            continue
        bm25_score = float(getattr(hit, "bm25_score", 0.0) or 0.0)
        weight = max(bm25_score, 0.05) / rank
        operators = tuple(
            dict.fromkeys(
                str(value)
                for value in example.get("operators", [])
                if str(value) in _BUSINESS_OPERATORS
            )
        )
        rows.append((pattern, operators, weight))
        pattern_scores[pattern] = pattern_scores.get(pattern, 0.0) + weight
    if not pattern_scores:
        return "", (), 0.0, {}
    pattern = max(pattern_scores, key=lambda key: (pattern_scores[key], key))
    total = sum(pattern_scores.values())
    confidence = pattern_scores[pattern] / total if total else 0.0
    operator_scores: dict[str, float] = {}
    selected_weight = 0.0
    for row_pattern, operators, weight in rows:
        if row_pattern != pattern:
            continue
        selected_weight += weight
        for operator in operators:
            operator_scores[operator] = operator_scores.get(operator, 0.0) + weight
    selected_operators = tuple(
        sorted(
            operator
            for operator, score in operator_scores.items()
            if selected_weight and score / selected_weight >= 0.6
        )
    )
    diagnostics = {
        "memory_pattern_scores": dict(sorted(pattern_scores.items())),
        "memory_pattern_confidence": confidence,
        "memory_examples_considered": len(rows),
    }
    if confidence < 0.65:
        return "", (), confidence, diagnostics
    return pattern, selected_operators, confidence, diagnostics


class RuleBasedQueryAnalyzer:
    """Conservative question-only QuerySketch baseline."""

    name = "rule_v1"

    def analyze(
        self,
        question: str,
        *,
        topic_entities: Iterable[dict[str, Any]] = (),
        memory_hits: Iterable[Any] = (),
    ) -> QuerySketch:
        text = str(question or "").strip()
        normalized = _normalize(text)
        literals = _literal_values(text, normalized)
        comparator = next(
            (operator for pattern, operator in _COMPARATORS if pattern.search(normalized)),
            "",
        )
        is_count = bool(_COUNT_RE.search(normalized))
        ordering = ""
        if _ARGMAX_RE.search(normalized):
            ordering = "desc"
            lexical_pattern = "argmax"
        elif _ARGMIN_RE.search(normalized):
            ordering = "asc"
            lexical_pattern = "argmin"
        elif is_count:
            lexical_pattern = "count"
        elif re.search(r"\b(?:either|or)\b", normalized):
            lexical_pattern = "union"
        elif re.search(r"\b(?:both|as well as)\b", normalized):
            lexical_pattern = "intersection"
        elif literals or comparator:
            lexical_pattern = "set_then_filter" if re.search(r"\b(?:which|what|who)\b", normalized) else "constraint_filter"
        else:
            lexical_pattern = "chain"

        lexical_confidence = {
            "argmax": 0.85,
            "argmin": 0.85,
            "count": 0.95,
            "set_then_filter": 0.75 if comparator else 0.65,
            "constraint_filter": 0.65,
            "intersection": 0.8,
            "union": 0.7,
            "chain": 0.55,
        }[lexical_pattern]
        memory_pattern, memory_operators, memory_confidence, memory_diagnostics = (
            _memory_prediction(memory_hits)
        )
        use_memory = bool(memory_pattern) and lexical_confidence < 0.9
        pattern = memory_pattern if use_memory else lexical_pattern

        answer_kind, answer_type = _answer_type(normalized, count=is_count)
        phrase = _content_phrase(normalized, literals)
        slots: list[RelationSlot] = []
        operators: list[str] = []
        first_literal = literals[0] if literals else {"value": "", "value_type": ""}
        memory_filter_tool = next(
            (value for value in memory_operators if value.startswith("filter_by_")), ""
        )

        if pattern == "set_then_filter":
            slots.append(
                RelationSlot(
                    slot_id="set_1",
                    role="set_relation",
                    phrase=phrase,
                    target="candidate_set",
                    target_type=answer_type if answer_kind == "entity" else "",
                )
            )
            if first_literal["value_type"] == "date":
                filter_tool = "filter_by_time"
            elif first_literal["value"]:
                filter_tool = "filter_by_literal"
            else:
                filter_tool = memory_filter_tool
            constraint_operator = comparator or ("=" if first_literal["value"] else "")
            slots.append(
                RelationSlot(
                    slot_id="constraint_1",
                    role="constraint_relation",
                    phrase=phrase,
                    source="candidate_set",
                    target="answer_set",
                    operator=constraint_operator,
                    value=first_literal["value"],
                    value_type=first_literal["value_type"],
                    depends_on=("set_1",),
                )
            )
            operators.extend(value for value in (filter_tool, constraint_operator) if value)
        elif pattern == "constraint_filter":
            if first_literal["value_type"] == "date":
                filter_tool = "filter_by_time"
            elif first_literal["value"]:
                filter_tool = "filter_by_literal"
            else:
                filter_tool = memory_filter_tool
            constraint_operator = comparator or ("=" if first_literal["value"] else "")
            slots.append(
                RelationSlot(
                    slot_id="constraint_1",
                    role="constraint_relation",
                    phrase=phrase,
                    target="answer_set",
                    operator=constraint_operator,
                    value=first_literal["value"],
                    value_type=first_literal["value_type"],
                )
            )
            operators.extend(value for value in (filter_tool, constraint_operator) if value)
        elif pattern in {"argmax", "argmin"}:
            slots.append(
                RelationSlot(
                    slot_id="attribute_1",
                    role="attribute_relation",
                    phrase=phrase,
                    target="ranked_answer",
                    target_type=answer_type if answer_kind == "entity" else "",
                )
            )
            operators.append(pattern)
        elif pattern == "count":
            slots.append(RelationSlot("set_1", "set_relation", phrase, target="count_input"))
            operators.append("count")
        elif pattern in {"intersection", "union"}:
            logical_tool = "intersect" if pattern == "intersection" else "union"
            slots.extend(
                (
                    RelationSlot("branch_1", "set_relation", phrase, target="branch_1_set"),
                    RelationSlot("branch_2", "set_relation", phrase, target="branch_2_set"),
                    RelationSlot(
                        "combine_1",
                        pattern,
                        phrase,
                        source="branch_1_set,branch_2_set",
                        target="answer_set",
                        depends_on=("branch_1", "branch_2"),
                    ),
                )
            )
            operators.append(logical_tool)
        else:
            slots.append(
                RelationSlot(
                    slot_id="projection_1",
                    role="projection_relation",
                    phrase=phrase,
                    target="answer_set",
                    target_type=answer_type,
                )
            )

        if use_memory:
            operators = list(dict.fromkeys((*memory_operators, *operators)))
        confidence = memory_confidence if use_memory else lexical_confidence
        return QuerySketch(
            question=text,
            pattern=pattern,
            answer_kind=answer_kind,
            answer_type=answer_type,
            anchors=_anchor_view(topic_entities),
            slots=tuple(slots),
            operators=tuple(dict.fromkeys(operators)),
            literal_values=literals,
            aggregation="count" if is_count else "",
            ordering=ordering,
            analyzer=self.name,
            confidence=confidence,
            diagnostics={
                "question_only": True,
                "normalized_question": normalized,
                "lexical_pattern": lexical_pattern,
                "memory_assisted": use_memory,
                **memory_diagnostics,
            },
        )
