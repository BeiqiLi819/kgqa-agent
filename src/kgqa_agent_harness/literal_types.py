from __future__ import annotations

import re


_TEMPORAL_LOCAL_NAMES = {
    "date",
    "datetime",
    "time",
    "gyear",
    "gyearmonth",
    "gmonth",
    "gmonthday",
    "gday",
}
_NUMERIC_LOCAL_NAMES = {
    "byte",
    "decimal",
    "double",
    "float",
    "int",
    "integer",
    "long",
    "negativeinteger",
    "nonnegativeinteger",
    "nonpositiveinteger",
    "positiveinteger",
    "short",
    "unsignedbyte",
    "unsignedint",
    "unsignedlong",
    "unsignedshort",
}
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def literal_value_kind(value: str, value_type: str = "") -> str:
    """Classify benchmark/Freebase literal datatypes consistently.

    Full XMLSchema IRIs such as ``...#gYear`` must be classified before the
    lexical value is considered; otherwise a year like ``1959`` is mistaken
    for a numeric value even though it is indexed in the date column.
    """

    datatype = str(value_type or "").strip().casefold()
    local_name = re.split(r"[#/:]", datatype)[-1]
    if local_name in _TEMPORAL_LOCAL_NAMES or datatype in {
        "type.datetime",
        "datetime",
    }:
        return "temporal"
    if (
        local_name in _NUMERIC_LOCAL_NAMES
        or datatype in {"number", "numeric", "percent", "percentage", "type.float", "type.int"}
        or any(token in local_name for token in ("decimal", "number", "percent"))
    ):
        return "numeric"
    if not datatype and _NUMBER_RE.fullmatch(str(value).strip()):
        return "numeric"
    return "text"


def is_indexable_literal(value: str, value_type: str, operator: str) -> bool:
    return bool(value) and operator != "!=" and literal_value_kind(value, value_type) in {
        "numeric",
        "temporal",
    }
