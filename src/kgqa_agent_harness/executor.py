from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math
import re
import sqlite3
import time
from typing import Any

from .compiler.planner import compile_query_graph_to_tool_plan
from .models import ExecutionResult, ExecutionTraceStep, ProofBundle, ToolCall, ToolPlan
from .store import CompactFreebaseStore


class ToolPlanExecutor:
    _NUMERIC_DATATYPES = {
        "decimal", "double", "float", "integer", "int", "long", "short", "byte",
        "nonnegativeinteger", "nonpositiveinteger", "negativeinteger", "positiveinteger",
        "unsignedlong", "unsignedint", "unsignedshort", "unsignedbyte",
        "type.float", "type.int",
    }
    _TEMPORAL_DATATYPES = {
        "date", "datetime", "time", "gyear", "gyearmonth", "gmonth", "gmonthday",
        "gday", "type.datetime",
    }

    def __init__(self, store: CompactFreebaseStore, *, timeout_ms: int = 30_000) -> None:
        self.store = store
        self.timeout_ms = max(1, int(timeout_ms))

    @staticmethod
    def _copy_binding(row: dict[str, Any]) -> dict[str, Any]:
        copied = dict(row)
        copied["_proof"] = list(row.get("_proof", []))
        copied["_attributes"] = list(row.get("_attributes", []))
        copied["_attribute_values"] = dict(row.get("_attribute_values", {}))
        return copied

    @staticmethod
    def _distinct(rows: list[dict[str, Any]], variables: list[str]) -> list[dict[str, Any]]:
        seen: set[tuple[Any, ...]] = set()
        output: list[dict[str, Any]] = []
        for row in rows:
            key = tuple(row.get(variable) for variable in variables)
            if key not in seen:
                seen.add(key)
                output.append(row)
        return output

    @staticmethod
    def _rank_value(value: Any) -> tuple[int, Any]:
        text = str(value or "")
        try:
            number = float(text)
            if math.isfinite(number):
                return (2, number)
        except ValueError:
            pass
        date_match = re.fullmatch(
            r"(-?\d{4})(?:-(\d{2}))?(?:-(\d{2}))?(?:[T ].*)?", text
        )
        if date_match:
            year = int(date_match.group(1))
            month = int(date_match.group(2) or 1)
            day = int(date_match.group(3) or 1)
            return (2, year * 10_000 + month * 100 + day)
        if len(text) >= 4 and text[:4].lstrip("-").isdigit():
            return (1, text)
        return (0, text.casefold())

    @staticmethod
    def _rank_row(
        row: dict[str, Any],
        variable: str,
        order_cast: str = "",
        value_type: str = "",
    ) -> tuple[Any, ...]:
        attribute = row.get("_attribute_values", {}).get(variable)
        if attribute:
            datatype = str(attribute.get("datatype") or value_type or "").casefold()
            datatype_name = datatype.rsplit("#", 1)[-1].removeprefix("xsd:")
            value_text = str(attribute.get("value_text") or row.get(variable) or "")
            requested = str(order_cast or "").casefold()
            requested_name = requested.rsplit("#", 1)[-1].removeprefix("xsd:")
            if requested_name in ToolPlanExecutor._NUMERIC_DATATYPES or requested_name == "number":
                try:
                    number = float(value_text)
                    if math.isfinite(number):
                        return (5, number)
                except ValueError:
                    return (0, "")
                return (0, "")
            if requested_name in ToolPlanExecutor._TEMPORAL_DATATYPES:
                bounds = CompactFreebaseStore._date_bounds(value_text)
                return (5, bounds[0]) if bounds is not None else (0, "")
            if not datatype:
                return (3, value_text.casefold())
            if (
                datatype_name in ToolPlanExecutor._NUMERIC_DATATYPES
                and attribute.get("value_num") is not None
            ):
                return (2, float(attribute["value_num"]))
            date_value = attribute.get("value_date")
            if datatype_name in ToolPlanExecutor._TEMPORAL_DATATYPES and date_value:
                bounds = CompactFreebaseStore._date_bounds(str(date_value))
                if bounds is not None:
                    return (2, bounds[0])
            if datatype_name in {"string", "type.rawstring", "type.text"}:
                return (3, value_text.casefold())
            return (1, (datatype, value_text.casefold()))
        return ToolPlanExecutor._rank_value(row.get(variable))

    def _optimize_anchor_order(self, plan: ToolPlan) -> tuple[ToolPlan, ExecutionTraceStep | None]:
        graph = plan.query_graph
        if graph is None or len(graph.anchors) < 2:
            return plan, None
        scores: dict[str, int] = {}
        diagnostics: list[dict[str, Any]] = []
        for anchor in graph.anchors:
            estimates: list[int] = []
            for edge in graph.edges:
                if edge.head == anchor:
                    estimate = self.store.estimate_expansion_count(anchor, edge.relation, "forward")
                elif edge.tail == anchor:
                    estimate = self.store.estimate_expansion_count(anchor, edge.relation, "reverse")
                else:
                    continue
                if estimate is not None:
                    estimates.append(estimate)
            score = min(estimates) if estimates else 2**63 - 1
            scores[anchor] = score
            diagnostics.append({"anchor": anchor, "estimated_first_hop": score})
        optimized = compile_query_graph_to_tool_plan(graph, anchor_scores=scores)
        original_anchor = next(
            (
                str(call.arguments.get("value", ""))
                for call in plan.calls
                if call.tool == "seed_entity"
            ),
            "",
        )
        selected_anchor = next(
            (
                str(call.arguments.get("value", ""))
                for call in optimized.calls
                if call.tool == "seed_entity"
            ),
            "",
        )
        if selected_anchor == original_anchor:
            return plan, None
        return optimized, ExecutionTraceStep(
            call_id="__anchor_optimizer__",
            tool="optimize_anchor",
            input_count=len(graph.anchors),
            output_count=1,
            elapsed_ms=0.0,
            status="success",
            samples=tuple(
                [
                    {
                        "original_anchor": original_anchor,
                        "selected_anchor": selected_anchor,
                    },
                    *diagnostics,
                ]
            ),
        )

    def _run_call(self, call: ToolCall, slots: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        tool = call.tool
        inputs = [slots[name] for name in call.inputs]
        rows = inputs[0] if inputs else []
        args = call.arguments

        if not rows and tool not in {
            "seed_entity", "seed_type", "seed_literal", "argmax_by_type", "argmin_by_type",
            "union", "join", "count"
        }:
            return []

        if tool == "seed_entity":
            return [{str(args["variable"]): str(args["value"]), "_proof": [], "_attributes": []}]
        if tool == "seed_type":
            result = self.store.get_entities_by_type(
                str(args["type_id"]), include_subtypes=bool(args.get("include_subtypes", True))
            )
            variable = str(args["variable"])
            return [
                {variable: entity_id, "_proof": [], "_attributes": [{"type": args["type_id"]}]}
                for entity_id in result.output_ids
            ]
        if tool == "seed_literal":
            source_variable = str(args["source_variable"])
            target_variable = str(args["target_variable"])
            result = self.store.lookup_entities_by_literal(
                call.relation_path,
                call.operator or "=",
                call.value,
                call.value_type,
                required_type=str(args.get("required_type", "")),
                include_subtypes=bool(args.get("include_subtypes", True)),
            )
            if result.status != "success":
                raise KeyError(result.error or result.status)
            output: list[dict[str, Any]] = []
            for attribute in result.binding_rows:
                annotated = {**attribute, "variable": target_variable}
                output.append(
                    {
                        source_variable: str(attribute["source_id"]),
                        target_variable: str(
                            attribute.get("value_text")
                            or attribute.get("value_norm")
                            or ""
                        ),
                        "_proof": [],
                        "_attributes": [annotated],
                        "_attribute_values": {target_variable: annotated},
                    }
                )
            return output
        if tool in {"argmax_by_type", "argmin_by_type"}:
            source_variable = str(args["source_variable"])
            target_variable = str(args["value_variable"])
            rank_kwargs = {
                "value_type": call.value_type,
                "include_subtypes": bool(args.get("include_subtypes", False)),
                "descending": tool == "argmax_by_type",
                "limit": max(1, int(args.get("limit", 1))),
                "offset": max(0, int(args.get("offset", 0))),
                "all_ties": bool(args.get("all_ties", False)),
            }
            result = (
                self.store.literal_values_by_type(
                    str(args["type_id"]), call.relation_path[0], **rank_kwargs
                )
                if len(call.relation_path) == 1
                else self.store.cvt_literal_values_by_type(
                    str(args["type_id"]),
                    call.relation_path,
                    intermediate_type=str(args.get("intermediate_type", "")),
                    **rank_kwargs,
                )
            )
            if result.status != "success":
                raise KeyError(result.error or result.status)
            candidates: list[dict[str, Any]] = []
            for attribute in result.binding_rows:
                annotated = {**attribute, "variable": target_variable}
                candidate = {
                    source_variable: str(attribute["source_id"]),
                    target_variable: str(attribute.get("value_text") or attribute.get("value_norm") or ""),
                    "_proof": [],
                    "_attributes": [annotated, {"type": args["type_id"]}],
                    "_attribute_values": {target_variable: annotated},
                }
                intermediate_variable = str(args.get("intermediate_variable", ""))
                if intermediate_variable and attribute.get("cvt_id"):
                    candidate[intermediate_variable] = str(attribute["cvt_id"])
                candidates.append(candidate)
            return candidates
        if tool in {"expand_forward", "expand_reverse"}:
            source_variable = str(args["source_variable"])
            target_variable = str(args["target_variable"])
            sources = list(dict.fromkeys(str(row[source_variable]) for row in rows if row.get(source_variable)))
            relation = call.relation_path[0]
            if tool == "expand_forward":
                coverage = self.store.relation_coverage([relation])[relation]
                if coverage["literal_edge_count"] > 0 and coverage["entity_edge_count"] == 0:
                    return self._run_call(replace(call, tool="expand_literal"), slots)
            result = (
                self.store.expand_forward(sources, relation)
                if tool == "expand_forward"
                else self.store.expand_reverse(sources, relation)
            )
            by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for edge in result.binding_rows:
                by_source[str(edge["source_id"])].append(edge)
            output: list[dict[str, Any]] = []
            for row in rows:
                for edge in by_source.get(str(row.get(source_variable, "")), []):
                    if target_variable in row and str(row[target_variable]) != str(edge["target_id"]):
                        continue
                    child = self._copy_binding(row)
                    child[target_variable] = str(edge["target_id"])
                    child["_proof"].append(
                        {
                            "head": edge["source_id"] if tool == "expand_forward" else edge["target_id"],
                            "relation": relation,
                            "tail": edge["target_id"] if tool == "expand_forward" else edge["source_id"],
                            "direction": "forward" if tool == "expand_forward" else "reverse",
                        }
                    )
                    output.append(child)
            return output
        if tool == "expand_auto":
            relation = call.relation_path[0]
            coverage = self.store.relation_coverage([relation])[relation]
            if relation in {"type.object.name", "common.topic.alias"} or (
                coverage["literal_edge_count"] > 0 and coverage["entity_edge_count"] == 0
            ):
                return self._run_call(replace(call, tool="expand_literal"), slots)
            return self._run_call(replace(call, tool="expand_forward"), slots)
        if tool == "filter_edge":
            head_variable = str(args["head_variable"])
            tail_variable = str(args["tail_variable"])
            relation = str(args["relation"])
            heads = list(dict.fromkeys(str(row[head_variable]) for row in rows if row.get(head_variable)))
            coverage = self.store.relation_coverage([relation])[relation]
            allowed: set[tuple[str, str]] = set()
            if coverage["entity_edge_count"] > 0:
                expanded = self.store.expand_forward(heads, relation)
                allowed.update(
                    (str(edge["source_id"]), str(edge["target_id"]))
                    for edge in expanded.binding_rows
                )
            if relation in {"type.object.name", "common.topic.alias"} or coverage["literal_edge_count"] > 0:
                literals = self.store.literal_values(heads, [relation])
                allowed.update(
                    (str(value["source_id"]), str(value.get("value_text", "")))
                    for value in literals.binding_rows
                )
            return [
                row for row in rows if (str(row.get(head_variable, "")), str(row.get(tail_variable, ""))) in allowed
            ]
        if tool == "filter_by_entity":
            source_variable = str(args["source_variable"])
            target_variable = str(args.get("target_variable", ""))
            target = str(args["target_value"])
            sources = list(dict.fromkeys(str(row[source_variable]) for row in rows if row.get(source_variable)))
            result = self.store.filter_by_entity(
                sources, call.relation_path, [target], call.directions or None
            )
            proof_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for binding in result.binding_rows:
                proof_by_source[str(binding["root_id"])].extend(binding.get("edges", []))
            output: list[dict[str, Any]] = []
            for row in rows:
                source = str(row.get(source_variable, ""))
                if source not in proof_by_source:
                    continue
                child = self._copy_binding(row)
                if target_variable:
                    child[target_variable] = target
                child["_proof"].extend(proof_by_source[source])
                output.append(child)
            return output
        if tool == "expand_literal":
            source_variable = str(args["source_variable"])
            target_variable = str(args["target_variable"])
            sources = list(dict.fromkeys(str(row[source_variable]) for row in rows if row.get(source_variable)))
            operator = call.operator
            value = call.value or str(args.get("literal_value", ""))
            if value and not operator:
                operator = "="
            if operator:
                result = self.store.filter_by_literal(
                    sources,
                    call.relation_path,
                    operator,
                    value,
                    call.value_type,
                    allow_missing=bool(args.get("allow_missing", False)),
                    exact=bool(args.get("literal_exact", False)),
                    language=str(args.get("literal_language", "")),
                )
            else:
                result = self.store.literal_values(sources, call.relation_path)
            by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for attribute in result.binding_rows:
                by_source[str(attribute["source_id"])].append(attribute)
            output: list[dict[str, Any]] = []
            for row in rows:
                source = str(row.get(source_variable, ""))
                attributes = by_source.get(source, [])
                if not attributes and bool(args.get("allow_missing", False)) and source in result.output_ids:
                    output.append(self._copy_binding(row))
                    continue
                for attribute in attributes:
                    child = self._copy_binding(row)
                    child[target_variable] = str(attribute.get("value_text") or attribute.get("value_norm") or "")
                    annotated_attribute = {**attribute, "variable": target_variable}
                    child["_attributes"].append(annotated_attribute)
                    child["_attribute_values"][target_variable] = annotated_attribute
                    output.append(child)
            return output
        if tool == "filter_by_type":
            variable = str(args["variable"])
            values = list(dict.fromkeys(str(row[variable]) for row in rows if row.get(variable)))
            result = self.store.filter_by_type(
                values, str(args["type_id"]), include_subtypes=bool(args.get("include_subtypes", True))
            )
            allowed = set(result.output_ids)
            return [row for row in rows if str(row.get(variable, "")) in allowed]
        if tool == "filter_by_time":
            variable = str(args["source_variable"])
            values = list(dict.fromkeys(str(row[variable]) for row in rows if row.get(variable)))
            result = self.store.filter_by_time(
                values,
                call.relation_path,
                call.operator,
                call.value,
                allow_missing=bool(args.get("allow_missing", False)),
            )
            allowed = set(result.output_ids)
            return [row for row in rows if str(row.get(variable, "")) in allowed]
        if tool == "filter_by_time_variable":
            source_variable = str(args["source_variable"])
            reference_variable = str(args["reference_variable"])
            sources = list(
                dict.fromkeys(
                    str(row[source_variable])
                    for row in rows
                    if row.get(source_variable)
                )
            )
            values = self.store.literal_values(sources, call.relation_path)
            by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for attribute in values.binding_rows:
                by_source[str(attribute["source_id"])].append(attribute)
            output: list[dict[str, Any]] = []
            for row in rows:
                source = str(row.get(source_variable, ""))
                reference = str(row.get(reference_variable, ""))
                attributes = by_source.get(source, [])
                if not attributes and bool(args.get("allow_missing", False)):
                    output.append(self._copy_binding(row))
                    continue
                matched = [
                    attribute
                    for attribute in attributes
                    if self.store._compare(
                        attribute,
                        call.operator,
                        reference,
                        call.value_type or "datetime",
                    )
                ]
                if not matched:
                    continue
                child = self._copy_binding(row)
                child["_attributes"].extend(matched)
                output.append(child)
            return output
        if tool == "compare":
            left = str(args["left_variable"])
            right = str(args["right_variable"])
            operator = call.operator

            def matches(row: dict[str, Any]) -> bool:
                left_value = self._rank_value(row.get(left))[1]
                right_value = self._rank_value(row.get(right))[1]
                return {
                    "=": left_value == right_value,
                    "!=": left_value != right_value,
                    "<": left_value < right_value,
                    "<=": left_value <= right_value,
                    ">": left_value > right_value,
                    ">=": left_value >= right_value,
                }[operator]

            return [row for row in rows if matches(row)]
        if tool == "filter_not_equal":
            variable = str(args["variable"])
            value = str(args["value"])
            return [row for row in rows if str(row.get(variable, "")) != value]
        if tool == "filter_not_equal_variable":
            left = str(args["left_variable"])
            right = str(args["right_variable"])
            return [row for row in rows if str(row.get(left, "")) != str(row.get(right, ""))]
        if tool == "filter_in":
            variable = str(args["variable"])
            allowed = {str(value) for value in args.get("values", [])}
            return [row for row in rows if str(row.get(variable, "")) in allowed]
        if tool == "group_count_filter":
            group_variables = [str(value) for value in args.get("group_variables", [])]
            count_variable = str(args["count_variable"])
            distinct = bool(args.get("distinct", False))
            threshold = int(call.value)
            grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                if all(row.get(variable) is not None for variable in group_variables):
                    grouped[tuple(str(row[variable]) for variable in group_variables)].append(row)

            def matches(count: int) -> bool:
                return {
                    "=": count == threshold,
                    "<": count < threshold,
                    "<=": count <= threshold,
                    ">": count > threshold,
                    ">=": count >= threshold,
                }[call.operator]

            output: list[dict[str, Any]] = []
            for group_rows in grouped.values():
                values = [
                    str(row[count_variable])
                    for row in group_rows
                    if row.get(count_variable) is not None
                ]
                count = len(set(values)) if distinct else len(values)
                if not matches(count):
                    continue
                for row in group_rows:
                    child = self._copy_binding(row)
                    child["_attributes"].append(
                        {
                            "operator": "group_count",
                            "count_variable": count_variable,
                            "count": count,
                        }
                    )
                    output.append(child)
            return output
        if tool in {"argmax", "argmin"}:
            variable = str(args["value_variable"])
            order_cast = str(args.get("order_cast", ""))
            ordered = sorted(
                rows,
                key=lambda row: self._rank_row(
                    row, variable, order_cast, call.value_type
                ),
                reverse=tool == "argmax",
            )
            offset = max(0, int(args.get("offset", 0)))
            limit = max(1, int(args.get("limit", 1)))
            if bool(args.get("all_ties", False)) and ordered:
                best = self._rank_row(
                    ordered[0], variable, order_cast, call.value_type
                )
                return [
                    row
                    for row in ordered
                    if self._rank_row(row, variable, order_cast, call.value_type)
                    == best
                ]
            return ordered[offset : offset + limit]
        if tool == "project":
            variables = [str(value) for value in args["answer_variables"]]
            projected = [row for row in rows if all(row.get(variable) is not None for variable in variables)]
            if bool(args.get("distinct", True)):
                projected = self._distinct(projected, variables)
            output = []
            for row in projected:
                child = self._copy_binding(row)
                child["_answers"] = [str(child[variable]) for variable in variables]
                output.append(child)
            return output
        if tool == "count":
            answer_tuples = {
                tuple(str(value) for value in row.get("_answers", []))
                for row in rows
            }
            return [{"_answers": [str(len(answer_tuples))], "_proof": [], "_attributes": []}]
        if tool == "union":
            combined = [row for slot_rows in inputs for row in slot_rows]
            seen: set[tuple[str, ...]] = set()
            output: list[dict[str, Any]] = []
            for row in combined:
                key = tuple(str(value) for value in row.get("_answers", []))
                if key not in seen:
                    seen.add(key)
                    output.append(row)
            return output
        if tool == "join":
            combined = [self._copy_binding(row) for row in inputs[0]] if inputs else []
            for right_rows in inputs[1:]:
                joined: list[dict[str, Any]] = []
                for left in combined:
                    for right in right_rows:
                        shared = {
                            key
                            for key in left.keys() & right.keys()
                            if not key.startswith("_")
                        }
                        if any(str(left[key]) != str(right[key]) for key in shared):
                            continue
                        child = self._copy_binding(left)
                        child.update({key: value for key, value in right.items() if not key.startswith("_")})
                        child["_proof"].extend(right.get("_proof", []))
                        child["_attributes"].extend(right.get("_attributes", []))
                        joined.append(child)
                combined = joined
                if not combined:
                    break
            return combined
        raise ValueError(f"unsupported tool call: {tool}")

    def execute(self, plan: ToolPlan) -> ExecutionResult:
        started = time.perf_counter()
        deadline = time.monotonic() + self.timeout_ms / 1000.0
        slots: dict[str, list[dict[str, Any]]] = {}
        trace: list[ExecutionTraceStep] = []
        status = "success"
        error = ""
        plan, optimization_trace = self._optimize_anchor_order(plan)
        if optimization_trace is not None:
            trace.append(optimization_trace)
        producer_by_output = {call.output: call for call in plan.calls}
        recoverable_union_outputs: set[str] = set()

        def collect_union_ancestors(output: str) -> None:
            if output in recoverable_union_outputs:
                return
            recoverable_union_outputs.add(output)
            producer = producer_by_output.get(output)
            if producer is not None:
                for parent in producer.inputs:
                    collect_union_ancestors(parent)

        for union_call in (call for call in plan.calls if call.tool == "union"):
            for union_input in union_call.inputs:
                collect_union_ancestors(union_input)
        self.store.connection.set_progress_handler(
            lambda: 1 if time.monotonic() >= deadline else 0, 10_000
        )
        try:
            for call in plan.calls:
                call_started = time.perf_counter()
                input_count = sum(len(slots.get(name, [])) for name in call.inputs)
                call_status = "success"
                call_error = ""
                try:
                    rows = self._run_call(call, slots)
                except KeyError as exc:
                    if call.output not in recoverable_union_outputs:
                        raise
                    rows = []
                    call_status = "db_missing_branch"
                    call_error = str(exc)
                slots[call.output] = rows
                trace.append(
                    ExecutionTraceStep(
                        call_id=call.call_id,
                        tool=call.tool,
                        input_count=input_count,
                        output_count=len(rows),
                        elapsed_ms=(time.perf_counter() - call_started) * 1000.0,
                        status=call_status,
                        samples=tuple(
                            {key: value for key, value in row.items() if not key.startswith("_")}
                            for row in rows[:3]
                        ),
                        error=call_error,
                    )
                )
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"plan exceeded {self.timeout_ms} ms")
            final_rows = slots[plan.calls[-1].output] if plan.calls else []
        except (TimeoutError, sqlite3.OperationalError) as exc:
            if isinstance(exc, TimeoutError) or "interrupted" in str(exc).casefold():
                status = "execution_timeout"
            else:
                status = "execution_error"
            error = f"{type(exc).__name__}: {exc}"
            final_rows = []
        except KeyError as exc:
            status = "db_missing"
            error = str(exc)
            final_rows = []
        except Exception as exc:
            status = "execution_error"
            error = f"{type(exc).__name__}: {exc}"
            final_rows = []
        finally:
            self.store.connection.set_progress_handler(None, 0)

        answers = list(
            dict.fromkeys(
                str(answer)
                for row in final_rows
                for answer in row.get("_answers", [])
                if str(answer)
            )
        )
        if status == "success" and not answers:
            status = "execution_empty"
        labels = self.store.labels(answers)
        proof_bundles: list[ProofBundle] = []
        seen_answers: set[str] = set()
        for row in final_rows:
            for answer in row.get("_answers", []):
                answer = str(answer)
                if answer in seen_answers:
                    continue
                seen_answers.add(answer)
                proof_bundles.append(
                    ProofBundle(
                        answer=answer,
                        edges=tuple(row.get("_proof", [])),
                        attributes=tuple(row.get("_attributes", [])),
                    )
                )
        return ExecutionResult(
            sample_id=plan.sample_id,
            status=status,
            answers=answers,
            answer_labels=[labels.get(answer, answer) for answer in answers],
            bindings=[
                {key: value for key, value in row.items() if not key.startswith("_")}
                for row in final_rows
            ],
            proof_bundles=proof_bundles,
            trace=trace,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            error=error,
        )
