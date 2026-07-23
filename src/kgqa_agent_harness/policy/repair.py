from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

from ..agent.models import RelationOption
from ..store import CompactFreebaseStore
from .builder import (
    _decision_stage,
    _export_jsonl,
    _normalize_option,
    _schema_literal_options_for_type,
    _schema_options_for_source_types,
)
from .models import AgentStateSignature, JointAction, PolicyOptionRepairOptions


LOGGER = logging.getLogger(__name__)
_GLOBAL_LITERAL_TOOLS = {"seed_literal", "argmax_by_type", "argmin_by_type"}


def _load_options(
    connection: sqlite3.Connection, step_pk: int
) -> tuple[RelationOption, ...]:
    rows = connection.execute(
        "SELECT ro.option_json,so.provenance,so.source_count,so.source_coverage,"
        "so.edge_count FROM state_option so JOIN relation_option ro "
        "ON ro.option_pk=so.option_pk WHERE so.step_pk=? ORDER BY ro.option_id",
        (step_pk,),
    ).fetchall()
    result: list[RelationOption] = []
    for row in rows:
        value = json.loads(str(row["option_json"]))
        value.update(
            {
                "provenance": str(row["provenance"]),
                "source_count": int(row["source_count"]),
                "source_coverage": float(row["source_coverage"]),
                "edge_count": int(row["edge_count"]),
            }
        )
        result.append(RelationOption.from_dict(value))
    return tuple(result)


def _repair_candidates(
    store: CompactFreebaseStore,
    state: AgentStateSignature,
    action: JointAction,
) -> tuple[RelationOption, ...]:
    if action.tool in _GLOBAL_LITERAL_TOOLS:
        if not action.target_type:
            return ()
        return _schema_literal_options_for_type(store, action.target_type)
    include_empirical = len(state.source_types) <= 4
    options = _schema_options_for_source_types(
        store,
        state.source_types,
        include_empirical_supertypes=include_empirical,
    )
    if include_empirical:
        options = tuple(
            option
            for option in options
            if option.source_type not in {"common.topic", "type.type"}
            or option.source_type in state.source_types
        )
    return tuple(
        replace(
            option,
            provenance="schema_optional_option",
            source_count=0,
            source_coverage=0.0,
            edge_count=0,
        )
        for option in options
    )


def _insert_option(
    connection: sqlite3.Connection,
    step_pk: int,
    option: RelationOption,
) -> bool:
    normalized = _normalize_option(option)
    connection.execute(
        "INSERT OR IGNORE INTO relation_option(option_id,relation_path,directions,"
        "output_kind,value_type,option_json) VALUES (?,?,?,?,?,?)",
        (
            normalized.option_id,
            json.dumps(normalized.relation_path, separators=(",", ":")),
            json.dumps(normalized.directions, separators=(",", ":")),
            normalized.output_kind,
            normalized.value_type,
            json.dumps(
                normalized.to_dict(),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        ),
    )
    option_pk = int(
        connection.execute(
            "SELECT option_pk FROM relation_option WHERE option_id=?",
            (normalized.option_id,),
        ).fetchone()[0]
    )
    cursor = connection.execute(
        "INSERT OR IGNORE INTO state_option(step_pk,option_pk,provenance,source_count,"
        "source_coverage,edge_count,is_gold) VALUES (?,?,?,?,?,?,0)",
        (
            step_pk,
            option_pk,
            option.provenance,
            option.source_count,
            option.source_coverage,
            option.edge_count,
        ),
    )
    return cursor.rowcount > 0


def _matching_option(
    options: tuple[RelationOption, ...], action: JointAction
) -> RelationOption | None:
    return next(
        (
            option
            for option in options
            if option.relation_path == action.relation_path
            and option.directions == action.directions
        ),
        None,
    )


def _updated_state(
    store: CompactFreebaseStore,
    state: AgentStateSignature,
    options: tuple[RelationOption, ...],
) -> AgentStateSignature:
    source_types = tuple(
        sorted(
            set(state.source_types)
            | {option.source_type for option in options if option.source_type}
        )
    )
    prefixes = tuple(
        sorted(
            {
                relation.split(".", 1)[0]
                for option in options
                for relation in option.relation_path
            }
        )
    )
    return replace(
        state,
        source_types=source_types,
        observed_relation_prefixes=prefixes,
        decision_stage=_decision_stage(
            store,
            relation_decision=True,
            options=options,
            source_types=source_types,
        ),
    )


def _refresh_report(
    connection: sqlite3.Connection,
    report_path: Path,
    repair_summary: dict[str, Any],
) -> dict[str, Any]:
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {}
    )
    counts = dict(report.get("counts") or {})
    for key in tuple(counts):
        if key.startswith("gold_option_"):
            counts.pop(key)
    for row in connection.execute(
        "SELECT gold_option_provenance,COUNT(*) count FROM step_episode "
        "GROUP BY gold_option_provenance"
    ):
        counts[f"gold_option_{row['gold_option_provenance']}"] = int(row["count"])
    counts["steps"] = int(
        connection.execute("SELECT COUNT(*) FROM step_episode").fetchone()[0]
    )
    counts["state_options"] = int(
        connection.execute("SELECT COUNT(*) FROM state_option").fetchone()[0]
    )
    counts["relation_options"] = int(
        connection.execute("SELECT COUNT(*) FROM relation_option").fetchone()[0]
    )
    report["counts"] = dict(sorted(counts.items()))
    report["option_repair"] = repair_summary
    partial = report_path.with_name(report_path.name + ".partial")
    partial.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    partial.replace(report_path)
    return report


def repair_policy_memory_options(
    options: PolicyOptionRepairOptions,
) -> dict[str, Any]:
    policy_db = Path(options.policy_memory).expanduser().resolve()
    runtime_db = Path(options.runtime_db).expanduser().resolve()
    if not policy_db.is_file():
        raise FileNotFoundError(policy_db)
    if not runtime_db.is_file():
        raise FileNotFoundError(runtime_db)
    mode = "rw" if options.apply else "ro"
    immutable = "" if options.apply else "&immutable=1"
    connection = sqlite3.connect(
        f"file:{policy_db}?mode={mode}{immutable}", uri=True
    )
    connection.row_factory = sqlite3.Row
    metadata = {
        str(row["key"]): str(row["value"])
        for row in connection.execute("SELECT key,value FROM metadata")
    }
    if Path(metadata.get("runtime_db", "")).expanduser().resolve() != runtime_db:
        connection.close()
        raise ValueError("policy memory and repair runtime database do not match")

    missing = connection.execute(
        "SELECT step_pk,state_json,action_json FROM step_episode "
        "WHERE gold_option_provenance='missing_option' ORDER BY step_pk"
    ).fetchall()
    started = time.perf_counter()
    repaired = 0
    unresolved = 0
    options_added = 0
    if options.apply:
        connection.execute("BEGIN IMMEDIATE")
    try:
        with CompactFreebaseStore(runtime_db) as store:
            for index, row in enumerate(missing, start=1):
                step_pk = int(row["step_pk"])
                state = AgentStateSignature.from_dict(
                    json.loads(str(row["state_json"]))
                )
                action = JointAction.from_dict(json.loads(str(row["action_json"])))
                generated = _repair_candidates(store, state, action)
                if options.apply:
                    for candidate in generated:
                        options_added += int(
                            _insert_option(connection, step_pk, candidate)
                        )
                    effective = _load_options(connection, step_pk)
                else:
                    existing = _load_options(connection, step_pk)
                    by_id = {option.option_id: option for option in existing}
                    for candidate in generated:
                        if candidate.option_id not in by_id:
                            options_added += 1
                            by_id[candidate.option_id] = candidate
                    effective = tuple(by_id.values())
                matched = _matching_option(effective, action)
                if matched is None:
                    unresolved += 1
                else:
                    repaired += 1
                    if options.apply:
                        normalized = _normalize_option(matched)
                        connection.execute(
                            "UPDATE state_option SET is_gold=CASE WHEN option_pk=("
                            "SELECT option_pk FROM relation_option WHERE option_id=?"
                            ") THEN 1 ELSE 0 END WHERE step_pk=?",
                            (normalized.option_id, step_pk),
                        )
                        new_state = _updated_state(store, state, effective)
                        connection.execute(
                            "UPDATE step_episode SET state_id=?,state_json=?,"
                            "decision_stage=?,observed_option_count=?,"
                            "gold_option_provenance=? WHERE step_pk=?",
                            (
                                new_state.state_id,
                                json.dumps(
                                    new_state.to_dict(),
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                ),
                                new_state.decision_stage,
                                len(effective),
                                matched.provenance,
                                step_pk,
                            ),
                        )
                        connection.executemany(
                            "INSERT OR IGNORE INTO step_source_type VALUES (?,?)",
                            ((step_pk, value) for value in new_state.source_types),
                        )
                if options.progress_every > 0 and index % options.progress_every == 0:
                    LOGGER.info(
                        "[policy.repair] processed=%d/%d repaired=%d unresolved=%d "
                        "options_added=%d elapsed=%.1fs",
                        index,
                        len(missing),
                        repaired,
                        unresolved,
                        options_added,
                        time.perf_counter() - started,
                    )
        summary: dict[str, Any] = {
            "applied": bool(options.apply),
            "missing_before": len(missing),
            "repaired": repaired,
            "unresolved": unresolved,
            "options_added": options_added,
            "method": "explicit type_parent plus universal instance type co-membership",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        if options.apply:
            summary["remaining_missing"] = int(
                connection.execute(
                    "SELECT COUNT(*) FROM step_episode "
                    "WHERE gold_option_provenance='missing_option'"
                ).fetchone()[0]
            )
            summary["state_option_count"] = int(
                connection.execute("SELECT COUNT(*) FROM state_option").fetchone()[0]
            )
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",
                ("option_repair", json.dumps(summary, sort_keys=True)),
            )
            connection.commit()
            integrity = str(connection.execute("PRAGMA quick_check").fetchone()[0])
            if integrity != "ok":
                raise ValueError(f"repaired policy memory quick_check failed: {integrity}")
            _export_jsonl(
                connection,
                policy_db.parent / "step_episodes.jsonl",
                "step_episode",
            )
            report = _refresh_report(
                connection,
                policy_db.parent / "build_report.json",
                summary,
            )
            summary["report_counts"] = report.get("counts", {})
        return summary
    except Exception:
        if options.apply and connection.in_transaction:
            connection.rollback()
        raise
    finally:
        connection.close()


__all__ = ["repair_policy_memory_options"]
