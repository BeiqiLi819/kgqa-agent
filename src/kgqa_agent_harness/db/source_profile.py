from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import FREEBASE_NS, human_bytes, write_json
from .diagnostics import _extract_formal_ids
from .retention import (
    ALIAS_PREDICATE,
    DROP_EXACT,
    DROP_PREFIXES,
    NAME_PREDICATE,
    SPECIAL_PREDICATES,
    TYPE_PREDICATE,
    classify_predicate,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceProfileOptions:
    parquet_dir: Path
    output: Path
    datasets: Sequence[Path] = ()
    sample_shards: int | None = None
    batch_rows: int = 500_000
    scan_workers: int = 4


def _and(*masks: pa.Array) -> pa.Array:
    result = masks[0]
    for mask in masks[1:]:
        result = pc.and_kleene(result, mask)
    return pc.fill_null(result, False)


def _or(*masks: pa.Array) -> pa.Array:
    result = masks[0]
    for mask in masks[1:]:
        result = pc.or_kleene(result, mask)
    return pc.fill_null(result, False)


def _not(mask: pa.Array) -> pa.Array:
    return pc.fill_null(pc.invert(mask), False)


def _count(mask: pa.Array) -> int:
    value = pc.sum(pc.cast(pc.fill_null(mask, False), pa.int64())).as_py()
    return int(value or 0)


def _add_value_counts(counter: Counter[str], values: pa.Array, mask: pa.Array) -> None:
    selected = pc.filter(values, mask)
    for row in pc.value_counts(selected).to_pylist():
        counter[str(row["values"])] += int(row["counts"])


def _select_shards(files: list[Path], sample_count: int | None) -> list[Path]:
    if sample_count is None or sample_count >= len(files):
        return files
    if sample_count <= 0:
        raise ValueError("sample_shards must be positive")
    if sample_count == 1:
        return [files[0]]
    positions = sorted({round(i * (len(files) - 1) / (sample_count - 1)) for i in range(sample_count)})
    return [files[position] for position in positions]


def profile_freebase_source(options: SourceProfileOptions) -> dict[str, Any]:
    files = sorted(options.parquet_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found under {options.parquet_dir}")
    selected = _select_shards(files, options.sample_shards)
    if options.scan_workers > 0:
        pa.set_cpu_count(options.scan_workers)
    totals: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    relation_counts: dict[str, Counter[str]] = defaultdict(Counter)
    started = time.monotonic()

    for shard_index, path in enumerate(selected, start=1):
        parquet = pq.ParquetFile(path)
        shard_rows = 0
        for batch in parquet.iter_batches(
            batch_size=options.batch_rows,
            columns=("subject", "predicate", "object", "object_type", "object_language"),
            use_threads=options.scan_workers != 1,
        ):
            subjects, predicates, objects, object_types, raw_languages = (
                batch.column(index) for index in range(5)
            )
            languages = pc.fill_null(raw_languages, "")
            subject_fb = pc.starts_with(subjects, pattern=FREEBASE_NS)
            predicate_fb = pc.starts_with(predicates, pattern=FREEBASE_NS)
            object_fb = pc.starts_with(objects, pattern=FREEBASE_NS)
            subject_short = pc.utf8_slice_codeunits(subjects, start=len(FREEBASE_NS))
            predicate_short = pc.utf8_slice_codeunits(predicates, start=len(FREEBASE_NS))
            subject_mid = _and(
                subject_fb,
                _or(pc.starts_with(subject_short, pattern="m."), pc.starts_with(subject_short, pattern="g.")),
            )
            uri = pc.equal(object_types, "uri")
            literal = pc.equal(object_types, "literal")
            object_id = _and(uri, object_fb)
            en_or_empty = _or(pc.equal(languages, ""), pc.equal(languages, "en"))
            special = _and(
                predicate_fb,
                pc.is_in(predicate_short, value_set=pa.array(sorted(SPECIAL_PREDICATES))),
            )
            technical = _or(
                pc.is_in(predicate_short, value_set=pa.array(sorted(DROP_EXACT))),
                *(pc.starts_with(predicate_short, pattern=prefix) for prefix in DROP_PREFIXES),
            )
            unhandled_type = pc.starts_with(predicate_short, pattern="type.")
            semantic_base = _and(
                predicate_fb,
                subject_mid,
                pc.match_substring(predicate_short, pattern="."),
                _not(special),
                _not(technical),
                _not(unhandled_type),
            )
            kept_entity = _and(semantic_base, object_id)
            kept_literal = _and(semantic_base, literal, en_or_empty)
            dropped_non_english = _and(semantic_base, literal, _not(en_or_empty))
            dropped_technical = _and(predicate_fb, subject_mid, technical)
            kept_metadata = _and(
                predicate_fb,
                pc.is_in(
                    predicate_short,
                    value_set=pa.array(sorted({NAME_PREDICATE, ALIAS_PREDICATE, TYPE_PREDICATE})),
                ),
            )
            totals["raw_rows"] += batch.num_rows
            totals["kept_entity_edges"] += _count(kept_entity)
            totals["kept_literal_edges"] += _count(kept_literal)
            totals["kept_core_metadata"] += _count(kept_metadata)
            totals["dropped_non_english_literals"] += _count(dropped_non_english)
            totals["dropped_technical"] += _count(dropped_technical)
            for row in pc.value_counts(languages).to_pylist():
                language_counts[str(row["values"] or "")] += int(row["counts"])
            for category, mask in (
                ("kept_entity", kept_entity),
                ("kept_literal", kept_literal),
                ("drop_non_english", dropped_non_english),
                ("drop_technical", dropped_technical),
            ):
                counts: Counter[str] = Counter()
                _add_value_counts(counts, predicate_short, mask)
                for relation, value in counts.items():
                    relation_counts[relation][category] += value
            shard_rows += batch.num_rows
        LOGGER.info(
            "[source.profile] shard=%d/%d file=%s rows=%d elapsed=%.1fs",
            shard_index,
            len(selected),
            path.name,
            shard_rows,
            time.monotonic() - started,
        )

    formal_rows: list[dict[str, Any]] = []
    blocked_formal: set[str] = set()
    for dataset_path in options.datasets:
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        _, relations = _extract_formal_ids(data)
        blocked = sorted(
            relation
            for relation in relations
            if not classify_predicate(relation).keep
            # S-expression class constants are intentionally captured by the
            # broad formal-token extractor. They are served by type_schema and
            # entity_type rather than traversed as semantic relations.
            and not relation.startswith("type.")
        )
        blocked_formal.update(blocked)
        formal_rows.append(
            {
                "dataset": str(dataset_path.resolve()),
                "relation_count": len(relations),
                "blocked_relations": blocked,
            }
        )

    scanned_rows = totals["raw_rows"]
    source_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in files)
    scale = source_rows / scanned_rows if scanned_rows else 0.0
    relation_rows = [
        {"relation": relation, **dict(counts), "decision": classify_predicate(relation).reason}
        for relation, counts in relation_counts.items()
    ]
    relation_rows.sort(
        key=lambda row: -(int(row.get("kept_entity", 0)) + int(row.get("kept_literal", 0)) + int(row.get("drop_technical", 0)))
    )
    kept_edges = totals["kept_entity_edges"] + totals["kept_literal_edges"]
    report = {
        "source": {
            "parquet_dir": str(options.parquet_dir.resolve()),
            "source_files": len(files),
            "profiled_files": len(selected),
            "source_rows": source_rows,
            "profiled_rows": scanned_rows,
            "source_compressed_bytes": sum(path.stat().st_size for path in files),
            "source_compressed_human": human_bytes(sum(path.stat().st_size for path in files)),
            "sample_scale": scale,
        },
        "totals": dict(totals),
        "estimated_full": {
            key: round(value * scale) for key, value in totals.items() if key != "raw_rows"
        },
        "retention": {
            "kept_edge_ratio": kept_edges / scanned_rows if scanned_rows else 0.0,
            "dropped_exact": sorted(DROP_EXACT),
            "dropped_prefixes": list(DROP_PREFIXES),
            "literal_languages": ["", "en"],
            "blocked_formal_relations": sorted(blocked_formal),
        },
        "languages": dict(language_counts.most_common()),
        "formal_query_audit": formal_rows,
        "relations": relation_rows,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(options.output, report)
    LOGGER.info(
        "Source profile complete output=%s kept_edge_ratio=%.3f blocked_formal=%d",
        options.output,
        report["retention"]["kept_edge_ratio"],
        len(blocked_formal),
    )
    return report
