from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
import unicodedata
from typing import Iterable, Iterator, Sequence, TypeVar

LOGGER = logging.getLogger(__name__)

FREEBASE_NS = "http://rdf.freebase.com/ns/"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"

T = TypeVar("T")


def strip_freebase_ns(value: str | None) -> str | None:
    if value and value.startswith(FREEBASE_NS):
        return value[len(FREEBASE_NS) :]
    return None


def is_mid_or_gid(value: str | None) -> bool:
    return bool(value and (value.startswith("m.") or value.startswith("g.")))


def normalize_text(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"[_./]+", " ", text)
    return " ".join(text.split())


def normalize_datatype(value: str | None) -> str:
    datatype = str(value or "").strip()
    if datatype.startswith(XSD_NS):
        return f"xsd:{datatype[len(XSD_NS):]}"
    return datatype


def chunked(values: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def configure_build_connection(
    connection: sqlite3.Connection,
    *,
    cache_mib: int,
    temp_dir: Path,
) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SQLITE_TMPDIR"] = str(temp_dir)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA locking_mode=EXCLUSIVE")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute(f"PRAGMA cache_size={-max(cache_mib, 1) * 1024}")
    connection.execute("PRAGMA foreign_keys=OFF")


def open_readonly(path: Path, *, immutable: bool = True) -> sqlite3.Connection:
    query = "mode=ro"
    if immutable:
        query += "&immutable=1"
    connection = sqlite3.connect(f"file:{path}?{query}", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def table_exists(connection: sqlite3.Connection, table: str, schema: str = "main") -> bool:
    row = connection.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE type='table' AND name=? LIMIT 1",
        (table,),
    ).fetchone()
    return row is not None


def set_key_value(connection: sqlite3.Connection, table: str, key: str, value: object) -> None:
    connection.execute(
        f"INSERT INTO {table}(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )


def get_key_value(connection: sqlite3.Connection, table: str, key: str) -> str | None:
    row = connection.execute(f"SELECT value FROM {table} WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


def source_signature(rows: Iterable[tuple[str, int, int, int]]) -> str:
    digest = hashlib.sha256()
    for path, size, row_count, mtime_ns in rows:
        digest.update(f"{path}\0{size}\0{row_count}\0{mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


def atomic_publish(partial_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing database: {output_path}")
    try:
        os.replace(partial_path, output_path)
    except OSError:
        # Staging and output are expected to share a filesystem. Keep a safe fallback
        # for custom paths while still refusing to overwrite the destination.
        shutil.move(str(partial_path), str(output_path))


def database_size(path: Path) -> int:
    total = path.stat().st_size if path.exists() else 0
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{path}{suffix}")
        if sidecar.exists():
            total += sidecar.stat().st_size
    return total


def human_bytes(value: float) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        if amount < 1024.0 or unit == units[-1]:
            return f"{amount:.1f}{unit}"
        amount /= 1024.0
    return f"{amount:.1f}TiB"


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "unknown"
    seconds_i = int(seconds)
    hours, remainder = divmod(seconds_i, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


class ProgressReporter:
    def __init__(self, stage: str, total: int, *, initial: int = 0) -> None:
        self.stage = stage
        self.total = max(total, 0)
        self.initial = max(initial, 0)
        self.started = time.monotonic()

    def log(self, completed: int, *, detail: str = "") -> None:
        elapsed = max(time.monotonic() - self.started, 1e-9)
        newly_completed = max(completed - self.initial, 0)
        rate = newly_completed / elapsed
        remaining = max(self.total - completed, 0)
        eta = remaining / rate if rate > 0 else None
        percent = (100.0 * completed / self.total) if self.total else 100.0
        LOGGER.info(
            "[%s] %d/%d (%.1f%%) rate=%.1f/s elapsed=%s eta=%s%s",
            self.stage,
            completed,
            self.total,
            percent,
            rate,
            format_duration(elapsed),
            format_duration(eta),
            f" {detail}" if detail else "",
        )


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
