#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-/home/ubuntu/research/hdd01/freebase/agent_harness}"
MANIFEST="${MANIFEST:-${PROJECT_ROOT}/configs/datasets.yaml}"
PROGRESS_EVERY="${PROGRESS_EVERY:-500}"

mkdir -p "${ARTIFACT_ROOT}/plans" "${ARTIFACT_ROOT}/reports"
cd "${PROJECT_ROOT}"

SPECS=(
  "cwq train"
  "cwq dev"
  "cwq test"
  "webqsp train"
  "webqsp test"
  "grailqa train"
  "grailqa dev"
)

for spec in "${SPECS[@]}"; do
  read -r dataset split <<<"${spec}"
  output="${ARTIFACT_ROOT}/plans/${dataset}_${split}.jsonl"
  echo "[compile-suite] dataset=${dataset} split=${split} output=${output}"
  kgqa-harness compile-formal \
    --manifest "${MANIFEST}" \
    --dataset "${dataset}" \
    --split "${split}" \
    --output "${output}" \
    --progress-every "${PROGRESS_EVERY}"
done

python - "${PROJECT_ROOT}" "${ARTIFACT_ROOT}" <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

project = Path(sys.argv[1])
artifact_root = Path(sys.argv[2])
sources = sorted((project / "src" / "kgqa_agent_harness" / "compiler").glob("*.py"))
sources.extend(sorted((project / "src" / "kgqa_agent_harness" / "datasets").glob("*.py")))
sources.extend(
    [
        project / "src" / "kgqa_agent_harness" / "models.py",
        project / "src" / "kgqa_agent_harness" / "executor.py",
        project / "src" / "kgqa_agent_harness" / "literal_types.py",
    ]
)
digest = hashlib.sha256()
for path in sources:
    digest.update(str(path.relative_to(project)).encode("utf-8"))
    digest.update(path.read_bytes())
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "source_sha256": digest.hexdigest(),
    "sources": [str(path.relative_to(project)) for path in sources],
    "plans": {
        path.name: {
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in sorted((artifact_root / "plans").glob("*.jsonl"))
    },
}
(artifact_root / "reports" / "formal_compile_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(manifest, ensure_ascii=False, indent=2))
PY
