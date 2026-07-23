#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ubuntu/research/hdd01/freebase/agent_harness"
RUN_ROOT="${RUN_ROOT:-${ROOT}/runs/formal_20260719}"
STAGING="${ROOT}/staging"
TRUTH_DB="${ROOT}/truth/freebase_truth.sqlite"
RUNTIME_DB="${ROOT}/runtime/runtime_index.sqlite"

args=(
  kgqa-harness sync-qlever-snapshot
  --audit "${RUN_ROOT}/executions/snapshot_drift_audit.jsonl"
  --truth-db "${TRUTH_DB}"
  --runtime-db "${RUNTIME_DB}"
  --staging-dir "${STAGING}"
  --progress-every "${PROGRESS_EVERY:-10}"
  --max-proof-rows "${MAX_PROOF_ROWS:-20000}"
)

for execution in "${RUN_ROOT}"/executions/*_execution.jsonl; do
  args+=(--execution "${execution}")
done

if [[ -n "${LIMIT:-}" ]]; then
  args+=(--limit "${LIMIT}")
fi
if [[ -n "${REUSE_FETCHED:-}" ]]; then
  args+=(--reuse-fetched "${REUSE_FETCHED}")
fi
if [[ "${APPLY:-0}" == "1" ]]; then
  args+=(--apply)
fi

"${args[@]}"
