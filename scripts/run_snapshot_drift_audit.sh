#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-/home/ubuntu/research/hdd01/freebase/agent_harness}"
MANIFEST="${MANIFEST:-${PROJECT_ROOT}/configs/datasets.yaml}"
ENDPOINT="${ENDPOINT:-https://qlever.dev/api/freebase}"
REUSE_AUDIT_ROOT="${REUSE_AUDIT_ROOT:-}"

cd "${PROJECT_ROOT}"

executions=(
  cwq_train_execution.jsonl
  cwq_dev_execution.jsonl
  cwq_test_execution.jsonl
  webqsp_train_execution.jsonl
  webqsp_test_execution.jsonl
  grailqa_train_execution.jsonl
  grailqa_dev_execution.jsonl
)

args=()
for execution in "${executions[@]}"; do
  path="${ARTIFACT_ROOT}/executions/${execution}"
  if [[ ! -f "${path}" ]]; then
    echo "Missing full execution: ${path}" >&2
    echo "Run scripts/run_full_formal_evaluation.sh first." >&2
    exit 2
  fi
  args+=(--execution "${path}")
done

reuse_args=()
if [[ -n "${REUSE_AUDIT_ROOT}" ]]; then
  previous_audit="${REUSE_AUDIT_ROOT}/executions/snapshot_drift_audit.jsonl"
  if [[ ! -f "${previous_audit}" ]]; then
    echo "Missing reusable snapshot audit: ${previous_audit}" >&2
    exit 2
  fi
  reuse_args+=(--reuse-success-from "${previous_audit}")
fi

kgqa-harness audit-snapshot-drift \
  --manifest "${MANIFEST}" \
  "${args[@]}" \
  --endpoint "${ENDPOINT}" \
  --output "${ARTIFACT_ROOT}/executions/snapshot_drift_audit.jsonl" \
  --report "${ARTIFACT_ROOT}/reports/snapshot_drift_audit.json" \
  "${reuse_args[@]}" \
  --resume \
  --progress-every 10
