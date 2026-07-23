#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DB="${RUNTIME_DB:-/home/ubuntu/research/hdd01/freebase/agent_harness/runtime/runtime_index.sqlite}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-/home/ubuntu/research/hdd01/freebase/agent_harness}"
TIMEOUT_MS="${TIMEOUT_MS:-120000}"
PROGRESS_EVERY="${PROGRESS_EVERY:-100}"
REUSE_SUCCESS_ROOT="${REUSE_SUCCESS_ROOT:-}"
REUSE_SUCCESS_ROOTS="${REUSE_SUCCESS_ROOTS:-${REUSE_SUCCESS_ROOT}}"
REUSE_INVALIDATION_FILES="${REUSE_INVALIDATION_FILES:-}"

mkdir -p "${ARTIFACT_ROOT}/executions" "${ARTIFACT_ROOT}/reports"

for plan in \
  cwq_train cwq_dev cwq_test webqsp_train webqsp_test grailqa_train grailqa_dev; do
  plan_path="${ARTIFACT_ROOT}/plans/${plan}.jsonl"
  if [[ ! -f "${plan_path}" ]]; then
    echo "Missing plan file: ${plan_path}" >&2
    echo "Run scripts/run_full_formal_compile.sh first." >&2
    exit 2
  fi
  if find src/kgqa_agent_harness/compiler \
      src/kgqa_agent_harness/models.py \
      src/kgqa_agent_harness/datasets \
      src/kgqa_agent_harness/literal_types.py \
      -type f -name '*.py' -newer "${plan_path}" -print -quit | grep -q .; then
    echo "Stale plan file: ${plan_path}" >&2
    echo "Compiler/model sources are newer; run scripts/run_full_formal_compile.sh first." >&2
    exit 2
  fi
done

echo "[suite] auditing topic entities and relations"
kgqa-harness audit-dataset-coverage \
  --runtime-db "${RUNTIME_DB}" \
  --manifest configs/datasets.yaml \
  --output "${ARTIFACT_ROOT}/reports/dataset_db_coverage.json"

SPLITS=(
  cwq_train
  cwq_dev
  cwq_test
  webqsp_train
  webqsp_test
  grailqa_train
  grailqa_dev
)

SUMMARY_ARGS=()
for split in "${SPLITS[@]}"; do
  plans="${ARTIFACT_ROOT}/plans/${split}.jsonl"
  execution="${ARTIFACT_ROOT}/executions/${split}_execution.jsonl"
  report="${ARTIFACT_ROOT}/reports/${split}_execution.json"
  reuse_args=()
  if [[ -n "${REUSE_SUCCESS_ROOTS}" ]]; then
    IFS=':' read -r -a reuse_success_roots <<<"${REUSE_SUCCESS_ROOTS}"
    for reuse_success_root in "${reuse_success_roots[@]}"; do
      previous_execution="${reuse_success_root}/executions/${split}_execution.jsonl"
      if [[ ! -f "${previous_execution}" ]]; then
        echo "Missing reusable execution: ${previous_execution}" >&2
        exit 2
      fi
      reuse_args+=(--reuse-success-from "${previous_execution}")
    done
  fi
  if [[ -n "${REUSE_INVALIDATION_FILES}" ]]; then
    IFS=':' read -r -a invalidation_files <<<"${REUSE_INVALIDATION_FILES}"
    for invalidation_file in "${invalidation_files[@]}"; do
      if [[ ! -f "${invalidation_file}" ]]; then
        echo "Missing reuse invalidation file: ${invalidation_file}" >&2
        exit 2
      fi
      reuse_args+=(--invalidate-relations-from "${invalidation_file}")
    done
  fi
  echo "[suite] executing ${split}"
  kgqa-harness execute-formal \
    --runtime-db "${RUNTIME_DB}" \
    --plans "${plans}" \
    --output "${execution}" \
    --report "${report}" \
    --timeout-ms "${TIMEOUT_MS}" \
    --progress-every "${PROGRESS_EVERY}" \
    "${reuse_args[@]}" \
    --resume
  SUMMARY_ARGS+=(--execution "${execution}")
done

kgqa-harness summarize-formal \
  "${SUMMARY_ARGS[@]}" \
  --output "${ARTIFACT_ROOT}/reports/formal_execution_summary.json"
