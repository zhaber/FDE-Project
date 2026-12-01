#!/usr/bin/env bash
set -euo pipefail

# Unified ADK CLI deployment script for Voyager Concierge.
# Supports deploying to Google Cloud Run or Vertex AI Agent Engine with Cloud Trace enabled
# and privacy-safe span capture defaults (ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
AGENT_DIR="${REPO_ROOT}/voyager_concierge"

usage() {
  cat <<'EOF'
Usage: scripts/deploy.sh <cloud_run|agent_engine> [options]

Subcommands:
  cloud_run      Deploy Voyager Concierge to Google Cloud Run via `adk deploy cloud_run`.
  agent_engine   Deploy Voyager Concierge to Vertex AI Agent Engine via `adk deploy agent_engine`.

Required Environment Variables:
  GCP_PROJECT_ID     Google Cloud project ID (required for both targets).
  GCP_REGION         Google Cloud region, e.g. us-central1 (required for both targets).

Optional Environment Variables:
  SERVICE_NAME                         Cloud Run service name (default: voyager-concierge)
  APP_NAME                             ADK app name (default: voyager_concierge)
  DISPLAY_NAME                         Agent Engine display name (default: Voyager Concierge)
  PORT                                 Container port for Cloud Run (default: 8080)
  PYTHON_VERSION                       Container Python version (default: 3.12)
  RUNTIME_SERVICE_ACCOUNT              Least-privilege GCP runtime service account email
  GOOGLE_GENAI_USE_VERTEXAI            Route Gemini calls through Vertex AI on Cloud Run (default: true)
  STAGING_BUCKET                       Optional GCS staging bucket URI (gs://...); validated if set,
                                       not required by current ADK Agent Engine deployments
  ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS Span payload capture flag (default: false)
  VOYAGER_USE_SECRET_MANAGER           Enable GCP Secret Manager lookup (default: true)
  VOYAGER_OTEL_EXPORTER_MODE           OpenTelemetry exporter mode (default: cloud_trace)
  VOYAGER_SESSION_BACKEND              Session backend override (default: vertex_ai)
  VOYAGER_MEMORY_BACKEND               Memory backend override (default: vertex_ai)
  VOYAGER_ENABLE_CLOUD_DLP             Enable Cloud DLP PII redaction (default: false)
  DRY_RUN                              Set to "true" to print the command without executing

Options:
  -h, --help     Show this help message and exit.
EOF
}

log_error() {
  printf 'ERROR: %s\n' "$*" >&2
}

require_env() {
  local var_name="$1"
  local var_value="${!var_name:-}"
  if [[ -z "${var_value// }" ]]; then
    log_error "Required environment variable '${var_name}' is not set."
    return 1
  fi
}

resolve_adk_cmd() {
  if command -v adk >/dev/null 2>&1; then
    ADK_CMD=("adk")
  elif command -v uv >/dev/null 2>&1; then
    ADK_CMD=("uv" "run" "adk")
  else
    log_error "Neither 'adk' nor 'uv' was found in PATH. Install project dependencies first."
    exit 1
  fi
}

run_cmd() {
  if [[ "${DRY_RUN:-false}" == "true" ]]; then
    printf '[DRY_RUN] '
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

deploy_cloud_run() {
  local missing=0
  require_env "GCP_PROJECT_ID" || missing=1
  require_env "GCP_REGION" || missing=1
  if (( missing != 0 )); then
    exit 1
  fi

  resolve_adk_cmd

  local service_name="${SERVICE_NAME:-voyager-concierge}"
  local app_name="${APP_NAME:-voyager_concierge}"
  local port="${PORT:-8080}"
  local python_version="${PYTHON_VERSION:-3.12}"
  local use_vertex_ai="${GOOGLE_GENAI_USE_VERTEXAI:-true}"
  local capture_spans="${ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS:-false}"
  local use_secret_manager="${VOYAGER_USE_SECRET_MANAGER:-true}"
  local otel_mode="${VOYAGER_OTEL_EXPORTER_MODE:-cloud_trace}"
  local session_backend="${VOYAGER_SESSION_BACKEND:-vertex_ai}"
  local memory_backend="${VOYAGER_MEMORY_BACKEND:-vertex_ai}"
  local enable_dlp="${VOYAGER_ENABLE_CLOUD_DLP:-false}"

  export ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS="${capture_spans}"

  local -a cmd=(
    "${ADK_CMD[@]}" deploy cloud_run
    "--project=${GCP_PROJECT_ID}"
    "--region=${GCP_REGION}"
    "--service_name=${service_name}"
    "--app_name=${app_name}"
    "--port=${port}"
    "--python_version=${python_version}"
    "--otel_to_cloud"
    "--env=GOOGLE_GENAI_USE_VERTEXAI=${use_vertex_ai}"
    "--env=ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=${capture_spans}"
    "--env=VOYAGER_GCP_PROJECT_ID=${GCP_PROJECT_ID}"
    "--env=VOYAGER_GCP_LOCATION=${GCP_REGION}"
    "--env=VOYAGER_USE_SECRET_MANAGER=${use_secret_manager}"
    "--env=VOYAGER_OTEL_EXPORTER_MODE=${otel_mode}"
    "--env=VOYAGER_SESSION_BACKEND=${session_backend}"
    "--env=VOYAGER_MEMORY_BACKEND=${memory_backend}"
    "--env=VOYAGER_ENABLE_CLOUD_DLP=${enable_dlp}"
    "${AGENT_DIR}"
    "--"
    "--no-allow-unauthenticated"
  )

  if [[ -n "${RUNTIME_SERVICE_ACCOUNT:-}" ]]; then
    cmd+=("--service-account=${RUNTIME_SERVICE_ACCOUNT}")
  fi

  run_cmd "${cmd[@]}"
}

deploy_agent_engine() {
  local missing=0
  require_env "GCP_PROJECT_ID" || missing=1
  require_env "GCP_REGION" || missing=1
  if (( missing != 0 )); then
    exit 1
  fi

  if [[ -n "${STAGING_BUCKET:-}" && "${STAGING_BUCKET}" != gs://* ]]; then
    log_error "STAGING_BUCKET must start with 'gs://' when set (got '${STAGING_BUCKET}')."
    exit 1
  fi

  resolve_adk_cmd

  local display_name="${DISPLAY_NAME:-Voyager Concierge}"
  local python_version="${PYTHON_VERSION:-3.12}"
  local capture_spans="${ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS:-false}"

  export ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS="${capture_spans}"

  local -a cmd=(
    "${ADK_CMD[@]}" deploy agent_engine
    "--project=${GCP_PROJECT_ID}"
    "--region=${GCP_REGION}"
    "--display_name=${display_name}"
    "--python_version=${python_version}"
    "--otel_to_cloud"
  )

  if [[ -n "${RUNTIME_SERVICE_ACCOUNT:-}" ]]; then
    cmd+=("--service_account=${RUNTIME_SERVICE_ACCOUNT}")
  fi

  cmd+=("${AGENT_DIR}")

  run_cmd "${cmd[@]}"
}

main() {
  if (( $# < 1 )); then
    usage >&2
    exit 1
  fi

  local target="$1"
  shift

  case "${target}" in
    -h|--help)
      usage
      exit 0
      ;;
    cloud_run)
      deploy_cloud_run "$@"
      ;;
    agent_engine)
      deploy_agent_engine "$@"
      ;;
    *)
      log_error "Unknown deployment target '${target}'. Expected 'cloud_run' or 'agent_engine'."
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
