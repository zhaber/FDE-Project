# Voyager Concierge

**Production-hardened multi-agent Smart Travel & Booking Concierge built with open-source Google Agent Development Kit (ADK-Python).**

---

## 1. Problem Statement & Solution Overview

Real-world travel concierges must balance latency, reasoning depth, policy compliance, traveler privacy, and financial safety across multi-turn conversations:

- **Parallel discovery without drift:** Flight, hotel, and destination advisory checks should fan out concurrently and write to isolated session state without stepping on each other.
- **Grounded synthesis and independent auditing:** Multi-constraint itinerary planning and compliance checks (budget caps, restricted jurisdictions, and identifier grounding) need reasoning-grade models separated from tool execution.
- **Zero-trust financial actions:** Flights, cancellations, and high-cost or non-refundable hotel stays must pause cleanly for explicit human-in-the-loop (HITL) approval before mutating reservation state.
- **Enterprise AgentOps out of the box:** Structured Cloud Logging JSON, correlated intent/outcome telemetry, orphan-free OpenTelemetry span nesting, 3-sink PII redaction, durable sessions/memory, automated golden evaluations, Terraform IaC, and CI gates.

**Voyager Concierge** solves this end-to-end on open-source `google-adk` using a **100% synthetic, deterministic travel catalog and booking ledger** (`voyager_concierge/tools/catalog.py`). The entire test suite and offline evaluation harness run hermetically with **zero API keys** via a race-free `ScriptedTestLlm`, while remaining ready to run live against Gemini / Vertex AI and deploy to **Google Cloud Run** or **Vertex AI Agent Engine**.

---

## 2. System Architecture

```mermaid
flowchart TD
    User["Traveler (ADK Web / CLI / API Server)"] --> Runner["ADK Runner"]

    subgraph AppLayer["ADK App (name='voyager_concierge')"]
        direction TB
        AppCfg["App Configs:\nEventsCompactionConfig (interval=5, overlap=1)\nContextCacheConfig (ttl=1800s, min_tokens=2048)\nResumabilityConfig (is_resumable=True)"]

        subgraph Plugins["Ordered ADK Plugin Pipeline"]
            direction LR
            P1["1. ObservabilityPlugin\n(INTENT/OUTCOME + OTel + Async Hook)"] --> P2["2. SecurityGuardrailPlugin\n(Prompt Injection + Policy/Budget)"]
            P2 --> P3["3. ContextBudgetPlugin\n(Token Trimming + Tool-Pair Atomicity)"]
            P3 --> P4["4. SelfEvaluationPlugin\n(PII Scrub + Domain ID Grounding)"]
        end

        subgraph Agents["Multi-Agent Hierarchy"]
            Coord["voyager_concierge\n(Root LlmAgent · FAST: gemini-2.5-flash)\nTools: recall/save preferences, estimate_trip_budget, preload_memory"]

            subgraph Pipeline["trip_discovery_and_planning_pipeline (SequentialAgent)"]
                direction TB
                subgraph Squad["travel_research_squad (ParallelAgent · Disjoint output_keys)"]
                    direction LR
                    FR["flight_researcher\n(FAST · search_flights)\n-> flight_research_results"]
                    HR["hotel_researcher\n(FAST · search_hotels)\n-> hotel_research_results"]
                    AR["advisory_researcher\n(FAST · check_travel_advisory)\n-> advisory_research_results"]
                end
                Planner["itinerary_planner\n(REASONING: gemini-2.5-pro · Zero Tools)\noutput_schema=TravelItinerary -> draft_itinerary"]
                Auditor["policy_budget_auditor\n(AUDIT: gemini-2.5-pro · Zero Tools)\noutput_schema=PolicyAuditReport -> audit_report"]
                Squad --> Planner --> Auditor
            end

            Booking["booking_executor\n(LlmAgent · FAST: gemini-2.5-flash)\nHITL Tools: book_flight_reservation,\nbook_hotel_reservation, cancel_travel_reservation"]

            Coord --> Pipeline
            Coord --> Booking
        end
    end

    Runner --> AppLayer

    subgraph Persistence["Durable State & Async Memory"]
        Sessions["Session Service\nDatabaseSessionService (sqlite+aiosqlite:///)\nor VertexAiSessionService"]
        AsyncWorker["AsyncMemoryConsolidator\n(Bounded asyncio.Queue · Non-Blocking)"]
        Memory["Memory Service (PII-Redacted)\nSqliteTravelerMemoryService (TF-IDF)\nor VertexAiMemoryBankService"]
        AsyncWorker -->|"Scrubbed Facts"| Memory
    end

    subgraph Telemetry["Observability & Privacy Sinks (3-Sink Redaction)"]
        Logs["Cloud Logging JSON\n(CloudJsonFormatter · Zero print())"]
        Traces["OpenTelemetry Traces\n(Cloud Trace / OTLP / Console)\nADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false"]
    end

    Runner <--> Sessions
    Runner <--> Memory
    P1 -->|"after_run_callback"| AsyncWorker
    P1 --> Logs
    P1 --> Traces
```

### Plugin Registration Order Invariant

Plugins are registered on `App` (`voyager_concierge/agent.py`) in strict order:

1. `ObservabilityPlugin` (always returns `None` so it never short-circuits downstream plugins; ensures guardrail blocks emit correlated `AGENT_INTENT`/`AGENT_OUTCOME` logs and close spans cleanly, and ensures `SelfEvaluationPlugin` rewrites still close model spans).
2. `SecurityGuardrailPlugin` (pre-LLM prompt-injection/exfiltration refusal and pre-tool budget/restricted-destination enforcement).
3. `ContextBudgetPlugin` (token-aware history trimming preserving `function_call`/`function_response` atomicity).
4. `SelfEvaluationPlugin` (post-model PII defense-in-depth and `FL-*`/`HT-*`/`BK-*` grounding verification).

---

## 3. 19-Criterion AgentOps Architecture & Evidence Matrix

Every engineering capability across all five AgentOps categories maps directly to repository modules, verified symbols, and automated tests:

### Category 1: Tool Design & Reliability

| # | Criterion | Primary Files | Verified Symbols | Automated Test Verification |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **5-Section Tool Docstrings** | `voyager_concierge/tools/travel_tools.py` | `ALL_TOOLS` (all 9 tools include `Purpose`, `When to Use`, `Args`, `Returns`, `Error Recovery`) | `tests/test_tools_and_schemas.py::TestTravelToolsAndHitl::test_all_nine_tools_verb_first_names_five_section_docstrings_and_exports` |
| **2** | **Verb-First Unambiguous Tool Naming** | `voyager_concierge/tools/travel_tools.py`, `voyager_concierge/tools/__init__.py` | `search_flights`, `search_hotels`, `check_travel_advisory`, `estimate_trip_budget`, `recall_traveler_preferences`, `save_traveler_preference`, `book_flight_reservation`, `book_hotel_reservation`, `cancel_travel_reservation` | `tests/test_tools_and_schemas.py::TestTravelToolsAndHitl::test_all_nine_tools_verb_first_names_five_section_docstrings_and_exports` |
| **3** | **Explicit Pydantic v2 & JSON Schemas** | `voyager_concierge/tools/schemas.py`, `voyager_concierge/tools/travel_tools.py`, `voyager_concierge/sub_agents.py` | `TOOL_JSON_SCHEMAS`, `SchemaFunctionTool`, `*Request`/`*Response` models, `FlightApprovalSummary`, `TravelItinerary`, `PolicyAuditReport` | `tests/test_tools_and_schemas.py::TestToolAndOutputSchemas::test_tool_json_schemas_exports_all_nine_tools`, `test_request_schemas_validate_and_reject_malformed_inputs`, `test_travel_itinerary_validation`, `test_policy_audit_report_validation`, `TestTravelToolsAndHitl::test_toolset_builders_attach_rich_tool_json_schemas_to_adk_declarations` |
| **4** | **Structured Guided Error Responses** | `voyager_concierge/tools/schemas.py`, `voyager_concierge/tools/travel_tools.py` | `ToolErrorResponse` (`status="error"`, `error_code`, `invalid_fields`, `recovery_instructions`, `suggested_alternatives`) | `tests/test_tools_and_schemas.py::TestToolAndOutputSchemas::test_tool_error_response_contract`, `TestTravelToolsAndHitl::test_invalid_inputs_return_guided_error_response_without_raising`, `tests/test_eval_and_hygiene.py::TestOfflineHermeticEvalHarness::test_offline_golden_eval_harness_meets_trajectory_and_response_thresholds` |

### Category 2: Prompting, Context Engineering & Memory

| # | Criterion | Primary Files | Verified Symbols | Automated Test Verification |
| :-: | :--- | :--- | :--- | :--- |
| **5** | **Structured XML System Constitutions** | `voyager_concierge/prompts.py` | `AGENT_CONSTITUTIONS`, `COORDINATOR_INSTRUCTION`, `FLIGHT_RESEARCHER_INSTRUCTION`, `HOTEL_RESEARCHER_INSTRUCTION`, `ADVISORY_RESEARCHER_INSTRUCTION`, `ITINERARY_PLANNER_INSTRUCTION`, `POLICY_AUDITOR_INSTRUCTION`, `BOOKING_EXECUTOR_INSTRUCTION` | `tests/test_config_and_routing.py::TestSystemConstitutions::test_every_constitution_contains_required_xml_sections`, `test_hitl_constitutions_contain_hitl_policy_section`, `test_state_template_placeholders_are_present_and_optional` |
| **6** | **Context Compaction & Caching** | `voyager_concierge/agent.py`, `voyager_concierge/plugins/context_budget.py` | `build_events_compaction_config`, `build_context_cache_config`, `ContextBudgetPlugin`, `estimate_content_tokens`, `estimate_contents_tokens` | `tests/test_memory_and_compaction.py::TestContextBudgetPlugin`, `tests/test_orchestration_and_hitl.py::TestAppAssemblyAndEndToEndFlows::test_app_assembly_plugin_order_configs_exports_and_clean_import` |
| **7** | **Persistent Sessions & Semantic Memory** | `voyager_concierge/memory/session_factory.py`, `voyager_concierge/memory/traveler_memory.py`, `voyager_concierge/sub_agents.py` | `create_session_service`, `build_async_sqlite_url`, `SqliteTravelerMemoryService`, `create_memory_service`, `preload_memory` | `tests/test_memory_and_compaction.py::TestSessionServiceFactory`, `TestSqliteTravelerMemoryService`, `TestMultiTurnPersistenceAndMemoryRecallE2E::test_multi_turn_sqlite_session_and_async_memory_recall_across_runners` |
| **8** | **Non-Blocking Async Memory Consolidation** | `voyager_concierge/memory/async_worker.py`, `voyager_concierge/plugins/observability.py` | `AsyncMemoryConsolidator`, `MemoryConsolidationJob`, `extract_traveler_facts`, `ObservabilityPlugin` | `tests/test_memory_and_compaction.py::TestAsyncMemoryConsolidator`, `tests/test_observability_and_guardrails.py::TestObservabilityPluginConcurrencyAndMemoryHook::test_non_blocking_async_memory_consolidator_hook_and_clean_close` |

### Category 3: Multi-Agent Architecture, Routing & Safety

| # | Criterion | Primary Files | Verified Symbols | Automated Test Verification |
| :-: | :--- | :--- | :--- | :--- |
| **9** | **Multi-Agent Orchestration Topology** | `voyager_concierge/sub_agents.py`, `voyager_concierge/agent.py` | `build_agent_hierarchy`, `build_trip_planning_pipeline`, `build_travel_research_squad`, `build_booking_executor`, `build_app`, `build_runner`, `app`, `root_agent` | `tests/test_orchestration_and_hitl.py::TestMultiAgentTopology::test_build_agent_hierarchy_exact_topology_models_tools_and_schemas`, `test_multi_agent_trip_planning_pipeline_populates_all_five_state_keys` |
| **10** | **Strategic Tiered Model Routing** | `voyager_concierge/model_router.py`, `voyager_concierge/config.py` | `ModelTier`, `AgentRole`, `ModelRouteDecision`, `ModelRouter` (`FAST` -> `gemini-2.5-flash`; `REASONING`/`AUDIT` -> `gemini-2.5-pro`) | `tests/test_config_and_routing.py::TestModelRouter` |
| **11** | **Guardrails & Output Self-Evaluation** | `voyager_concierge/plugins/guardrails.py`, `voyager_concierge/plugins/self_evaluation.py` | `SecurityGuardrailPlugin`, `SelfEvaluationPlugin`, `extract_domain_ids_from_text`, `extract_domain_ids_from_tool_result` | `tests/test_observability_and_guardrails.py::TestSecurityGuardrailPlugin`, `TestSelfEvaluationPlugin`, `tests/test_orchestration_and_hitl.py::TestAppAssemblyAndEndToEndFlows::test_guardrail_and_observability_e2e_injection_and_policy_tool_blocks` |
| **12** | **Human-in-the-Loop (HITL) Confirmation** | `voyager_concierge/tools/travel_tools.py`, `voyager_concierge/hitl.py`, `voyager_concierge/agent.py` | `book_flight_reservation`, `requires_hotel_booking_confirmation`, `cancel_travel_reservation`, `ConfirmationRequest`, `extract_confirmation_requests`, `build_confirmation_response`, `format_confirmation_prompt`, `run_interactive_cli` | `tests/test_tools_and_schemas.py::TestTravelToolsAndHitl::test_programmatic_hitl_book_flight_reservation_pause_reject_and_approve`, `test_declarative_hitl_hotel_predicate_and_build_booking_tools`, `tests/test_orchestration_and_hitl.py::TestHitlHelpers`, `TestAppAssemblyAndEndToEndFlows::test_programmatic_hitl_flight_booking_reject_and_approve_e2e`, `test_declarative_hitl_hotel_thresholds_and_cancellation_e2e` |

### Category 4: Observability & Privacy

| # | Criterion | Primary Files | Verified Symbols | Automated Test Verification |
| :-: | :--- | :--- | :--- | :--- |
| **13** | **Structured Cloud JSON Logging (Zero `print()`)** | `voyager_concierge/observability/logging.py`, `voyager_concierge/agent.py`, `tests/test_eval_and_hygiene.py` | `CloudJsonFormatter`, `configure_logging`, `get_logger`, `log_structured_event`, `bootstrap_runtime_observability` | `tests/test_observability_and_guardrails.py::TestCloudJsonLogging`, `tests/test_orchestration_and_hitl.py::TestConfigAuthAndRuntimeBootstrap::test_bootstrap_runtime_observability_and_build_app_configure_runtime`, `tests/test_eval_and_hygiene.py::TestPublicRepoSecurityAndHygiene::test_ast_zero_print_calls_in_package` |
| **14** | **Correlated `AGENT_INTENT` / `AGENT_OUTCOME` Telemetry** | `voyager_concierge/plugins/observability.py` | `ObservabilityPlugin` (`call_id`, `trace_id`, `span_id`, `latency_ms` across `SUCCESS`, `GUIDED_ERROR`, `EXCEPTION`, `AWAITING_CONFIRMATION`, `POLICY_BLOCKED`) | `tests/test_observability_and_guardrails.py::TestObservabilityPlugin` |
| **15** | **Orphan-Free Nested OpenTelemetry Tracing** | `voyager_concierge/observability/tracing.py`, `voyager_concierge/plugins/observability.py`, `voyager_concierge/agent.py` | `configure_tracing`, `get_tracer`, `TracingSetup`, `sanitize_span_attributes`, `bootstrap_runtime_observability`, `ObservabilityPlugin` | `tests/test_observability_and_guardrails.py::TestOpenTelemetryTracing`, `TestObservabilityPluginConcurrencyAndMemoryHook::test_concurrent_invocations_via_asyncio_gather_have_isolated_traces_and_zero_leaks`, `test_parallel_agent_branches_link_each_tool_and_model_span_to_own_branch_agent` |
| **16** | **3-Sink Defense-in-Depth PII Redaction** | `voyager_concierge/observability/redaction.py`, `voyager_concierge/observability/logging.py`, `voyager_concierge/observability/tracing.py`, `voyager_concierge/memory/traveler_memory.py`, `voyager_concierge/plugins/self_evaluation.py` | `PIIRedactor`, `CloudDlpRedactor`, `create_redactor`, `sanitize_span_attributes` | `tests/test_observability_and_guardrails.py::TestPIIRedactor`, `TestCloudDlpRedactor`, `TestSelfEvaluationPlugin::test_scrubs_leaked_pii_in_model_response_and_emits_warning_log`, `tests/test_memory_and_compaction.py::TestSqliteTravelerMemoryService::test_mandatory_third_sink_pii_redaction_in_raw_sqlite_database` |

### Category 5: Evaluation, Deployment & Secret Hygiene

| # | Criterion | Primary Files | Verified Symbols | Automated Test Verification |
| :-: | :--- | :--- | :--- | :--- |
| **17** | **Automated ADK Golden & HITL Evaluation Suites** | `evals/voyager_golden.evalset.json`, `evals/test_config.json`, `evals/hitl_trajectory.evalset.json`, `evals/hitl_test_config.json`, `voyager_concierge/agent.py`, `.github/workflows/ci.yml` | `voyager_golden` (5 non-pausing cases), `voyager_hitl_trajectory` (HITL flight confirmation pause), `tool_trajectory_avg_score` (`>= 0.9`), `response_match_score` (`>= 0.6`), `safety_v1` (`>= 0.9`), `reset_data` | `tests/test_eval_and_hygiene.py::TestGoldenEvalSuiteSchemaAndConfig`, `TestOfflineHermeticEvalHarness::test_offline_golden_eval_harness_meets_trajectory_and_response_thresholds`, `TestOfflineHermeticEvalHarness::test_offline_hitl_trajectory_eval_pauses_with_approval_summary_and_zero_writes` |
| **18** | **Terraform IaC, Hardened Container & CI/CD** | `infra/terraform/main.tf`, `variables.tf`, `outputs.tf`, `terraform.tfvars.example`, `Dockerfile`, `voyager_concierge/requirements.txt`, `scripts/deploy.sh`, `.github/workflows/ci.yml` | `google_cloud_run_v2_service.voyager`, `google_service_account.runtime`, `google_artifact_registry_repository.containers`, `google_storage_bucket.agent_engine_staging`, `deploy_cloud_run`, `deploy_agent_engine` | `tests/test_infra_and_ci.py::TestPackagingAndDependencies`, `TestTerraformIaC`, `TestDockerfile`, `TestDeployScript`, `TestGitHubActionsCI` |
| **19** | **Secret Management & Public-Repo Hygiene** | `voyager_concierge/config.py`, `infra/terraform/main.tf`, `.env.example`, `.gitignore`, `LICENSE` | `SecretManagerProvider`, `VoyagerSettings`, `load_settings`, `apply_runtime_credentials`, `google_secret_manager_secret.google_api_key`, `google_secret_manager_secret_iam_member.runtime_google_api_key_accessor` | `tests/test_config_and_routing.py::TestSecretManagerProvider`, `TestVoyagerSettings`, `tests/test_eval_and_hygiene.py::TestPublicRepoSecurityAndHygiene`, `tests/test_infra_and_ci.py::TestInfraPublicRepoHygiene`, `TestPackagingAndDependencies` |

---

## 4. Quickstart

### Prerequisites

- Python `>=3.12,<3.14`
- [`uv`](https://docs.astral.sh/uv/) (recommended package/environment manager)
- Optional for GCP deployment/IaC: `gcloud`, `terraform >= 1.5.0`, and `docker`

### Local Setup & Offline Verification (Zero API Keys Required)

```bash
# 1. Install runtime and development dependencies
uv sync --extra dev
# (Optional: include GCP Secret Manager, Cloud DLP, Cloud Trace & OTLP extras)
# make install-gcp

# 2. Create a local environment file from placeholders (never commit .env)
cp .env.example .env

# 3. Run the full test suite (unit, orchestration, HITL, evals, hygiene & IaC)
make test

# 4. Run code quality, formatting, and strict static type checks
make lint
make typecheck

# 5. Run the offline hermetic golden evaluation suite & hygiene checks
make eval-offline
```

### Interactive Local Execution & Live Evals (Requires `GOOGLE_API_KEY` or Vertex AI Auth)

Set `GOOGLE_API_KEY` in `.env` (or configure `GOOGLE_GENAI_USE_VERTEXAI=true` with `VOYAGER_GCP_PROJECT_ID` and ADC):

```bash
# Launch the ADK Web UI (local development only)
make run-web

# Launch the interactive ADK CLI
make run-cli
```

To run the live ADK CLI evaluation suites (`make eval-live`), install the optional `eval` extra (`google-adk[eval]`) and configure GCP Vertex AI Application Default Credentials (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and `gcloud auth application-default login`) — required because `evals/test_config.json` enables Vertex AI-backed `safety_v1` scoring:

```bash
# 1. Install ADK evaluation extras
make install-eval
# (Equivalent: uv sync --extra dev --extra eval)

# 2. Authenticate ADC and configure Vertex AI project/region for safety_v1
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-gcp-project-id
export GOOGLE_CLOUD_LOCATION=us-central1

# 3. Run both live ADK CLI evaluation suites:
#    - evals/voyager_golden.evalset.json + evals/test_config.json
#      (5 complete-response golden cases scored on tool_trajectory_avg_score, response_match_score, safety_v1)
#    - evals/hitl_trajectory.evalset.json + evals/hitl_test_config.json
#      (programmatic HITL flight-booking pause scored on tool_trajectory_avg_score; skip_summarization=True)
make eval-live
```

### Key Configuration Variables (`.env.example`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Placeholder | Gemini Developer API key (wrapped in `SecretStr`; never logged) |
| `GOOGLE_GENAI_USE_VERTEXAI` | `false` | Route Gemini requests through Vertex AI instead of the Developer API |
| `VOYAGER_USE_SECRET_MANAGER` | `false` | Resolve secrets from GCP Secret Manager before env/`.env` |
| `VOYAGER_SESSION_BACKEND` | `sqlite` | `sqlite` (`sqlite+aiosqlite:///`), `vertex_ai`, or `in_memory` |
| `VOYAGER_MEMORY_BACKEND` | `sqlite` | `sqlite` (PII-redacted TF-IDF), `vertex_ai`, or `in_memory` |
| `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS` | `false` | Disables raw prompt/response capture in OpenTelemetry span attributes |
| `VOYAGER_OTEL_EXPORTER_MODE` | `console` | `in_memory`, `console`, `otlp`, `cloud_trace`, or `none` |
| `VOYAGER_ENABLE_CLOUD_DLP` | `false` | Enables optional `CloudDlpRedactor` with fail-closed local fallback |
| `VOYAGER_MAX_TRIP_BUDGET_USD` | `15000.0` | Hard trip budget ceiling enforced by `SecurityGuardrailPlugin` |
| `VOYAGER_HOTEL_CONFIRMATION_THRESHOLD_USD` | `250.0` | Declarative HITL threshold for refundable hotel stays |

---

## 5. Security, PII Redaction & HITL Guarantees

- **3-Sink PII Redaction (+ Model Output Scrubbing):** `PIIRedactor` applies Luhn-verified payment card detection (13–19 digits, avoiding false positives on invalid-Luhn references, `FL-*`/`HT-*`/`BK-*` IDs, and ISO dates), context-aware passport & MRZ scrubbing (preserving 3-letter IATA airport codes), SSN, email, US/international phone, API keys/tokens, and depth/cycle-guarded recursive container masking. Optional `CloudDlpRedactor` fails closed to `PIIRedactor` if disabled, uninstalled, or unreachable. Redaction is enforced across:
  1. **Cloud Logging JSON** (`CloudJsonFormatter` — message, metadata, and exception tracebacks).
  2. **OpenTelemetry Span Attributes** (`sanitize_span_attributes` + `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` enforced in code, `.env.example`, `Dockerfile`, `scripts/deploy.sh`, Terraform, and CI).
  3. **Persistent SQLite Memory** (`SqliteTravelerMemoryService` + `AsyncMemoryConsolidator`, verified via raw `sqlite3` database inspection) and **Model Output Self-Evaluation** (`SelfEvaluationPlugin`).
- **Dual ADK HITL Confirmation Gates (`ResumabilityConfig(is_resumable=True)`):**
  - **Programmatic HITL:** `book_flight_reservation` pauses via `tool_context.request_confirmation(hint=..., payload=FlightApprovalSummary(...))` with zero ledger writes until an explicit `ToolConfirmation(confirmed=True)` resume event arrives; declines abort cleanly with zero side effects.
  - **Declarative HITL:** `book_hotel_reservation` uses `SchemaFunctionTool(..., require_confirmation=requires_hotel_booking_confirmation)` (subclassing ADK `FunctionTool` with explicit Pydantic JSON schemas), allowing refundable stays strictly under `$250 USD` to complete smoothly while gating stays `>= $250 USD` or non-refundable rates; `cancel_travel_reservation` unconditionally requires confirmation (`require_confirmation=True`).
  - **Strict Resume Contracts:** `voyager_concierge/hitl.py` (`extract_confirmation_requests`, `build_confirmation_response`) emits single-part `adk_request_confirmation` `FunctionResponse` payloads validated against ADK's strict `ToolConfirmation` schema (`extra="forbid"`, zero mixed text parts).
- **Secret Hygiene & Least-Privilege IAM:**
  - `SecretManagerProvider` follows precedence **GCP Secret Manager -> process environment -> `.env`** with `pydantic.SecretStr` masking, and `apply_runtime_credentials` exports resolved AI Studio or Vertex AI settings safely via `os.environ.setdefault` without logging secrets.
  - Terraform creates only the Secret Manager container (`google_secret_manager_secret.google_api_key`) with a secret-scoped `roles/secretmanager.secretAccessor` binding (`google_secret_manager_secret_iam_member`) and **zero** secret payload versions in HCL or Terraform state; by default (`use_vertex_ai = true`), Cloud Run authenticates via Vertex AI IAM and omits mounting `GOOGLE_API_KEY` through `dynamic "env"`.
  - Automated hygiene tests (`tests/test_eval_and_hygiene.py`, `tests/test_infra_and_ci.py`) enforce zero `print()` calls in `voyager_concierge/`, zero hardcoded credentials, zero private proxy/mirror URLs or local workstation paths, gitignored/public-only `uv.lock`, root Apache-2.0 `LICENSE`, and clean `.env.example`/`.gitignore` policies.

---

## 6. GCP Deployment & Infrastructure as Code

### Infrastructure as Code (`infra/terraform/`)

Provisions required GCP APIs (with `dlp.googleapis.com` and `roles/dlp.user` conditionally gated on `var.enable_cloud_dlp`), a dedicated least-privilege runtime service account (`roles/aiplatform.user`, `roles/logging.logWriter`, `roles/cloudtrace.agent`), Artifact Registry Docker repository (`google_artifact_registry_repository.containers`), hardened Agent Engine staging GCS bucket (`uniform_bucket_level_access = true`, `public_access_prevention = "enforced"`, plus live & archived-version lifecycle rules), Secret Manager container + resource-scoped IAM binding, and a Cloud Run v2 service (`google_cloud_run_v2_service.voyager`) enforcing `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS = "false"`. In the default Vertex AI mode (`use_vertex_ai = true`), Cloud Run skips mounting `GOOGLE_API_KEY` automatically via `dynamic "env"`; when `use_vertex_ai = false`, it mounts `GOOGLE_API_KEY` from Secret Manager via `secret_key_ref`.

```bash
# Format check & static validation (no cloud credentials required)
make tf-validate

# Configure variables (copy and customize terraform.tfvars first; never commit it)
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
terraform -chdir=infra/terraform init

# Step 1: Enable required GCP APIs and provision Artifact Registry first, then build & push image
terraform -chdir=infra/terraform apply -target=google_artifact_registry_repository.containers
gcloud auth configure-docker "${GCP_REGION}-docker.pkg.dev"
docker build -t "${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/voyager-concierge/voyager-concierge:latest" .
docker push "${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/voyager-concierge/voyager-concierge:latest"

# Step 2 (ONLY if deploying with use_vertex_ai = false in Gemini Developer API mode):
#   Create the Secret Manager container and add a version out-of-band before Cloud Run mounts it.
#   (Skipped automatically in default use_vertex_ai = true mode via dynamic "env".)
terraform -chdir=infra/terraform apply -target=google_secret_manager_secret.google_api_key
printf '%s' "${GOOGLE_API_KEY}" | gcloud secrets versions add voyager-google-api-key \
  --project="${GCP_PROJECT_ID}" --data-file=-

# Step 3: Plan and apply the full stack (IAM, staging bucket, and Cloud Run v2 service)
terraform -chdir=infra/terraform plan
terraform -chdir=infra/terraform apply
```

### Container Image & ADK CLI Deployments (`Dockerfile`, `scripts/deploy.sh`, `voyager_concierge/requirements.txt`)

- `Dockerfile` uses a multi-stage `python:3.12-slim` build, copies `pyproject.toml` and `README.md` before installing `.[gcp]` into an isolated virtual environment, runs as non-root `appuser` (UID `10001`), sets `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`, and serves `adk api_server --host 0.0.0.0 --port ${PORT:-8080} --no-reload --otel_to_cloud .`.
- `voyager_concierge/requirements.txt` pins the synchronized runtime and `[gcp]` dependency set consumed automatically by `adk deploy cloud_run` and `adk deploy agent_engine`.
- `scripts/deploy.sh` supports authenticated Cloud Run (`--no-allow-unauthenticated`, `GOOGLE_GENAI_USE_VERTEXAI=true` by default) and Vertex AI Agent Engine deployments, both passing `--otel_to_cloud` and preserving `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`. `STAGING_BUCKET` is optional for `agent_engine` (validated as `gs://...` if provided):

```bash
# Preview Cloud Run deployment without executing
DRY_RUN=true GCP_PROJECT_ID=your-gcp-project-id GCP_REGION=us-central1 make deploy-cloud-run

# Deploy to Cloud Run (Vertex AI mode by default; override with GOOGLE_GENAI_USE_VERTEXAI=false if needed)
GCP_PROJECT_ID=your-gcp-project-id GCP_REGION=us-central1 make deploy-cloud-run

# Deploy to Vertex AI Agent Engine (STAGING_BUCKET is optional)
GCP_PROJECT_ID=your-gcp-project-id GCP_REGION=us-central1 make deploy-agent-engine
```

### Continuous Integration (`.github/workflows/ci.yml`)

Runs on pushes and pull requests to `main` with least-privilege `permissions: { contents: read }` and `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS: "false"`:

1. **`python-ci`**: `uv sync --extra dev`, `ruff check .`, `ruff format --check .`, `mypy voyager_concierge`, `pytest -v` (unit, orchestration, HITL, offline golden & HITL evals, security hygiene, and IaC/packaging assertions), `bash -n scripts/deploy.sh`, and `uv build --wheel`.
2. **`terraform-validate`**: `terraform fmt -check -recursive infra/terraform`, `terraform init -backend=false`, and `terraform validate`.

---

## 7. Repository Layout

```text
voyager-concierge/
├── voyager_concierge/
│   ├── agent.py                 # ADK App & Runner assembly, bootstrap_runtime_observability, app, root_agent, reset_data
│   ├── config.py                # VoyagerSettings, SecretManagerProvider (SecretStr), apply_runtime_credentials
│   ├── hitl.py                  # ADK confirmation event parser, strict ToolConfirmation builder, CLI helper
│   ├── model_router.py          # Strategic ModelRouter (FAST / REASONING / AUDIT tiers)
│   ├── prompts.py               # Structured XML constitutions for all 7 specialist roles
│   ├── requirements.txt         # Runtime + [gcp] dependencies for `adk deploy` targets
│   ├── sub_agents.py            # Coordinator, SequentialAgent/ParallelAgent pipeline & booking executor
│   ├── memory/
│   │   ├── session_factory.py   # Async sqlite+aiosqlite DatabaseSessionService / VertexAiSessionService
│   │   ├── traveler_memory.py   # PII-redacted SqliteTravelerMemoryService (TF-IDF) / VertexAiMemoryBankService
│   │   └── async_worker.py      # Non-blocking AsyncMemoryConsolidator (bounded asyncio.Queue)
│   ├── observability/
│   │   ├── logging.py           # CloudJsonFormatter, configure_logging, get_logger, log_structured_event
│   │   ├── redaction.py         # PIIRedactor (Luhn CC, passport/MRZ, SSN, email, phone, keys) & CloudDlpRedactor
│   │   └── tracing.py           # OpenTelemetry TracingSetup, configure_tracing, sanitize_span_attributes
│   ├── plugins/
│   │   ├── observability.py     # ObservabilityPlugin (INTENT/OUTCOME, nested OTel spans, async memory hook)
│   │   ├── guardrails.py        # SecurityGuardrailPlugin (prompt-injection & budget/destination policy)
│   │   ├── context_budget.py    # ContextBudgetPlugin (token trimming with tool-pair atomicity)
│   │   └── self_evaluation.py   # SelfEvaluationPlugin (output PII scrubbing & domain ID grounding)
│   └── tools/
│       ├── catalog.py           # Deterministic synthetic flights, hotels, advisories & thread-safe booking ledger
│       ├── schemas.py           # Pydantic v2 tool schemas, ToolErrorResponse, TravelItinerary, PolicyAuditReport
│       └── travel_tools.py      # 9 verb-first tools (SchemaFunctionTool), 5-section docstrings & dual HITL
├── evals/
│   ├── voyager_golden.evalset.json
│   ├── test_config.json
│   ├── hitl_trajectory.evalset.json
│   └── hitl_test_config.json
├── infra/terraform/
│   ├── main.tf
│   ├── variables.tf
│   ├── outputs.tf
│   └── terraform.tfvars.example
├── scripts/deploy.sh
├── tests/                       # 7 test modules covering all 19 AgentOps criteria
├── .github/workflows/ci.yml
├── Dockerfile
├── LICENSE
├── Makefile
├── pyproject.toml
└── .env.example
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
