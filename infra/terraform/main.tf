terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "logging.googleapis.com",
    "cloudtrace.googleapis.com",
    "iam.googleapis.com",
    "cloudresourcemanager.googleapis.com",
  ])

  runtime_project_roles = toset([
    "roles/aiplatform.user",
    "roles/logging.logWriter",
    "roles/cloudtrace.agent",
  ])

  staging_bucket_name = (
    var.staging_bucket_name != null && trimspace(var.staging_bucket_name) != ""
    ? var.staging_bucket_name
    : "${var.project_id}-voyager-agent-staging"
  )

  common_labels = merge(
    {
      app        = "voyager-concierge"
      managed_by = "terraform"
    },
    var.labels,
  )
}

# Enable required Google Cloud services.
resource "google_project_service" "required" {
  for_each = local.required_apis

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# Conditionally enable Google Cloud DLP when enhanced PII redaction is requested.
resource "google_project_service" "dlp" {
  count = var.enable_cloud_dlp ? 1 : 0

  project            = var.project_id
  service            = "dlp.googleapis.com"
  disable_on_destroy = false
}

# Dedicated least-privilege runtime identity for Cloud Run and Vertex AI Agent Engine.
resource "google_service_account" "runtime" {
  project      = var.project_id
  account_id   = var.runtime_service_account_id
  display_name = "Voyager Concierge Runtime Service Account"
  description  = "Least-privilege runtime identity for Voyager Concierge services."

  depends_on = [google_project_service.required]
}

# Narrow project-level IAM roles strictly limited to Vertex AI, Cloud Logging, and Cloud Trace.
resource "google_project_iam_member" "runtime_roles" {
  for_each = local.runtime_project_roles

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.runtime.email}"

  depends_on = [google_project_service.required]
}

# Optional Cloud DLP user role gated on var.enable_cloud_dlp.
resource "google_project_iam_member" "runtime_dlp" {
  count = var.enable_cloud_dlp ? 1 : 0

  project = var.project_id
  role    = "roles/dlp.user"
  member  = "serviceAccount:${google_service_account.runtime.email}"

  depends_on = [google_project_service.dlp]
}

# Artifact Registry repository for Voyager Concierge container images.
resource "google_artifact_registry_repository" "containers" {
  project       = var.project_id
  location      = var.region
  repository_id = var.artifact_registry_repository_id
  description   = "Docker container images for Voyager Concierge."
  format        = "DOCKER"
  labels        = local.common_labels

  depends_on = [google_project_service.required]
}

# Hardened GCS staging bucket for Vertex AI Agent Engine deployments.
resource "google_storage_bucket" "agent_engine_staging" {
  project                     = var.project_id
  name                        = local.staging_bucket_name
  location                    = var.region
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = var.staging_bucket_force_destroy
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }

  lifecycle_rule {
    condition {
      days_since_noncurrent_time = 7
      with_state                 = "ARCHIVED"
    }
    action {
      type = "Delete"
    }
  }
}

# Bucket-scoped access so the runtime identity can stage and read Agent Engine artifacts only here.
resource "google_storage_bucket_iam_member" "runtime_staging_bucket_access" {
  bucket = google_storage_bucket.agent_engine_staging.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.runtime.email}"
}

# Secret Manager container only; secret payload versions are populated out-of-band and never stored in Terraform state.
resource "google_secret_manager_secret" "google_api_key" {
  project   = var.project_id
  secret_id = var.google_api_key_secret_id
  labels    = local.common_labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.required]
}

# Resource-scoped Secret Manager accessor binding (never project-wide).
resource "google_secret_manager_secret_iam_member" "runtime_google_api_key_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.google_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime.email}"
}

# Cloud Run v2 service with least-privilege identity, Secret Manager injection, and privacy-safe telemetry.
resource "google_cloud_run_v2_service" "voyager" {
  project             = var.project_id
  name                = var.service_name
  location            = var.region
  ingress             = var.cloud_run_ingress
  deletion_protection = var.deletion_protection
  labels              = local.common_labels

  template {
    service_account                  = google_service_account.runtime.email
    max_instance_request_concurrency = var.container_concurrency
    timeout                          = "${var.request_timeout_seconds}s"

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = var.container_cpu
          memory = var.container_memory
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      dynamic "env" {
        for_each = var.use_vertex_ai ? [] : [1]
        content {
          name = "GOOGLE_API_KEY"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.google_api_key.secret_id
              version = "latest"
            }
          }
        }
      }

      env {
        name  = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"
        value = "false"
      }

      env {
        name  = "VOYAGER_GCP_PROJECT_ID"
        value = var.project_id
      }

      env {
        name  = "VOYAGER_GCP_LOCATION"
        value = var.region
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = tostring(var.use_vertex_ai)
      }

      env {
        name  = "VOYAGER_USE_SECRET_MANAGER"
        value = "true"
      }

      env {
        name  = "VOYAGER_GOOGLE_API_KEY_SECRET_NAME"
        value = google_secret_manager_secret.google_api_key.secret_id
      }

      env {
        name  = "VOYAGER_OTEL_EXPORTER_MODE"
        value = "cloud_trace"
      }

      env {
        name  = "VOYAGER_ENABLE_CLOUD_DLP"
        value = tostring(var.enable_cloud_dlp)
      }

      env {
        name  = "VOYAGER_SESSION_BACKEND"
        value = var.session_backend
      }

      env {
        name  = "VOYAGER_MEMORY_BACKEND"
        value = var.memory_backend
      }

      env {
        name  = "VOYAGER_LOG_LEVEL"
        value = var.log_level
      }

      startup_probe {
        tcp_socket {
          port = 8080
        }
        initial_delay_seconds = 5
        period_seconds        = 10
        timeout_seconds       = 5
        failure_threshold     = 3
      }
    }
  }

  depends_on = [
    google_project_service.required,
    google_project_iam_member.runtime_roles,
    google_project_iam_member.runtime_dlp,
    google_secret_manager_secret_iam_member.runtime_google_api_key_accessor,
  ]
}
