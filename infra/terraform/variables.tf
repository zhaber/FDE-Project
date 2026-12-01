variable "project_id" {
  description = "Google Cloud project ID where Voyager Concierge resources are provisioned."
  type        = string

  validation {
    condition     = length(trimspace(var.project_id)) > 0
    error_message = "project_id must be a non-empty Google Cloud project ID."
  }
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Artifact Registry, Vertex AI, and staging storage."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Name of the Cloud Run v2 service."
  type        = string
  default     = "voyager-concierge"
}

variable "runtime_service_account_id" {
  description = "Account ID for the dedicated least-privilege runtime service account."
  type        = string
  default     = "voyager-concierge-runtime"
}

variable "artifact_registry_repository_id" {
  description = "Artifact Registry Docker repository ID for container images."
  type        = string
  default     = "voyager-concierge"
}

variable "staging_bucket_name" {
  description = "Optional globally unique GCS staging bucket name for Vertex AI Agent Engine deployments. Defaults to '<project_id>-voyager-agent-staging'."
  type        = string
  default     = null
  nullable    = true
}

variable "staging_bucket_force_destroy" {
  description = "Whether terraform destroy may delete non-empty staging bucket objects."
  type        = bool
  default     = false
}

variable "google_api_key_secret_id" {
  description = "Secret Manager secret ID for the Gemini API key (populate versions out-of-band via gcloud or CI)."
  type        = string
  default     = "voyager-google-api-key"
}

variable "container_image" {
  description = "Fully qualified container image URI deployed to Cloud Run v2."
  type        = string
}

variable "use_vertex_ai" {
  description = "Whether the runtime routes Gemini requests through Vertex AI instead of the Gemini Developer API."
  type        = bool
  default     = true
}

variable "enable_cloud_dlp" {
  description = "Whether to enable Google Cloud DLP API and grant roles/dlp.user to the runtime service account."
  type        = bool
  default     = false
}

variable "session_backend" {
  description = "Voyager Concierge session persistence backend ('sqlite', 'vertex_ai', or 'in_memory')."
  type        = string
  default     = "vertex_ai"

  validation {
    condition     = contains(["sqlite", "vertex_ai", "in_memory"], var.session_backend)
    error_message = "session_backend must be one of: sqlite, vertex_ai, in_memory."
  }
}

variable "memory_backend" {
  description = "Voyager Concierge memory persistence backend ('sqlite', 'vertex_ai', or 'in_memory')."
  type        = string
  default     = "vertex_ai"

  validation {
    condition     = contains(["sqlite", "vertex_ai", "in_memory"], var.memory_backend)
    error_message = "memory_backend must be one of: sqlite, vertex_ai, in_memory."
  }
}

variable "log_level" {
  description = "Structured application log level."
  type        = string
  default     = "INFO"

  validation {
    condition     = contains(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], var.log_level)
    error_message = "log_level must be one of: DEBUG, INFO, WARNING, ERROR, CRITICAL."
  }
}

variable "cloud_run_ingress" {
  description = "Ingress traffic setting for the Cloud Run v2 service."
  type        = string
  default     = "INGRESS_TRAFFIC_ALL"

  validation {
    condition = contains(
      [
        "INGRESS_TRAFFIC_ALL",
        "INGRESS_TRAFFIC_INTERNAL_ONLY",
        "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER",
      ],
      var.cloud_run_ingress,
    )
    error_message = "cloud_run_ingress must be a valid Cloud Run v2 ingress value."
  }
}

variable "min_instances" {
  description = "Minimum number of warm Cloud Run container instances."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum number of Cloud Run container instances."
  type        = number
  default     = 5
}

variable "container_concurrency" {
  description = "Maximum concurrent requests per Cloud Run container instance."
  type        = number
  default     = 20
}

variable "container_cpu" {
  description = "CPU limit for the Cloud Run container."
  type        = string
  default     = "1"
}

variable "container_memory" {
  description = "Memory limit for the Cloud Run container."
  type        = string
  default     = "1Gi"
}

variable "request_timeout_seconds" {
  description = "Maximum Cloud Run request timeout in seconds."
  type        = number
  default     = 300
}

variable "deletion_protection" {
  description = "Whether Cloud Run deletion protection is enabled."
  type        = bool
  default     = false
}

variable "labels" {
  description = "Additional GCP resource labels merged onto provisioned resources."
  type        = map(string)
  default     = {}
}
