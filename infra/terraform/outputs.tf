output "cloud_run_service_url" {
  description = "HTTPS endpoint URI of the deployed Voyager Concierge Cloud Run v2 service."
  value       = google_cloud_run_v2_service.voyager.uri
}

output "runtime_service_account_email" {
  description = "Email address of the least-privilege Voyager Concierge runtime service account."
  value       = google_service_account.runtime.email
}

output "artifact_registry_repository_url" {
  description = "Docker image push URL prefix for the Artifact Registry repository."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}

output "staging_bucket_uri" {
  description = "gs:// URI of the Vertex AI Agent Engine staging bucket."
  value       = "gs://${google_storage_bucket.agent_engine_staging.name}"
}

output "google_api_key_secret_name" {
  description = "Full Secret Manager resource name for the Gemini API key container."
  value       = google_secret_manager_secret.google_api_key.name
}
