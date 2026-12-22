variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "trusted_principal_arn" {
  type        = string
  description = "IAM principal allowed to assume the Cloud Cost Guard read-only role"
}

variable "external_id" {
  type        = string
  description = "Shared external ID preventing confused-deputy STS AssumeRole access"
  sensitive   = true
}

variable "project_name" {
  type    = string
  default = "cloud-cost-guard"
}
