terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

resource "aws_iam_role" "cost_guard_readonly" {
  name = "${var.project_name}-readonly-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Principal = {
          AWS = var.trusted_principal_arn
        }
        Action = "sts:AssumeRole"
        Condition = {
          StringEquals = {
            "sts:ExternalId" = var.external_id
          }
        }
      }
    ]
  })
}

resource "aws_iam_role_policy" "cost_guard_readonly_policy" {
  name   = "${var.project_name}-readonly-policy"
  role   = aws_iam_role.cost_guard_readonly.id
  policy = file("${path.module}/../../cloud/iam_configuration/readonly_policy.json")
}

resource "aws_cloudwatch_event_rule" "daily_sync" {
  name                = "${var.project_name}-daily-sync"
  description         = "Daily trigger for Cloud Cost Guard usage and billing ingestion"
  schedule_expression = "rate(1 day)"
}
