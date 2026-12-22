output "readonly_role_arn" {
  value = aws_iam_role.cost_guard_readonly.arn
}

output "daily_sync_rule_arn" {
  value = aws_cloudwatch_event_rule.daily_sync.arn
}
