terraform {
  required_version = ">= 1.5.0"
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

variable "aws_region" {
  type        = string
  description = "AWS region for ECS Fargate deployment."
  default     = "ap-south-1"
}

variable "environment" {
  type        = string
  description = "Deployment environment label (e.g., staging, production)."
  default     = "production"
}

variable "container_image" {
  type        = string
  description = "Container image URI for the microstructure analytics API."
  default     = "mf-liquidity-india/api:latest"
}

variable "ecs_execution_role_arn" {
  type        = string
  description = "IAM execution role ARN granted secretsmanager:GetSecretValue permissions."
}

variable "vault_key_secret_arn" {
  type        = string
  description = "Optional existing AWS Secrets Manager ARN holding VAULT_KEY. If empty, references the managed secret resource."
  default     = ""
}

resource "aws_secretsmanager_secret" "vault_key" {
  name                    = "mf-liquidity-india/${var.environment}/vault-key"
  description             = "AES-256 Fernet key for transient in-memory Parquet vault (secret value populated out-of-band)."
  recovery_window_in_days = 7
}

resource "aws_ecs_cluster" "quant_cluster" {
  name = "mf-liquidity-cluster-${var.environment}"
}

resource "aws_ecs_task_definition" "api_task" {
  family                   = "mf-liquidity-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "1024"
  memory                   = "2048"
  execution_role_arn       = var.ecs_execution_role_arn

  container_definitions = jsonencode([
    {
      name      = "microstructure-api"
      image     = var.container_image
      essential = true
      portMappings = [
        {
          containerPort = 8000
          hostPort      = 8000
        }
      ]
      secrets = [
        {
          name      = "VAULT_KEY"
          valueFrom = var.vault_key_secret_arn != "" ? var.vault_key_secret_arn : aws_secretsmanager_secret.vault_key.arn
        }
      ]
    }
  ])
}
