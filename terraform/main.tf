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
  type    = string
  default = "ap-south-1"
}

resource "aws_ecs_cluster" "quant_cluster" {
  name = "mf-liquidity-cluster"
}

resource "aws_ecs_task_definition" "api_task" {
  family                   = "mf-liquidity-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "1024"
  memory                   = "2048"

  container_definitions = jsonencode([
    {
      name      = "microstructure-api"
      image     = "mf-liquidity-india/api:latest"
      essential = true
      portMappings = [
        {
          containerPort = 8000
          hostPort      = 8000
        }
      ]
      environment = [
        {
          name  = "VAULT_KEY"
          value = "<REDACTED_USE_SECRETS_MANAGER>"
        }
      ]
    }
  ])
}
