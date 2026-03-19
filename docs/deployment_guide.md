# Deployment Guide

This guide covers deploying the E-Commerce Customer Intelligence System to AWS using Terraform and Docker.

## Architecture
- **Compute:** AWS ECS Fargate
- **Load Balancing:** Application Load Balancer (ALB)
- **Container Registry:** Amazon ECR
- **Storage for Models:** Amazon S3
- **Database:** RDS PostgreSQL (for future feature store)

## Prerequisites
1. [AWS CLI](https://aws.amazon.com/cli/) installed and configured (`aws configure`).
2. [Terraform](https://www.terraform.io/) >= 1.6 installed.
3. [Docker](https://www.docker.com/) installed.

## 1. Initialise Infrastructure (Terraform)

All Infrastructure as Code is located in `infrastructure/terraform/`.

```bash
cd infrastructure/terraform

# 1. Provide an S3 bucket in main.tf for your remote state (or comment out backend for local testing)

# 2. Initialize Terraform
terraform init

# 3. View the execution plan
terraform plan

# 4. Apply the infrastructure
terraform apply
```
> **Output:** Take note of `alb_dns_name` and `ecr_repository_url`.

## 2. Deploy the System

You can run the deployment script to build the Docker image and push it to your new ECS service:

```bash
# Export the ECR registry you got from Terraform outputs
export AWS_ECR_REGISTRY="your_account_id.dkr.ecr.your_region.amazonaws.com"

# Run the deploy script
bash scripts/deploy.sh
```

## 3. GitHub Actions (CI/CD)

The project includes pre-configured GitHub Actions:
- `.github/workflows/ci.yml`: Runs on pull requests to run `lint`, `pytest`, and `Bandit` security scans.
- `.github/workflows/cd.yml`: Runs on pushes to `main` branch. Builds the image, pushes to ECR, and creates a new ECS Fargate deployment.

**Required GitHub Secrets:**
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `CODECOV_TOKEN` (optional, for test coverage reports)

## 4. Local Deployment (Docker Compose)

For local testing, use the included Docker Compose file which runs the FastAPI backend, Streamlit dashboard, and a PostgreSQL database.

```bash
# Build and start services
docker-compose up -d

# Check logs
docker-compose logs -f

# Shut down
docker-compose down
```
- API is available at `http://localhost:8000`.
- Dashboard is available at `http://localhost:8501`.
