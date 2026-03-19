#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
# deploy.sh — Build Docker image and deploy to AWS ECS Fargate
# Usage: bash scripts/deploy.sh [image-tag]
# ══════════════════════════════════════════════════════════════════════
set -euo pipefail

# ─── Config ─────────────────────────────────────────────────────────
AWS_REGION="${AWS_DEFAULT_REGION:-ap-south-1}"
ECR_REGISTRY="${AWS_ECR_REGISTRY}"
ECR_REPO="${AWS_ECR_REPOSITORY:-ecommerce-api}"
ECS_CLUSTER="${ECS_CLUSTER:-ecommerce-ci-cluster}"
ECS_SERVICE="${ECS_SERVICE:-ecommerce-ci-api-service}"
IMAGE_TAG="${1:-$(git rev-parse --short HEAD)}"
FULL_IMAGE="${ECR_REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"

echo "╔══════════════════════════════════════════════════╗"
echo "║  E-Commerce Intelligence — AWS Deploy            ║"
echo "║  Image: ${FULL_IMAGE}"
echo "╚══════════════════════════════════════════════════╝"

# ─── 1. Authenticate to ECR ─────────────────────────────────────────
echo -e "\n[1/4] Authenticating with ECR..."
aws ecr get-login-password --region "${AWS_REGION}" | \
  docker login --username AWS --password-stdin "${ECR_REGISTRY}"
echo "✅ ECR auth successful"

# ─── 2. Build Docker image ──────────────────────────────────────────
echo -e "\n[2/4] Building Docker image..."
docker build \
  --platform linux/amd64 \
  -t "${FULL_IMAGE}" \
  -t "${ECR_REGISTRY}/${ECR_REPO}:latest" \
  --build-arg APP_ENV=production \
  .
echo "✅ Build complete: ${FULL_IMAGE}"

# ─── 3. Push to ECR ─────────────────────────────────────────────────
echo -e "\n[3/4] Pushing to ECR..."
docker push "${FULL_IMAGE}"
docker push "${ECR_REGISTRY}/${ECR_REPO}:latest"
echo "✅ Push complete"

# ─── 4. Update ECS service ──────────────────────────────────────────
echo -e "\n[4/4] Updating ECS service..."
aws ecs update-service \
  --cluster "${ECS_CLUSTER}" \
  --service "${ECS_SERVICE}" \
  --force-new-deployment \
  --region "${AWS_REGION}" \
  --output json | jq '.service.serviceName, .service.status'

echo -e "\n🚀 Deployment triggered! Waiting for service stability..."
aws ecs wait services-stable \
  --cluster "${ECS_CLUSTER}" \
  --services "${ECS_SERVICE}" \
  --region "${AWS_REGION}"

echo -e "\n✅ Deployment successful!"
echo "   Cluster : ${ECS_CLUSTER}"
echo "   Service : ${ECS_SERVICE}"
echo "   Image   : ${FULL_IMAGE}"
