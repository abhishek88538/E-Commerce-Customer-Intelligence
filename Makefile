# ═══════════════════════════════════════════════════════════════════════════════
# Makefile — AI-Powered E-Commerce Customer Intelligence System
# ═══════════════════════════════════════════════════════════════════════════════

.PHONY: help install install-dev clean lint format test test-unit test-integration \
        train api dashboard docker-build docker-up docker-down deploy docs

# ─── Settings ──────────────────────────────────────────────────────────────────
PYTHON       := python
PIP          := pip
PYTEST       := pytest
APP_NAME     := ecommerce-api
DOCKER_IMAGE := ecommerce-customer-intelligence
PORT_API     := 8000
PORT_DASH    := 8501

# ─── Colors ────────────────────────────────────────────────────────────────────
GREEN  := \033[0;32m
YELLOW := \033[0;33m
CYAN   := \033[0;36m
RESET  := \033[0m

## help: Show this help message
help:
	@echo "$(CYAN)╔══════════════════════════════════════════════════════════════╗$(RESET)"
	@echo "$(CYAN)║   AI-Powered E-Commerce Customer Intelligence System         ║$(RESET)"
	@echo "$(CYAN)╚══════════════════════════════════════════════════════════════╝$(RESET)"
	@grep -E '^## [a-zA-Z_-]+:' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  $(GREEN)%-20s$(RESET) %s\n", $$1, $$2}'

# ─── Installation ──────────────────────────────────────────────────────────────
## install: Install production dependencies
install:
	@echo "$(YELLOW)Installing production dependencies...$(RESET)"
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

## install-dev: Install all development dependencies
install-dev:
	@echo "$(YELLOW)Installing development dependencies...$(RESET)"
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt
	pre-commit install

## setup: Full project setup (create dirs, install deps, download data)
setup: install-dev
	@echo "$(YELLOW)Setting up project...$(RESET)"
	mkdir -p data/raw data/processed data/interim data/external
	mkdir -p models logs reports/figures
	cp -n .env.example .env || true
	@echo "$(GREEN)✓ Setup complete! Edit .env with your credentials.$(RESET)"

# ─── Data ──────────────────────────────────────────────────────────────────────
## download-data: Download datasets from Kaggle
download-data:
	@echo "$(YELLOW)Downloading datasets from Kaggle...$(RESET)"
	$(PYTHON) scripts/download_data.py

## preprocess: Run data preprocessing pipeline
preprocess:
	@echo "$(YELLOW)Running preprocessing pipeline...$(RESET)"
	$(PYTHON) -c "from src.data.data_preprocessor import DataPreprocessor; DataPreprocessor().run()"

# ─── Training ──────────────────────────────────────────────────────────────────
## train: Run full model training pipeline
train:
	@echo "$(YELLOW)Starting model training pipeline...$(RESET)"
	$(PYTHON) scripts/train_pipeline.py

## train-churn: Train only churn prediction model
train-churn:
	$(PYTHON) -c "from src.models.churn_predictor import ChurnPredictor; ChurnPredictor().run_training()"

## train-recommender: Train only recommender system
train-recommender:
	$(PYTHON) -c "from src.models.recommender import RecommenderEngine; RecommenderEngine().run_training()"

# ─── Code Quality ──────────────────────────────────────────────────────────────
## lint: Run all linters
lint:
	@echo "$(YELLOW)Running linters...$(RESET)"
	ruff check src/ scripts/ dashboard/
	mypy src/ --ignore-missing-imports
	flake8 src/ scripts/ --max-line-length=100

## format: Auto-format code
format:
	@echo "$(YELLOW)Formatting code...$(RESET)"
	black src/ scripts/ dashboard/ tests/
	isort src/ scripts/ dashboard/ tests/

## check: Run lint + format check (CI mode)
check: lint
	black --check src/ scripts/ dashboard/
	isort --check-only src/ scripts/ dashboard/

# ─── Testing ───────────────────────────────────────────────────────────────────
## test: Run all tests with coverage
test:
	@echo "$(YELLOW)Running tests...$(RESET)"
	$(PYTEST) tests/ -v --cov=src --cov-report=term-missing --cov-report=html

## test-unit: Run only unit tests
test-unit:
	$(PYTEST) tests/unit/ -v -m unit

## test-integration: Run integration tests (requires running services)
test-integration:
	$(PYTEST) tests/integration/ -v -m integration

## test-fast: Run tests without coverage (faster)
test-fast:
	$(PYTEST) tests/unit/ -v --no-cov

# ─── API ───────────────────────────────────────────────────────────────────────
## api: Start FastAPI server in development mode
api:
	@echo "$(GREEN)Starting FastAPI at http://localhost:$(PORT_API)$(RESET)"
	@echo "$(GREEN)Swagger UI at http://localhost:$(PORT_API)/docs$(RESET)"
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port $(PORT_API)

## api-prod: Start FastAPI in production mode
api-prod:
	uvicorn src.api.main:app --host 0.0.0.0 --port $(PORT_API) --workers 4

# ─── Dashboard ─────────────────────────────────────────────────────────────────
## dashboard: Start Streamlit dashboard
dashboard:
	@echo "$(GREEN)Starting Streamlit dashboard at http://localhost:$(PORT_DASH)$(RESET)"
	streamlit run dashboard/app.py --server.port $(PORT_DASH) --server.address 0.0.0.0

# ─── Docker ────────────────────────────────────────────────────────────────────
## docker-build: Build Docker image
docker-build:
	@echo "$(YELLOW)Building Docker image...$(RESET)"
	docker build -t $(DOCKER_IMAGE):latest .

## docker-up: Start all services with Docker Compose
docker-up:
	@echo "$(GREEN)Starting all services...$(RESET)"
	docker-compose up -d
	@echo "$(GREEN)✓ API:       http://localhost:$(PORT_API)$(RESET)"
	@echo "$(GREEN)✓ Dashboard: http://localhost:$(PORT_DASH)$(RESET)"
	@echo "$(GREEN)✓ Docs:      http://localhost:$(PORT_API)/docs$(RESET)"

## docker-down: Stop all services
docker-down:
	docker-compose down

## docker-logs: Show container logs
docker-logs:
	docker-compose logs -f

# ─── AWS Deployment ────────────────────────────────────────────────────────────
## deploy: Deploy to AWS (build → push ECR → update ECS)
deploy:
	@echo "$(YELLOW)Deploying to AWS...$(RESET)"
	bash scripts/deploy.sh

## tf-init: Initialize Terraform
tf-init:
	cd infrastructure/terraform && terraform init

## tf-plan: Show Terraform plan
tf-plan:
	cd infrastructure/terraform && terraform plan

## tf-apply: Apply Terraform infrastructure
tf-apply:
	cd infrastructure/terraform && terraform apply -auto-approve

## tf-destroy: Destroy Terraform infrastructure
tf-destroy:
	cd infrastructure/terraform && terraform destroy

# ─── Documentation ─────────────────────────────────────────────────────────────
## docs: Serve documentation locally
docs:
	mkdocs serve

## docs-build: Build static documentation
docs-build:
	mkdocs build

# ─── Cleanup ───────────────────────────────────────────────────────────────────
## clean: Remove build artifacts and cache files
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name ".mypy_cache" -delete
	find . -type d -name "htmlcov" -delete
	find . -name ".coverage" -delete
	@echo "$(GREEN)✓ Cleaned$(RESET)"

## clean-models: Remove all trained model files
clean-models:
	rm -rf models/*.joblib models/*.pkl
	@echo "$(GREEN)✓ Models cleaned$(RESET)"
