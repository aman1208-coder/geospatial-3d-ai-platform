# ==============================================================================
# Monorepo Helper Makefile
# Intelligent Geospatial Mapping, 3DGS, CV & Predictive Routing Platform
# ==============================================================================

COMPOSE_FILE := infra/docker/docker-compose.yml
ENV_FILE := $(wildcard .env)
ifeq ($(strip $(ENV_FILE)),)
	ENV_FLAG := --env-file .env.example
else
	ENV_FLAG := --env-file .env
endif

PYTHON_SERVICES := services/api-gateway services/workers-3dgs services/inference-cv services/ml-routing services/mcp-agent

.PHONY: help up up-phase1 up-infra down build logs migrate-sql migrate seed-demo demo test lint clean

help: ## Show available monorepo commands
	@echo "Available targets:"
	@echo "  make up-phase1   - Start Phase 1 stack (PostGIS, ES, Redis, API Gateway, Frontend)"
	@echo "  make up-infra    - Start backing stores only (PostGIS, ES, Redis, MinIO)"
	@echo "  make up          - Start all containers across monorepo"
	@echo "  make demo        - Boot full stack, migrate DB, and seed Bengaluru demo data"
	@echo "  make seed-demo   - Seed demo features, ML champion model, and RAG docs"
	@echo "  make down        - Stop and remove running containers"
	@echo "  make migrate-sql - Preview Alembic SQL migration offline without connecting to DB"
	@echo "  make migrate     - Apply Alembic migrations to local development PostGIS"
	@echo "  make test        - Run unit tests across Python services and frontend"
	@echo "  make lint        - Run Ruff and ESLint/tsc across monorepo"

up: ## Start full stack via Docker Compose
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) up -d

up-phase1: ## Start CPU-only Phase 1 stack (PostGIS, Elasticsearch, Redis, API Gateway, Frontend)
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) up -d postgis elasticsearch redis api-gateway frontend

up-infra: ## Start local PostGIS, Elasticsearch, Redis, and MinIO only
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) up -d postgis elasticsearch redis minio

down: ## Stop all Docker Compose services
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) down

build: ## Build Docker images for all monorepo services
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) build

logs: ## Tail logs across Docker Compose stack
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) logs -f

migrate-sql: ## Render Phase 1 Alembic SQL offline (safe, read-only)
	cd services/api-gateway && python -m alembic upgrade head --sql

migrate: ## Run Alembic upgrade head against local development PostGIS
	cd services/api-gateway && python -m alembic upgrade head

seed-demo: ## Seed demo Bengaluru features, ML champion, and RAG index
	python scripts/generate_demo_assets.py --check
	python scripts/seed_demo.py

demo: up migrate seed-demo ## Boot full stack, apply migrations, and seed demo environment

test: ## Run unit test suites across all services and frontend
	@for svc in $(PYTHON_SERVICES); do \
		echo "==> Testing $$svc"; \
		if [ -x "$$svc/.venv/bin/python" ]; then \
			(cd $$svc && ./.venv/bin/python -m pytest -q); \
		elif [ -f "$$svc/.venv/Scripts/python.exe" ]; then \
			(cd $$svc && ./.venv/Scripts/python.exe -m pytest -q); \
		else \
			(cd $$svc && python -m pytest -q); \
		fi; \
	done
	@echo "==> Running Vitest & Typecheck in apps/frontend"
	npm --prefix apps/frontend test
	npm --prefix apps/frontend run typecheck

lint: ## Run Ruff and ESLint across monorepo
	@for svc in $(PYTHON_SERVICES); do \
		echo "==> Linting $$svc"; \
		if [ -x "$$svc/.venv/bin/python" ]; then \
			(cd $$svc && ./.venv/bin/python -m ruff check .); \
		elif [ -f "$$svc/.venv/Scripts/python.exe" ]; then \
			(cd $$svc && ./.venv/Scripts/python.exe -m ruff check .); \
		else \
			(cd $$svc && python -m ruff check .); \
		fi; \
	done
	@echo "==> Linting apps/frontend"
	npm --prefix apps/frontend run lint

clean: ## Stop containers and remove volumes
	docker compose $(ENV_FLAG) -f $(COMPOSE_FILE) down -v
