# Session risk scoring. Run `make help` for the list of targets.
# Prerequisites: Docker with the compose plugin (docker compose v2), and make.

SHELL := /bin/bash
COMPOSE := docker compose
export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)

.DEFAULT_GOAL := help
.PHONY: help build run up replay wait report logs status down clean train test

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-10s %s\n", $$1, $$2}'

build: ## Build the pipeline image
	$(COMPOSE) build

run: build clean up replay wait ## From a clean state: start everything, replay the stream, wait, print the results

up: ## Start Redis and the scorer in the background
	@mkdir -p output
	$(COMPOSE) up -d redis scorer

replay: ## Replay data/stream_sessions.csv into the stream (REPLAY_RATE=records/s, 0 = max)
	@mkdir -p output
	$(COMPOSE) run --rm producer

wait: ## Wait until every replayed session is scored, then write output/scored.csv
	$(COMPOSE) run --rm --no-deps scorer python -m sessionrisk.report --wait

report: ## Summarise what has been scored so far and write output/scored.csv
	$(COMPOSE) run --rm --no-deps scorer python -m sessionrisk.report

logs: ## Follow the scorer logs
	$(COMPOSE) logs -f scorer

status: ## Show containers, stream length and consumer-group lag
	$(COMPOSE) ps
	@$(COMPOSE) exec redis redis-cli XLEN sessions | sed 's/^/stream length: /'
	@$(COMPOSE) exec redis redis-cli XINFO GROUPS sessions

down: ## Stop the pipeline (keeps the stream and the output)
	$(COMPOSE) down

clean: ## Stop the pipeline and delete the stream, offsets and output
	$(COMPOSE) down -v
	rm -rf output

# Training and tests run in the same pinned image as the pipeline, with the
# repository mounted, so they need nothing but Docker on the host.
DEV_RUN := docker run --rm -v "$(CURDIR)":/repo -w /repo -u "$(HOST_UID):$(HOST_GID)" \
	-e HOME=/tmp -e PYTHONPATH=/repo/src -e PIP_DISABLE_PIP_VERSION_CHECK=1 python:3.12.16-slim-bookworm

train: ## Retrain both tiers, rewrite models/ and reports/evaluation.md (~2 min)
	$(DEV_RUN) sh -c 'pip install -q --user -r requirements.txt && python -m sessionrisk.train'

test: ## Run the unit tests
	$(DEV_RUN) sh -c 'pip install -q --user -r requirements-test.txt && python -m pytest -q tests'
