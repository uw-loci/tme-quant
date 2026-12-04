# Makefile for tme-quant
# Convenience commands for common tasks. The repository holds several
# independently built projects (pycurvelets-core and the backends);
# there is no project at the root, so targets loop over PROJECTS and use the
# shared .venv that bin/install.sh creates.

.PHONY: help setup check-venv test check clean wheel sdist dist

PROJECTS := pycurvelets-core pycurvelets-fdct pycurvelets-udct
VENV_PYTHON := $(if $(wildcard $(CURDIR)/.venv/Scripts/python.exe),$(CURDIR)/.venv/Scripts/python.exe,$(CURDIR)/.venv/bin/python)
PYTHON ?= $(VENV_PYTHON)
DIST_DIR := dist

help:
	@echo "tme-quant Makefile Commands"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make setup        - Install core + UDCT; also FDCT if CurveLab is in ../utils/ (bin/install.sh)"
	@echo ""
	@echo "Development:"
	@echo "  make test         - Run each project's test suite"
	@echo "  make check        - Run linting"
	@echo "  make clean        - Clean build artifacts"
	@echo ""
	@echo "Packaging (see README.md 'Wheel vs sdist'), output in $(DIST_DIR)/:"
	@echo "  make wheel        - Build a wheel per project"
	@echo "  make sdist        - Build a source dist per project"
	@echo "  make dist         - Both"
	@echo ""
	@echo "Projects: $(PROJECTS)"

setup:
	@echo "Running automated installation..."
	bash bin/install.sh

check-venv:
	@if ! command -v "$(PYTHON)" >/dev/null 2>&1; then \
		echo "Error: Python environment not found at $(PYTHON)." >&2; \
		echo "Run 'make setup' (or 'bash bin/install.sh') first." >&2; \
		exit 1; \
	fi

test: check-venv
	@set -e; for project in $(PROJECTS); do \
		echo "== pytest $$project"; \
		rc=0; (cd $$project && $(PYTHON) -m pytest -v) || rc=$$?; \
		if [ "$$rc" -eq 5 ] && [ "$$project" = "pycurvelets-fdct" ]; then \
			echo "== $$project tests skipped (optional FDCT backend not installed)"; \
		elif [ "$$rc" -ne 0 ]; then \
			exit "$$rc"; \
		fi; \
	done

check: check-venv
	$(PYTHON) -m ruff check $(PROJECTS)

wheel: check-venv
	@set -e; for project in $(PROJECTS); do \
		$(PYTHON) -m build --wheel --outdir $(DIST_DIR) $$project; \
	done

sdist: check-venv
	@set -e; for project in $(PROJECTS); do \
		$(PYTHON) -m build --sdist --outdir $(DIST_DIR) $$project; \
	done

dist: sdist wheel

clean:
	rm -rf $(DIST_DIR) build/ */build/ */*.egg-info */src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache */.pytest_cache .coverage htmlcov
