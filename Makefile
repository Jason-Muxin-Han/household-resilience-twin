PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
export OMP_NUM_THREADS ?= 1
export OPENBLAS_NUM_THREADS ?= 1
export MKL_NUM_THREADS ?= 1

.PHONY: install test audit smoke reproduce figures report clean

install:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

audit:
	$(PYTHON) -m resilience_twin audit

smoke:
	$(PYTHON) -m resilience_twin all --mode quick

reproduce:
	$(PYTHON) -m resilience_twin all --mode full

figures:
	$(PYTHON) -m resilience_twin figures

report:
	$(PYTHON) -m resilience_twin report

clean:
	rm -rf .pytest_cache build dist src/*.egg-info results/cache
