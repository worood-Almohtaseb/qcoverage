# One command per step. `make all` rebuilds every table and figure from data/raw/.
PY ?= python3
RUN = $(PY) -m qcoverage

.PHONY: install test lint audit evaluate coverage entropy bootstrap models figures all clean

install:            ## install the package and development tools
	$(PY) -m pip install -e ".[dev]"

test:               ## run the verification suite with code-coverage report
	$(PY) -m pytest --cov=qcoverage --cov-report=term-missing

lint:               ## style and type checks
	ruff check src tests
	mypy src

audit:     ; $(RUN) audit       ## step 0: data contract + Table 3 reproduction
evaluate:  ; $(RUN) evaluate    ## step 1: revised Table 4
coverage:  ; $(RUN) coverage    ## step 2: Task 1
entropy:   ; $(RUN) entropy     ## step 3: Task 2
bootstrap: ; $(RUN) bootstrap   ## step 4: Task 4
models:    ; $(RUN) models      ## step 5: Task 3
figures:   ; $(RUN) figures && $(PY) scripts/framework_figure_pipeline.py outputs/figures && $(PY) scripts/fig4_cumulative_gaps.py

all: test   ## tests first, then the full pipeline (stops if the audit fails)
	$(RUN) all
	$(PY) scripts/framework_figure_pipeline.py outputs/figures
	$(PY) scripts/fig4_cumulative_gaps.py

clean:
	rm -rf outputs .pytest_cache .coverage
