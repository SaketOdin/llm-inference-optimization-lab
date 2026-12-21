.PHONY: install lint test test-ml smoke bench gate cost serve loadtest

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[ml,dev]"

lint:
	ruff check . && ruff format --check lio tests scripts && mypy lio tests

test:
	pytest -q -m "not ml"

test-ml:
	pytest -q -m ml

smoke:  ## what CI runs (tiny model)
	lio bench --suite configs/suites/smoke.yaml --out reports/smoke
	lio gate --report-dir reports/smoke --require quantization batching kv_cache speculative context --require-charts

bench:  ## the real CPU benchmark (~18 min on the author's laptop)
	lio bench --suite configs/suites/cpu.yaml --out reports/cpu
	lio gate --report-dir reports/cpu --require quantization batching kv_cache speculative context

cost:
	lio cost --report reports/cpu/report.json

serve:
	LIO_SERVE_ENGINE=hf LIO_SERVE_PRECISION=bf16 uvicorn lio.main:app

loadtest:
	python scripts/loadtest.py --concurrency 2 --requests 3
