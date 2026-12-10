.PHONY: install test ingest eval demo
install:
	pip install -e ".[dev]"
test:
	pytest
ingest:
	lcc ingest
eval:
	python -m eval.run_eval --out eval/results.json
demo:
	bash scripts/record_demo.sh
