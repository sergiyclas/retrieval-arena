.PHONY: install test lint bench bench-smoke report baseline check clean

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	ruff check .

bench:
	python -m arena.runner --datasets scifact nfcorpus

bench-smoke:
	python -m arena.runner --datasets scifact --strategies bm25 dense hybrid-rrf --smoke

report:
	python -m arena.report

baseline:
	python -m arena.regression --update

check:
	python -m arena.regression

clean:
	rm -rf .cache
