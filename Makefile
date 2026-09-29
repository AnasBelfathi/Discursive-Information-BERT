.PHONY: install nltk smoke test clean

install:
	pip install -e .

nltk:
	python -m dalm.setup_nltk

smoke:
	bash scripts/local/smoke.sh

test:
	python -m pytest -q tests/

clean:
	rm -rf cache_dir checkpoints logs data/rr_debug corpus_debug
	find . -name '__pycache__' -type d -exec rm -rf {} +
