.PHONY: test lint check

test:
	pytest --cov=memristor_crossbar --cov-report=term-missing

lint:
	ruff check .

check: lint test
