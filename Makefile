.PHONY: install test lint app bootstrap daily

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

# serve the dashboard from local files in data/published
app:
	PUBLISHED_SOURCE=local uvicorn ontario_demand.app.api:app --reload --port 8050

# build everything from scratch: about 40 minutes on a laptop
bootstrap:
	ontario-demand update --full
	ontario-demand previous-runs || true
	ontario-demand train
	ontario-demand backtest
	ontario-demand publish
	ontario-demand forecast
	ontario-demand score

daily:
	ontario-demand daily
