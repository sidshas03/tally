.PHONY: setup data build eval plots test serve all

setup:            ## create .venv and install
	uv sync

data:             ## download raw sources (Olist from Kaggle, Berka via web.archive.org, BCB open data)
	./scripts/fetch_data.sh

build:            ## derive ledger + settlement feed from raw files
	uv run tally build

eval:             ## train, calibrate, route, write reports/report.json
	uv run tally eval

plots:
	uv run python scripts/make_plots.py reports

test:
	uv run pytest -q

serve:
	uv run tally serve

all: build eval plots test
