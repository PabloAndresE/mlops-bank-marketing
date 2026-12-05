PY := .venv/bin/python
RAW := data/raw/unzipped/ba/bank-additional/bank-additional-full.csv

.PHONY: all setup data train seeds select predict test ui bundle clean

all: data train select predict

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.txt

# Downloads from UCI and verifies the checksum the reported runs were produced with.
data: $(RAW)
$(RAW):
	mkdir -p data/raw
	curl -sSL -o data/raw/bank+marketing.zip \
		"https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
	unzip -o -q data/raw/bank+marketing.zip -d data/raw/unzipped
	unzip -o -q data/raw/unzipped/bank-additional.zip -d data/raw/unzipped/ba
	@echo "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8  $(RAW)" \
		| shasum -a 256 -c -

# 28 runs: 7 configurations x {temporal, random} x {full, nomacro}
train: data
	$(PY) -m src.train --split temporal
	$(PY) -m src.train --split temporal --drop-macro
	$(PY) -m src.train --split random
	$(PY) -m src.train --split random --drop-macro

select:
	$(PY) -m src.select

seeds: data
	$(PY) -m src.seed_sweep --seeds 42 43 44 45 46

predict:
	$(PY) -m src.predict

# Depends on `data`: the suite asserts properties of the real dataset (leakage controls,
# collision rates, split ordering), so it cannot run against nothing.
test: data
	$(PY) -m pytest -q tests/

ui:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000

# Browse the committed tracking database from a fresh clone, no training required.
ui-committed:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow_tracking.db --port 5000

bundle:
	$(PY) -m src.export_tracking

clean:
	rm -rf mlruns.db mlartifacts mlruns artifacts exports
