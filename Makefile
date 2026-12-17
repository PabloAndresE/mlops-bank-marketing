PY := .venv/bin/python
RAW := data/raw/unzipped/ba/bank-additional/bank-additional-full.csv

IMAGE := bank-marketing-api
TAG    := 1.0.0
CONTAINER := bm-api

.PHONY: all setup data train seeds select predict test ui ui-committed bundle clean \
        contract release verify verify-recovered serve docker-build docker-run \
        docker-verify docker-stop

all: data train select predict

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.txt
	uv pip install --python $(PY) -r requirements-service.txt

# Downloads from UCI and verifies the SHA-256 the reported runs were produced with.
# Delegates to the DVC stage so there is one definition of how the data is obtained.
data: $(RAW)
$(RAW):
	$(PY) -m src.fetch_data

# 28 runs: 7 configurations x {temporal, random} x {full, nomacro}
# The selection protocol first (random/full, as taught in the course), then the three
# contrast arms that the comparison table and DECISIONS.md report against it.
train: data
	$(PY) -m src.train --split random
	$(PY) -m src.train --split random --drop-macro
	$(PY) -m src.train --split temporal
	$(PY) -m src.train --split temporal --drop-macro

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

# --- model release and lineage -----------------------------------------------------
contract:
	$(PY) -m src.contract

release:
	$(PY) -m src.release

verify:
	$(PY) -m src.release --verify

# Recovers the model from the MLflow registry and verifies THAT copy, which is the check
# the brief asks for: the local file proves nothing about what the published URI serves.
verify-recovered:
	$(PY) -m src.release --verify-recovered

# --- service -----------------------------------------------------------------------
serve:
	.venv/bin/uvicorn service.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t $(IMAGE):$(TAG) -t $(IMAGE):latest .

docker-run: docker-build
	-docker rm -f $(CONTAINER) 2>/dev/null
	docker run -d --name $(CONTAINER) -p 8000:8000 $(IMAGE):$(TAG)
	@echo "waiting for the container to report healthy..."
	@for i in $$(seq 1 30); do \
		s=$$(docker inspect --format='{{.State.Health.Status}}' $(CONTAINER) 2>/dev/null); \
		[ "$$s" = "healthy" ] && break; sleep 2; \
	done; \
	echo "health: $$(docker inspect --format='{{.State.Health.Status}}' $(CONTAINER))"

# Runs the container and regenerates reports/EVIDENCIA_INFERENCIA.md from live responses.
docker-verify: docker-run
	$(PY) -m src.evidence

docker-stop:
	-docker rm -f $(CONTAINER)

clean:
	rm -rf mlruns.db mlartifacts mlruns artifacts exports
