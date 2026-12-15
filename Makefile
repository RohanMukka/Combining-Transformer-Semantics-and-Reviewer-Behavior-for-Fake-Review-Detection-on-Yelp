PY ?= python

.PHONY: install test verify tables data experiments graph figures reproduce docker

install:            ## CPU-only install
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements-dev.txt

test:               ## unit tests
	$(PY) -m pytest -q

verify:             ## every number in the paper against the metrics files
	$(PY) -m src.verify_paper_numbers

tables:             ## regenerate paper/tables/*.tex from results/metrics
	$(PY) -m src.make_tables

data:               ## integrity audit + trusted review table
	$(PY) -m src.build_real_dataset

experiments: data   ## both splits x both feature regimes (~1 h on 4 cores)
	$(PY) -m src.run_real_experiments --folds 5 --group-by product
	$(PY) -m src.run_real_experiments --folds 5 --group-by user
	$(PY) -m src.run_real_experiments --folds 5 --group-by product --features transductive
	$(PY) -m src.run_real_experiments --folds 5 --group-by user    --features transductive

graph: data         ## GNN and the degree control
	$(PY) -m src.graph_gnn      --folds 5 --group-by product
	$(PY) -m src.graph_gnn      --folds 5 --group-by user
	$(PY) -m src.degree_control --folds 5 --group-by product

figures:
	$(PY) -m src.dump_fold_scores --fold 1 --group-by product
	$(PY) -m src.make_figures

reproduce: experiments graph figures tables verify

docker:
	docker build -t reviewguard .
	docker run --rm reviewguard
