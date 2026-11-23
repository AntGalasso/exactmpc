PYTHON ?= .venv/bin/python

.PHONY: test smoke h1
test:
	PYTHONPATH=src $(PYTHON) -m pytest -q
smoke:
	PYTHONPATH=src $(PYTHON) experiments/h3_planner_vs_scheduling.py --points 20 --no-plot
	PYTHONPATH=src $(PYTHON) experiments/h4_safety_by_construction.py --samples 50
	PYTHONPATH=src $(PYTHON) experiments/h6_pruning.py --samples 100
	PYTHONPATH=src $(PYTHON) experiments/h2_training_through_layers.py --samples 16 --epochs 3
h1:
	PYTHONPATH=src $(PYTHON) experiments/h1_certificates.py --samples 2000