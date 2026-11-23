.PHONY: test smoke h1
test:
	PYTHONPATH=src python3 -m pytest -q
smoke:
	PYTHONPATH=src python3 experiments/h3_planner_vs_scheduling.py --points 20 --no-plot
	PYTHONPATH=src python3 experiments/h4_safety_by_construction.py --samples 50
	PYTHONPATH=src python3 experiments/h6_pruning.py --samples 100
	PYTHONPATH=src python3 experiments/h2_training_through_layers.py --samples 16 --epochs 3
h1:
	PYTHONPATH=src python3 experiments/h1_certificates.py --samples 2000