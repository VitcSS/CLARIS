PYTHON ?= python3

.PHONY: help test paper1 paper2 all clean-artifacts clean-cache

help:
	@echo "Comandos disponiveis no CLARIS:"
	@echo "  make test            - Executa a suite de testes unitarios (pytest)"
	@echo "  make paper1          - Roda experimentos e exporta figuras/tabelas do Artigo 1 (XAI & Contratos)"
	@echo "  make paper2          - Roda experimentos e exporta figuras/tabelas do Artigo 2 (MLOps & Zonas FP/FN)"
	@echo "  make all             - Executa testes e gera artefatos de ambos os artigos"
	@echo "  make clean-artifacts - Remove figuras, tabelas e metricas geradas"
	@echo "  make clean-cache     - Limpa cache de splits processados em data/processed/"

test:
	PYTHONPATH=. $(PYTHON) -m pytest -v tests/test_error_zones.py tests/test_recourse_metrics.py

paper1:
	PYTHONPATH=. $(PYTHON) benchmarks/paper1_xai_contracts/run_paper1.py
	PYTHONPATH=. $(PYTHON) benchmarks/paper1_xai_contracts/export_paper1.py

paper2:
	PYTHONPATH=. $(PYTHON) benchmarks/paper2_mlops_error_zones/run_paper2.py
	PYTHONPATH=. $(PYTHON) benchmarks/paper2_mlops_error_zones/export_paper2.py

all: test paper1 paper2

clean-artifacts:
	rm -rf artifacts/paper1_xai_contracts/figures/* artifacts/paper1_xai_contracts/tables/* artifacts/paper1_xai_contracts/raw_metrics/*
	rm -rf artifacts/paper2_mlops_error_zones/figures/* artifacts/paper2_mlops_error_zones/tables/* artifacts/paper2_mlops_error_zones/raw_metrics/*

clean-cache:
	rm -rf data/processed/*