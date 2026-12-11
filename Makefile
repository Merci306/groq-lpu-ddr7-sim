PYTHONPATH := src
PYTHON ?= python3

.PHONY: help test bench trace dump-asm clean

help:
	@echo "Available targets:"
	@echo "  make test      - Run unit and end-to-end hardware/compiler test suite"
	@echo "  make bench     - Run Decode (B=1) & Micro-Batch (B=8) -O0 vs -O2 benchmarks"
	@echo "  make trace     - Export Chrome/Perfetto timeline JSON and print ASCII Gantt chart"
	@echo "  make dump-asm  - Dump compiled 6-slot VLIW lockstep assembly (.lpu.asm)"
	@echo "  make clean     - Remove __pycache__ and generated trace/assembly outputs"

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m lpu_ddr7 bench

trace:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m lpu_ddr7 trace --batch 8 --opt 2 --export outputs/swiglu_o2.trace.json

dump-asm:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m lpu_ddr7 dump-asm --batch 8 --opt 2 --out outputs/swiglu_o2.lpu.asm

clean:
	rm -rf outputs build dist src/*.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
