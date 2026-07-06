# AGENTS.md

Repository: trex2026-signalprocessing

Purpose
- Short overview of the repository and pointers for autonomous agents or collaborators.

Scope
- Implements classical and learned unrolling algorithms for sparse recovery and deconvolution: ISTA, Coordinate Descent (COD), Learned ISTA (LISTA), and Learned Coordinate Descent (LCoD).

Key files
- [trex2026-signalprocessing/ista/basic_ista/script.py](ista/basic_ista/script.py) — ISTA with explicit convolution matrix (demo and plots).
- [trex2026-signalprocessing/ista/ista_fns/script.py](ista/ista_fns/script.py) — ISTA using operator function handles (H and H^T).
- [trex2026-signalprocessing/cod/basic_cd/script.py](cod/basic_cd/script.py) — Cyclic coordinate descent with explicit matrix.
- [trex2026-signalprocessing/cod/cd_fns/script.py](cod/cd_fns/script.py) — COD using operator functions.
- [trex2026-signalprocessing/lista/lista_model.py](lista/lista_model.py) — PyTorch `LISTALayer` and `LISTANetwork` model definitions.
- [trex2026-signalprocessing/lista/script.py](lista/script.py) — Training and benchmarking script for LISTA.
- [trex2026-signalprocessing/lcod/lcod_model.py](lcod/lcod_model.py) — PyTorch `LCODLayer` and `LCODNetwork` model definitions.
- [trex2026-signalprocessing/lcod/lcod_script.py](lcod/lcod_script.py) — Training and benchmarking script for LCoD.


## Coding Policy

- **No CLI configuration arguments:** All `script.py` demo scripts in this repository must NOT accept command-line arguments for configuration. Keep hyperparameters and configuration inline in the scripts or centralized in a shared configuration module. This enforces a consistent code structure and makes automated agents' work predictable.
- **If configurability is required:** Instead of parsing CLI args, add or update a single shared config file (e.g., `config.yaml`) that scripts read during startup. Do not introduce `argparse` or similar argument parsing in demo scripts.
