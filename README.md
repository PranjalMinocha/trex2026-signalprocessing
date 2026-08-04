# TREx Signal Processing

This repository contains classical and learned sparse-recovery demos for ISTA, COD, LISTA, and LCoD.

## LISTA

- Prepare data: `python lista/1_prepare_data.py`
- Train the model: `python lista/2_train_lista.py`
- Run inference: `python lista/3_inference.py`
- Run the Streamlit UI: `streamlit run lista/ui/app.py`

The LISTA UI lets you edit a sparse signal, choose a noise level and target sparsity, and compare LISTA against the shared ISTA baseline.

## Project Layout

- `ista/` contains the shared ISTA helpers and demos.
- `cod/` contains the coordinate-descent demos.
- `lista/` contains the LISTA training, inference, tests, and UI.
- `lcod/` contains the learned coordinate-descent model and scripts.
- `least_squares/` contains the least-squares material.
