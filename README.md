# TREx Signal Processing

**[Open the live Signal Recovery Lab](https://trex-signal-lab.vercel.app/)**

## Browser signal recovery lab

The interactive browser demo compares the real trained six-layer LISTA checkpoint with classical ISTA. Edit up to ten spikes, add seeded noise, and inspect recovery error, locally measured compute time and intermediate reconstructions. All computation runs on the visitor's device, without a Python server, API key or GPU.

Run locally from the repository root:

```sh
python -m http.server 8080 --directory lista/web
```

Open http://localhost:8080. Vercel can import the repository with the **Other** framework preset: `vercel.json` selects `lista/web` as static output, with no build command or environment variables. Connected GitHub pushes redeploy automatically.

The exported model is committed in `lista/web/model.bin` (494,424 bytes), with architecture and source checkpoint checksums in `model.json`. To rebuild from the original checkpoint at the configured `lista/checkpoints/lista_checkpoint.pth`, run:

```sh
python lista/4_export_browser.py
node --test lista/tests/browser.test.cjs
```

The exporter reads `lista/config.yaml`, reuses the shared PyTorch definitions and ISTA helper, and writes reference predictions. Tests check JavaScript against those Python outputs, including ISTA stopping iterations. The original `.pth` stays in the ignored checkpoints folder; it is not required to host or run the committed browser demo.

See [browser methodology](lista/web/METHODOLOGY.md) for limits, comparison semantics and performance interpretation. This is synthetic sparse deconvolution, not a general audio-denoising model.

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
