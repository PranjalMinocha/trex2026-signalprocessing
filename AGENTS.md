# AGENTS.md

Repository: trex2026-signalprocessing

Purpose
- Provide a compact map of the repository layout, the main execution paths, and the coding conventions that keep the signal-processing demos predictable.

Scope
- Implements classical and learned unrolling algorithms for sparse recovery and deconvolution: ISTA, Coordinate Descent (COD), Learned ISTA (LISTA), and Learned Coordinate Descent (LCoD).

Repository Shape
- The repo is organized by algorithm family at the top level: [ista](ista), [cod](cod), [lista](lista), [lcod](lcod), and [least_squares](least_squares).
- Each family keeps its own scripts, helpers, generated artifacts, and experiment-specific outputs inside its folder.
- Generated files live next to the code that creates them. 

LISTA Flow
- [lista/1_prepare_data.py](lista/1_prepare_data.py) reads [lista/config.yaml](lista/config.yaml), builds the convolution matrix, generates noisy sparse recovery pairs across the configured sparsity, noise, and magnitude ranges, and writes the `.npz` dataset.
- [lista/2_train_lista.py](lista/2_train_lista.py) loads the dataset, instantiates the shared LISTA network from [lista/utils.py](lista/utils.py), trains with MSE loss and Adam, stops early when validation-loss delta drops below the configured tolerance or when the 50-epoch cap is reached, saves a checkpoint containing only the model weights, and writes the training-loss curve.
- [lista/3_inference.py](lista/3_inference.py) loads the trained checkpoint, compares LISTA against a hand-coded ISTA loop on a fixed example signal, and saves the main comparison plot.
- [lista/ui/app.py](lista/ui/app.py) starts the Streamlit signal editor, reuses the trained LISTA checkpoint plus the shared ISTA helper, and saves an interactive comparison plot under `lista/outputs/ui/`. The editor keeps up to 10 editable spikes in `st.session_state.point_table`, uses versioned keyed widgets (`point_use_i_vN`, `point_x_i_vN`, `point_y_i_vN`), and reports reconstruction MSE and latency for ISTA and LISTA both on the saved comparison plot and as metrics in the right-hand column.
- [lista/tests/1_noise_test](lista/tests/1_noise_test) runs the noise sweep: `1_prepare_data.py` creates local sweep data, `2_run_test.py` benchmarks LISTA versus ISTA across 10 noise levels and reports mean latency and MSE in CSV form plus a plot.
- [lista/tests/2_sparsity_test](lista/tests/2_sparsity_test) runs the sparsity sweep: `1_prepare_data.py` creates local sweep data, `2_run_test.py` benchmarks LISTA versus ISTA across 10 sparsity levels and reports mean latency and MSE in CSV form plus a plot.

Key Files
- [trex2026-signalprocessing/ista/basic_ista/script.py](ista/basic_ista/script.py) — ISTA with an explicit convolution matrix for demos and plots.
- [trex2026-signalprocessing/ista/ista_fns/script.py](ista/ista_fns/script.py) — ISTA using operator-function handles for H and H^T.
- [trex2026-signalprocessing/cod/basic_cd/script.py](cod/basic_cd/script.py) — cyclic coordinate descent with an explicit matrix.
- [trex2026-signalprocessing/cod/cd_fns/script.py](cod/cd_fns/script.py) — coordinate descent using operator functions.
- [trex2026-signalprocessing/lista/utils.py](lista/utils.py) — shared PyTorch `LISTALayer`, `LISTANetwork`, LISTA initialization helpers, convolution-matrix builder, synthetic-data helper, and the `save_signal_comparison_plot` plotting helper (MSE + latency in titles).
- [trex2026-signalprocessing/lista/config.yaml](lista/config.yaml) — shared LISTA hyperparameters, dataset settings, checkpoint paths, and benchmark settings.
- [trex2026-signalprocessing/lista/1_prepare_data.py](lista/1_prepare_data.py) — core synthetic dataset generator.
- [trex2026-signalprocessing/lista/2_train_lista.py](lista/2_train_lista.py) — core LISTA training script.
- [trex2026-signalprocessing/lista/3_inference.py](lista/3_inference.py) — core LISTA vs ISTA inference and plotting script.
- [trex2026-signalprocessing/lista/ui/app.py](lista/ui/app.py) — Streamlit UI for editing a sparse signal and comparing LISTA and ISTA reconstructions.
- [trex2026-signalprocessing/lista/tests/1_noise_test/1_prepare_data.py](lista/tests/1_noise_test/1_prepare_data.py) — noise-sweep data generator.
- [trex2026-signalprocessing/lista/tests/1_noise_test/2_run_test.py](lista/tests/1_noise_test/2_run_test.py) — noise-sweep benchmark runner.
- [trex2026-signalprocessing/lista/tests/2_sparsity_test/1_prepare_data.py](lista/tests/2_sparsity_test/1_prepare_data.py) — sparsity-sweep data generator.
- [trex2026-signalprocessing/lista/tests/2_sparsity_test/2_run_test.py](lista/tests/2_sparsity_test/2_run_test.py) — sparsity-sweep benchmark runner.
- [trex2026-signalprocessing/lcod/lcod_model.py](lcod/lcod_model.py) — PyTorch `LCODLayer` and `LCODNetwork` model definitions.
- [trex2026-signalprocessing/lcod/lcod_script.py](lcod/lcod_script.py) — training and benchmarking script for LCoD.

Codebase Conventions
- Numbered scripts are the primary entry points. They should read their own config files, run end to end, and avoid CLI arguments.
- Shared logic belongs in a sibling module when it is reused by more than one script. LISTA now uses [lista/utils.py](lista/utils.py) for that role.
- For LISTA, [lista/utils.py](lista/utils.py) is the single source of truth for the convolution matrix, synthetic data helper, ISTA initialization helper, and the LISTA model classes.
- Configuration should stay local to the algorithm family unless there is a strong reason to share it. LISTA uses one main [config.yaml](lista/config.yaml) plus local config files in the test subfolders, and the main training data now samples sparsity, noise, and magnitude from configurable ranges while training uses validation-loss early stopping.
- Keep generated artifacts inside the owning folder so data, checkpoints, and plots are easy to clean and inspect.
- Benchmark scripts should report results in lightweight machine-readable output plus a plot. For the current LISTA tests, that means CSV and PNG only.
- The Streamlit UI lives in [lista/ui](lista/ui) and should reuse shared LISTA/ISTA helpers instead of reimplementing the signal path.
- The LISTA comparison plot (`save_signal_comparison_plot` in [lista/utils.py](lista/utils.py)) computes reconstruction MSE against `x_true` and reports it alongside measured latency in the subplot titles, so it remains the single plotting path shared by the UI and the test sweeps.
- In the LISTA signal editor, the per-row widgets use versioned keys (`point_use_i_vN`, `point_x_i_vN`, `point_y_i_vN`, where `N` is `st.session_state.point_table_version`). Streamlit raises an exception when a widget's key is assigned to after the widget is instantiated, and deleting a key and re-instantiating under the same key leaves the browser's already-mounted widget showing its stale value. Programmatic changes to the point table (Randomize/Clear/Undo buttons) therefore update `st.session_state.point_table`, delete every `point_use_*`/`point_x_*`/`point_y_*` key from session state, and increment `point_table_version` so all row widgets are recreated with fresh keys before `st.rerun()`. See the `_reset_point_widget_keys()` helper in [lista/ui/app.py](lista/ui/app.py).

Coding Policy
- **No CLI configuration arguments:** All demo scripts in this repository must not accept command-line arguments for configuration. Keep hyperparameters and configuration inline in the scripts or centralized in a shared configuration module.
- **If configurability is required:** Instead of parsing CLI args, add or update a shared config file that scripts read during startup. Do not introduce `argparse` or similar argument parsing in demo scripts.

Browser Demo
- `lista/4_export_browser.py` reads the main LISTA config, loads the existing checkpoint with the shared model classes, and exports `lista/web/model.bin`, `model.json`, and Python reference predictions. It accepts no configuration arguments.
- `lista/web/` is a static browser demo. Native JavaScript signal/model operations live in `engine.js`, with worker execution in `worker.js` and UI in `app.js`. Because browser arithmetic must run outside Python, keep it numerically aligned with the shared helpers through `lista/tests/browser.test.cjs` and the exported fixtures.
- `vercel.json` publishes `lista/web` with no build step. Keep model/fixture artifacts inside the LISTA family. Do not claim browser timings are controlled benchmarks, or change training code just to improve demo results.
