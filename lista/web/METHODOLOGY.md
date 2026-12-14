# Browser signal-recovery experiment

## Signal and observation

Source length is 100, with at most ten editable spikes and amplitudes from −2 to +2. The shared configuration defines a normalized seven-tap kernel `[1, 2, 3, 4, 3, 2, 1] / 16`. Full linear convolution produces 106 measurements. Seeded Gaussian noise is added; both recovery methods receive the same float32 observation. Changing the source preserves the noise seed, so comparisons can be reproduced.

The default five-spike source matches the original ISTA demo. Additional presets expose negative amplitudes, nearby spikes, a single impulse and silence.

## ISTA

The JavaScript port matches `ista/ista_fns/script.py` for the objective `||y − Hx||² + λ ||x||₁`, using `alpha = 1.5`, noise-derived `lambda = sigma * sqrt(2 log N)`, and soft threshold `lambda / (2 alpha)`. The full-convolution adjoint is evaluated directly. Stop at a maximum coordinate change below `1e-5` or the chosen cap (100–5000 iterations). Noise zero implies lambda zero, as in the shared Python helper.

## LISTA

The actual existing PyTorch checkpoint supplies six untied layers, each computing `soft(S x + B y, abs(threshold))`. `lista/4_export_browser.py` loads weights with `weights_only=True` and the shared `LISTANetwork` definition, then exports row-major B and S matrices plus thresholds as little-endian float32. The browser implements those operations directly; no replacement checkpoint or API is used. Native JavaScript arithmetic accumulates in double precision with float32 layer intermediates, so tiny differences from PyTorch are expected.

Model and checkpoint SHA-256 checksums are recorded in `model.json`. Six Python-generated cases cover silence, noise-free input, positive/negative sources and noise both inside and beyond the configured training range. Node tests require LISTA maximum absolute error below `2e-5` and ISTA maximum absolute error below `1e-9` with identical iteration counts. Tests also check convolution/adjoint consistency, model integrity and deterministic noise generation.

## Interpretation

The training configuration specifies 1–10 spikes, amplitudes −2 to +2 and noise standard deviation 0–0.1. The interface permits noise up to 0.2 to demonstrate distribution shift; actual checkpoint training history is not stored in the weights-only checkpoint. No claim is made that LISTA always outperforms ISTA.

MSE compares the final reconstruction against the known source. The step controls only change plotted reconstructions; headline error and timing metrics always refer to final results. ISTA trace snapshots are kept at step one, every 25 iterations and the final iteration; LISTA exposes all six layers.

Times are single local Web Worker measurements with `performance.now()`. They exclude model loading, plotting and message transfer, and vary with browser warmup, CPU and device. This is an interactive demonstration, not a statistically controlled benchmark. No fixed speedup is claimed.

The complete experiment runs locally in a Web Worker with bounded initialization/computation timeouts and retry controls. There is no backend or inference API. Optional Google Fonts use system-font fallbacks. The original Streamlit app, training scripts and benchmarks remain available separately.
