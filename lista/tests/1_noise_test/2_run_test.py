import csv
import importlib.util
import os
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

CURRENT_DIR = os.path.dirname(__file__)
LISTA_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))
if LISTA_DIR not in sys.path:
    sys.path.insert(0, LISTA_DIR)

from utils import LISTANetwork, build_convolution_matrix, build_ista_initialization, save_signal_comparison_plot

ISTA_FNS_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..', '..', 'ista', 'ista_fns'))
ISTA_FNS_PATH = os.path.join(ISTA_FNS_DIR, 'script.py')
ista_fns_spec = importlib.util.spec_from_file_location('ista_fns_script', ISTA_FNS_PATH)
ista_fns_module = importlib.util.module_from_spec(ista_fns_spec)
assert ista_fns_spec is not None and ista_fns_spec.loader is not None
ista_fns_spec.loader.exec_module(ista_fns_module)

convt = ista_fns_module.convt
ista_fns = ista_fns_module.ista_fns


cfg_path = os.path.join(CURRENT_DIR, 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']
td = cfg['test']

N = int(pd['N'])
H_mat = build_convolution_matrix(pd['h'], N)
Ny = H_mat.shape[0]

lambda_param = float(td['lambda_param'])
alpha = float(td['alpha'])
num_layers = int(td['num_layers'])
ista_iterations = int(td.get('ista_iterations', 500))
warmup_runs = int(td.get('warmup_runs', 5))
ista_tol = 1e-5
ista_lambda_param = None

B_init, S_init, T_init = build_ista_initialization(H_mat, lambda_param, alpha)

checkpoint_path = os.path.normpath(os.path.join(CURRENT_DIR, td['checkpoint_path']))
outputs_dir = os.path.join(CURRENT_DIR, td.get('outputs_dir', 'outputs'))
os.makedirs(outputs_dir, exist_ok=True)
signal_plots_dir = os.path.join(outputs_dir, 'signal_plots')
os.makedirs(signal_plots_dir, exist_ok=True)

data_file = os.path.join(CURRENT_DIR, pd.get('data_file', 'data/noise_sweep_data.npz'))
if not os.path.exists(data_file):
    raise FileNotFoundError(f'Data file not found: {data_file}. Run 1_prepare_data.py first.')

if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}. Run the main LISTA training script first.')

data = np.load(data_file)
noise_levels = data['noise_levels'].astype(float)
Y = data['Y']
X = data['X']

h = np.asarray(pd['h'], dtype=float)
h = h / h.sum()
H_func = lambda x: np.convolve(h, x)
Ht_func = lambda g: convt(h, g)

try:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
except Exception:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

model = LISTANetwork(x_dim=N, y_dim=Ny, B_init=B_init, S_init=S_init, T_init=T_init, num_layers=num_layers)
model.load_state_dict(checkpoint['model_state_dict'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

rows = []
all_lista_mse = []
all_ista_mse = []
all_lista_latency = []
all_ista_latency = []

warmup_y = Y[0, 0]
warmup_noise_std = float(noise_levels[len(noise_levels) // 2])
with torch.no_grad():
    warmup_tensor = torch.tensor(warmup_y, dtype=torch.float32).unsqueeze(0).to(device)
    for _ in range(warmup_runs):
        _ = model(warmup_tensor)
        _ = ista_fns(warmup_y, H_func, Ht_func, ista_lambda_param, alpha, ista_iterations, tol=ista_tol, noise_std=warmup_noise_std)

for level_index, noise_std in enumerate(noise_levels):
    lista_mse_values = []
    ista_mse_values = []
    lista_latency_values = []
    ista_latency_values = []
    level_signal_sample = None
    level_ista_time = None
    level_lista_time = None
    level_ista_output = None
    level_lista_output = None

    for sample_index in range(Y.shape[1]):
        y = Y[level_index, sample_index]
        x_true = X[level_index, sample_index]

        start = perf_counter()
        x_ista, _ = ista_fns(y, H_func, Ht_func, ista_lambda_param, alpha, ista_iterations, tol=ista_tol, noise_std=float(noise_std))
        ista_latency = perf_counter() - start

        ista_lambda_used = float(noise_std) * np.sqrt(2.0 * np.log(N))

        with torch.no_grad():
            y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0).to(device)
            start = perf_counter()
            x_lista = model(y_tensor).squeeze(0).cpu().numpy()
            lista_latency = perf_counter() - start

        if sample_index == 0:
            level_signal_sample = {
                'x_true': x_true,
                'y_obs': y,
                'x_ista': x_ista,
                'x_lista': x_lista,
                'ista_time': ista_latency,
                'lista_time': lista_latency,
            }

        ista_mse = float(np.mean((x_ista - x_true) ** 2))
        lista_mse = float(np.mean((x_lista - x_true) ** 2))

        ista_mse_values.append(ista_mse)
        lista_mse_values.append(lista_mse)
        ista_latency_values.append(ista_latency)
        lista_latency_values.append(lista_latency)

    row = {
        'noise_std': float(noise_std),
        'samples': int(Y.shape[1]),
        'lista_mse_mean': float(np.mean(lista_mse_values)),
        'ista_mse_mean': float(np.mean(ista_mse_values)),
        'ista_lambda_param': float(ista_lambda_used),
        'lista_latency_mean_s': float(np.mean(lista_latency_values)),
        'ista_latency_mean_s': float(np.mean(ista_latency_values)),
    }
    rows.append(row)
    all_lista_mse.extend(lista_mse_values)
    all_ista_mse.extend(ista_mse_values)
    all_lista_latency.extend(lista_latency_values)
    all_ista_latency.extend(ista_latency_values)

    if level_signal_sample is not None:
        noise_label = f'{float(noise_std):.2f}'.replace('.', 'p')
        plot_path = os.path.join(signal_plots_dir, f'noise_level_{level_index:02d}_{noise_label}.png')
        save_signal_comparison_plot(
            level_signal_sample['x_true'],
            level_signal_sample['y_obs'],
            level_signal_sample['x_ista'],
            level_signal_sample['x_lista'],
            plot_path,
            title_suffix=f'noise std={float(noise_std):.2f}',
            ista_time=level_signal_sample['ista_time'],
            lista_time=level_signal_sample['lista_time'],
        )

results_csv = os.path.join(CURRENT_DIR, td['results_csv'])
with open(results_csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    'experiment': 'noise_sweep',
    'noise_levels': [float(x) for x in noise_levels.tolist()],
    'per_level': rows,
    'overall': {
        'lista_mse_mean': float(np.mean(all_lista_mse)),
        'ista_mse_mean': float(np.mean(all_ista_mse)),
        'lista_latency_mean_s': float(np.mean(all_lista_latency)),
        'ista_latency_mean_s': float(np.mean(all_ista_latency)),
    },
}

plot_file = os.path.join(CURRENT_DIR, td['plot_file'])
noise_values = [row['noise_std'] for row in rows]
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(noise_values, [row['lista_mse_mean'] for row in rows], marker='o', label='LISTA')
plt.plot(noise_values, [row['ista_mse_mean'] for row in rows], marker='o', label='ISTA')
plt.ylabel('MSE')
plt.title('Noise Sweep: Reconstruction Error')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(noise_values, [row['lista_latency_mean_s'] for row in rows], marker='o', label='LISTA')
plt.plot(noise_values, [row['ista_latency_mean_s'] for row in rows], marker='o', label='ISTA')
plt.xlabel('Noise std')
plt.ylabel('Latency (s)')
plt.title('Noise Sweep: Latency')
plt.legend()

plt.tight_layout()
plt.savefig(plot_file)
plt.close()

print(f'Saved noise results to {results_csv}')
print(f'Saved noise plot to {plot_file}')
print(f'Saved per-level signal plots to {signal_plots_dir}')