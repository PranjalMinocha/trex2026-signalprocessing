import os
import sys

import numpy as np
import yaml

CURRENT_DIR = os.path.dirname(__file__)
LISTA_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))
if LISTA_DIR not in sys.path:
    sys.path.insert(0, LISTA_DIR)

from utils import build_convolution_matrix, generate_synthetic_data


cfg_path = os.path.join(CURRENT_DIR, 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']

N = int(pd['N'])
H_mat = build_convolution_matrix(pd['h'], N)
Ny = H_mat.shape[0]
noise_levels = [float(x) for x in pd['noise_levels']]
samples_per_level = int(pd['samples_per_level'])
nonzero_min = int(pd.get('nonzero_min', 2))
nonzero_max = int(pd.get('nonzero_max', 6))
rng = np.random.default_rng(int(pd.get('seed', 101)))

Y = np.zeros((len(noise_levels), samples_per_level, Ny), dtype=np.float32)
X = np.zeros((len(noise_levels), samples_per_level, N), dtype=np.float32)

for level_index, noise_std in enumerate(noise_levels):
    for sample_index in range(samples_per_level):
        y_noisy, x_true = generate_synthetic_data(
            H_mat,
            1,
            rng,
            nonzero_min=nonzero_min,
            nonzero_max=nonzero_max,
            noise_std=float(noise_std),
        )
        X[level_index, sample_index] = x_true[0]
        Y[level_index, sample_index] = y_noisy[0]

data_file = os.path.join(CURRENT_DIR, pd.get('data_file', 'data/noise_sweep_data.npz'))
os.makedirs(os.path.dirname(data_file), exist_ok=True)
np.savez(data_file, noise_levels=np.array(noise_levels, dtype=np.float32), Y=Y, X=X)
print(f'Saved noise sweep data to {data_file}')