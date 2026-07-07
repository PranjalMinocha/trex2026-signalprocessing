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
sparsity_levels = [int(x) for x in pd['sparsity_levels']]
samples_per_level = int(pd['samples_per_level'])
noise_std = float(pd.get('noise_std', 0.03))
rng = np.random.default_rng(int(pd.get('seed', 202)))

Y = np.zeros((len(sparsity_levels), samples_per_level, Ny), dtype=np.float32)
X = np.zeros((len(sparsity_levels), samples_per_level, N), dtype=np.float32)

for level_index, num_nonzero in enumerate(sparsity_levels):
    for sample_index in range(samples_per_level):
        y_noisy, x_true = generate_synthetic_data(
            H_mat,
            1,
            rng,
            nonzero_min=num_nonzero,
            nonzero_max=num_nonzero,
            noise_std=noise_std,
        )
        X[level_index, sample_index] = x_true[0]
        Y[level_index, sample_index] = y_noisy[0]

data_file = os.path.join(CURRENT_DIR, pd.get('data_file', 'data/sparsity_sweep_data.npz'))
os.makedirs(os.path.dirname(data_file), exist_ok=True)
np.savez(data_file, sparsity_levels=np.array(sparsity_levels, dtype=np.int32), Y=Y, X=X)
print(f'Saved sparsity sweep data to {data_file}')