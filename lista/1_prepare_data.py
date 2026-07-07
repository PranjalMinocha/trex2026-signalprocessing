import os
import yaml
import numpy as np

from utils import build_convolution_matrix, generate_synthetic_data

# Load config
cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']

# Seed
np.random.seed(pd.get('seed', 42))

# Parameters
N = int(pd['N'])
TRAIN_SAMPLES = int(pd.get('train_samples', 10000))
VAL_SAMPLES = int(pd.get('val_samples', 1000))
NOISE_STD = float(pd.get('noise_std', 0.03))
NONZERO_MIN = int(pd.get('nonzero_min', 2))
NONZERO_MAX = int(pd.get('nonzero_max', 6))

# Build convolution matrix
H_mat = build_convolution_matrix(pd['h'], N)
Ny = H_mat.shape[0]


def main():
    data_file = os.path.join(os.path.dirname(__file__), pd.get('data_file', 'data/synthetic_data.npz'))
    data_dir = os.path.dirname(data_file)
    os.makedirs(data_dir, exist_ok=True)

    rng = np.random.default_rng(int(pd.get('seed', 42)))
    Y_train, X_train = generate_synthetic_data(H_mat, TRAIN_SAMPLES, rng, NONZERO_MIN, NONZERO_MAX, NOISE_STD)
    Y_val, X_val = generate_synthetic_data(H_mat, VAL_SAMPLES, rng, NONZERO_MIN, NONZERO_MAX, NOISE_STD)

    # Save as numpy .npz
    np.savez(data_file, Y_train=Y_train, X_train=X_train, Y_val=Y_val, X_val=X_val)
    print(f"Saved synthetic data to {data_file}")


if __name__ == '__main__':
    main()
