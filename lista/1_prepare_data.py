import os
import yaml
import numpy as np

# Load config
cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']

# Seed
np.random.seed(pd.get('seed', 42))

# Parameters
h = np.array(pd['h'], dtype=float)
h = h / h.sum()
N = int(pd['N'])
Nh = len(h)
Ny = N + Nh - 1
TRAIN_SAMPLES = int(pd.get('train_samples', 10000))
VAL_SAMPLES = int(pd.get('val_samples', 1000))
NOISE_STD = float(pd.get('noise_std', 0.03))
NONZERO_MIN = int(pd.get('nonzero_min', 2))
NONZERO_MAX = int(pd.get('nonzero_max', 6))

# Build convolution matrix
H_mat = np.zeros((Ny, N))
for i in range(Ny):
    for j in range(N):
        if 0 <= i - j < Nh:
            H_mat[i, j] = h[i - j]


def generate_synthetic_data(H_matrix, num_samples):
    Ny_local, N_local = H_matrix.shape
    X_data = np.zeros((num_samples, N_local))
    for i in range(num_samples):
        num_nonzero = np.random.randint(NONZERO_MIN, NONZERO_MAX + 1)
        idx = np.random.choice(N_local, num_nonzero, replace=False)
        X_data[i, idx] = np.random.uniform(1.0, 2.0, num_nonzero)
    Y_data = X_data @ H_matrix.T
    noise = np.random.normal(0, NOISE_STD, Y_data.shape)
    Y_data = Y_data + noise
    return Y_data, X_data


def main():
    data_file = os.path.join(os.path.dirname(__file__), pd.get('data_file', 'data/synthetic_data.npz'))
    data_dir = os.path.dirname(data_file)
    os.makedirs(data_dir, exist_ok=True)

    Y_train, X_train = generate_synthetic_data(H_mat, TRAIN_SAMPLES)
    Y_val, X_val = generate_synthetic_data(H_mat, VAL_SAMPLES)

    # Save as numpy .npz
    np.savez(data_file, Y_train=Y_train, X_train=X_train, Y_val=Y_val, X_val=X_val)
    print(f"Saved synthetic data to {data_file}")


if __name__ == '__main__':
    main()
