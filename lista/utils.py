import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def build_convolution_matrix(h, N):
    h = np.asarray(h, dtype=float)
    h = h / h.sum()
    Nh = len(h)
    Ny = N + Nh - 1
    H_mat = np.zeros((Ny, N))
    for i in range(Ny):
        for j in range(N):
            if 0 <= i - j < Nh:
                H_mat[i, j] = h[i - j]
    return H_mat


def build_ista_initialization(H_mat, lambda_param, alpha):
    T_init = lambda_param / (2 * alpha)
    B_init = (1.0 / alpha) * H_mat.T
    S_init = np.eye(H_mat.shape[1]) - (1.0 / alpha) * (H_mat.T @ H_mat)
    return B_init, S_init, T_init


def _resolve_range(value, default_min, default_max):
    if value is None:
        return float(default_min), float(default_max)

    if np.isscalar(value):
        scalar_value = float(value)
        return scalar_value, scalar_value

    if len(value) != 2:
        raise ValueError("Range values must contain exactly two entries.")

    return float(value[0]), float(value[1])


def generate_synthetic_data(
    H_matrix,
    num_samples,
    rng,
    nonzero_min=2,
    nonzero_max=6,
    noise_std=0.03,
    magnitude_range=(1.0, 2.0),
):
    Ny_local, N_local = H_matrix.shape
    X_data = np.zeros((num_samples, N_local), dtype=np.float32)
    Y_data = np.zeros((num_samples, Ny_local), dtype=np.float32)

    noise_min, noise_max = _resolve_range(noise_std, 0.03, 0.03)
    magnitude_min, magnitude_max = _resolve_range(magnitude_range, 1.0, 2.0)

    for index in range(num_samples):
        num_nonzero = int(rng.integers(nonzero_min, nonzero_max + 1))
        active_indices = rng.choice(N_local, size=num_nonzero, replace=False)
        x_true = np.zeros(N_local, dtype=np.float32)
        x_true[active_indices] = rng.uniform(magnitude_min, magnitude_max, size=num_nonzero).astype(np.float32)
        y_clean = H_matrix @ x_true
        noise_std_local = float(rng.uniform(noise_min, noise_max))
        y_noisy = y_clean + rng.normal(0.0, noise_std_local, size=Ny_local).astype(np.float32)
        X_data[index] = x_true
        Y_data[index] = y_noisy
    return Y_data, X_data


class LISTALayer(nn.Module):
    def __init__(self, x_dim, y_dim, B_init, S_init, T_init):
        super(LISTALayer, self).__init__()
        self.B = nn.Linear(y_dim, x_dim, bias=False)
        self.S = nn.Linear(x_dim, x_dim, bias=False)
        self.thr = nn.Parameter(torch.tensor(T_init, dtype=torch.float32))
        with torch.no_grad():
            self.B.weight.copy_(torch.tensor(B_init, dtype=torch.float32))
            self.S.weight.copy_(torch.tensor(S_init, dtype=torch.float32))

    def forward(self, x, y):
        z = self.S(x) + self.B(y)
        return torch.sign(z) * torch.relu(torch.abs(z) - torch.abs(self.thr))


class LISTANetwork(nn.Module):
    def __init__(self, x_dim, y_dim, B_init, S_init, T_init, num_layers=6):
        super(LISTANetwork, self).__init__()
        self.x_dim = x_dim
        self.layers = nn.ModuleList([
            LISTALayer(x_dim, y_dim, B_init, S_init, T_init)
            for _ in range(num_layers)
        ])

    def forward(self, y):
        batch_size = y.size(0)
        x = torch.zeros(batch_size, self.x_dim, device=y.device)
        for layer in self.layers:
            x = layer(x, y)
        return x


def save_signal_comparison_plot(
    x_true,
    y_obs,
    x_ista,
    x_lista,
    output_path,
    title_suffix="",
    ista_time=None,
    lista_time=None,
):
    plt.figure(figsize=(12, 10))

    ista_mse = float(np.mean((np.asarray(x_ista) - np.asarray(x_true)) ** 2))
    lista_mse = float(np.mean((np.asarray(x_lista) - np.asarray(x_true)) ** 2))

    plt.subplot(4, 1, 1)
    plt.stem(x_true, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title('SPARSE SIGNAL' if not title_suffix else f'SPARSE SIGNAL - {title_suffix}')

    plt.subplot(4, 1, 2)
    plt.stem(y_obs, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title('OBSERVED SIGNAL')

    plt.subplot(4, 1, 3)
    ista_title = f'RESTORED SIGNAL VIA ISTA (MSE {ista_mse:.4f}'
    if ista_time is not None:
        ista_title = f'{ista_title}, {ista_time:.4f} s)'
    else:
        ista_title = f'{ista_title})'
    plt.stem(x_ista, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title(ista_title)

    plt.subplot(4, 1, 4)
    lista_title = f'RESTORED SIGNAL VIA LISTA (MSE {lista_mse:.4f}'
    if lista_time is not None:
        lista_title = f'{lista_title}, {lista_time:.4f} s)'
    else:
        lista_title = f'{lista_title})'
    plt.stem(x_lista, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title(lista_title)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()