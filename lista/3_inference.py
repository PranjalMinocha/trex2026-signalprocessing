import os
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from time import perf_counter

from lista_model import LISTANetwork

# Load config
cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']
inf = cfg['inference']

# Build H_mat
np.random.seed(pd.get('seed', 42))
h = np.array(pd['h'], dtype=float)
h = h / h.sum()
N = int(pd['N'])
Nh = len(h)
Ny = N + Nh - 1
H_mat = np.zeros((Ny, N))
for i in range(Ny):
    for j in range(N):
        if 0 <= i - j < Nh:
            H_mat[i, j] = h[i - j]

# ISTA params
lambda_param = float(inf.get('lambda_param', 0.1))
alpha = float(inf.get('alpha', 1.5))

# Checkpoint and outputs
checkpoint_dir = os.path.join(os.path.dirname(__file__), inf.get('checkpoint_dir', 'checkpoints'))
checkpoint_file = inf.get('checkpoint_file', 'lista_checkpoint.pth')
checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
outputs_dir = os.path.join(os.path.dirname(__file__), inf.get('outputs_dir', 'outputs'))
os.makedirs(outputs_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run_ista(y, H, lambda_p, alpha_p, iterations):
    x = np.zeros(H.shape[1])
    T = lambda_p / (2 * alpha_p)
    for _ in range(iterations):
        Hx = H @ x
        grad = H.T @ (Hx - y)
        z = x - (grad / alpha_p)
        x = np.sign(z) * np.maximum(np.abs(z) - T, 0)
    return x


def main():
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Run 2_train_lista.py first.")

    try:
        data = torch.load(checkpoint_path, map_location='cpu')
    except Exception as e:
        # Try loading with weights_only=False for older checkpoints containing numpy objects
        print(f"Standard torch.load failed: {e}\nRetrying with weights_only=False (trusted local checkpoint)...")
        data = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    # build LISTA model instance to load weights
    # retrieve num_layers from train config if available
    train_cfg = cfg.get('train', {})
    num_layers = int(train_cfg.get('num_layers', 6))
    # create B_init, S_init, T_init for model init
    lambda_param_train = float(train_cfg.get('lambda_param', 0.1))
    alpha_train = float(train_cfg.get('alpha', 1.5))
    T_init = lambda_param_train / (2 * alpha_train)
    B_init = (1.0 / alpha_train) * H_mat.T
    S_init = np.eye(N) - (1.0 / alpha_train) * (H_mat.T @ H_mat)

    model = LISTANetwork(x_dim=N, y_dim=Ny, B_init=B_init, S_init=S_init, T_init=T_init, num_layers=num_layers)
    model.load_state_dict(data['model_state_dict'])
    model.to(device)
    model.eval()

    train_loss_hist = data.get('train_loss_hist', None)
    val_loss_hist = data.get('val_loss_hist', None)

    # example signal
    x_true = np.zeros(N)
    x_true[12] = -1.25
    x_true[25] = 1.18
    x_true[30] = -1.55
    x_true[70]= 1.88
    x_true[85] = -2

    y_clean = H_mat @ x_true
    np.random.seed(pd.get('seed', 42))
    noise = np.random.normal(0, float(pd.get('noise_std', 0.03)), len(y_clean))
    y_test = y_clean + noise

    # Benchmark
    total_ista_time, total_lista_time = 0.0, 0.0
    runs = int(inf.get('benchmark_runs', 1000))
    for _ in range(runs):
        start = perf_counter()
        x_ista = run_ista(y_test, H_mat, lambda_param, alpha, iterations=500)
        end = perf_counter()
        total_ista_time += (end - start)

        with torch.no_grad():
            y_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(0).to(device)
            start = perf_counter()
            x_lista_tensor = model(y_tensor)
            end = perf_counter()
            total_lista_time += (end - start)
            x_lista = x_lista_tensor.squeeze(0).cpu().numpy()

    print(f"Avg ISTA time: {total_ista_time:.4f} s over {runs} runs")
    print(f"Avg LISTA time: {total_lista_time:.4f} s over {runs} runs")

    # save plots
    fig1_path = os.path.join(outputs_dir, 'SignalPlot.png')
    plt.figure(figsize=(12, 10))
    plt.subplot(4, 1, 1)
    plt.stem(x_true, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title('SPARSE SIGNAL')
    plt.xlim(0, N)

    plt.subplot(4, 1, 2)
    plt.stem(y_test, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title('OBSERVED SIGNAL')
    plt.xlim(0, Ny)

    plt.subplot(4, 1, 3)
    plt.stem(x_ista, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title(f'RESTORED SIGNAL VIA ISTA ({total_ista_time:.4f} s)')
    plt.xlim(0, N)

    plt.subplot(4, 1, 4)
    plt.stem(x_lista, linefmt='k-', markerfmt='ko', basefmt='k-')
    plt.title(f'RESTORED SIGNAL VIA LISTA ({total_lista_time:.4f} s)')
    plt.xlim(0, N)

    plt.tight_layout()
    plt.savefig(fig1_path)
    plt.close()
    print(f"Saved signal plot to {fig1_path}")

    if train_loss_hist is not None and val_loss_hist is not None:
        fig2_path = os.path.join(outputs_dir, 'LossCurve.png')
        plt.figure(figsize=(8, 6))
        plt.plot(train_loss_hist, label='train')
        plt.plot(val_loss_hist, label='val')
        plt.title('LOSS CURVE')
        plt.legend()
        plt.savefig(fig2_path)
        plt.close()
        print(f"Saved loss curve to {fig2_path}")


if __name__ == '__main__':
    main()
