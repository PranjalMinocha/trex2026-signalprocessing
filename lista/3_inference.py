import os
import importlib.util
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from utils import LISTANetwork, build_convolution_matrix, build_ista_initialization

ISTA_FNS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ista', 'ista_fns'))
ISTA_FNS_PATH = os.path.join(ISTA_FNS_DIR, 'script.py')
ista_fns_spec = importlib.util.spec_from_file_location('ista_fns_script', ISTA_FNS_PATH)
ista_fns_module = importlib.util.module_from_spec(ista_fns_spec)
assert ista_fns_spec is not None and ista_fns_spec.loader is not None
ista_fns_spec.loader.exec_module(ista_fns_module)

convt = ista_fns_module.convt
ista_fns = ista_fns_module.ista_fns


cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']
inf = cfg['inference']

np.random.seed(pd.get('seed', 42))
N = int(pd['N'])
H_mat = build_convolution_matrix(pd['h'], N)
Ny = H_mat.shape[0]

lambda_param = float(inf.get('lambda_param', 0.1))
alpha = float(inf.get('alpha', 1.5))

checkpoint_dir = os.path.join(os.path.dirname(__file__), inf.get('checkpoint_dir', 'checkpoints'))
checkpoint_file = inf.get('checkpoint_file', 'lista_checkpoint.pth')
checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
outputs_dir = os.path.join(os.path.dirname(__file__), inf.get('outputs_dir', 'outputs'))
os.makedirs(outputs_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ista_tol = 1e-5
ista_lambda_param = None


def main():
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found at {checkpoint_path}. Run 2_train_lista.py first.')

    try:
        data = torch.load(checkpoint_path, map_location='cpu')
    except Exception as e:
        print(f'Standard torch.load failed: {e}\nRetrying with weights_only=False (trusted local checkpoint)...')
        data = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    train_cfg = cfg.get('train', {})
    num_layers = int(train_cfg.get('num_layers', 6))
    lambda_param_train = float(train_cfg.get('lambda_param', 0.1))
    alpha_train = float(train_cfg.get('alpha', 1.5))
    B_init, S_init, T_init = build_ista_initialization(H_mat, lambda_param_train, alpha_train)

    model = LISTANetwork(x_dim=N, y_dim=Ny, B_init=B_init, S_init=S_init, T_init=T_init, num_layers=num_layers)
    model.load_state_dict(data['model_state_dict'])
    model.to(device)
    model.eval()

    x_true = np.zeros(N)
    x_true[12] = -1.25
    x_true[25] = 1.18
    x_true[30] = -1.55
    x_true[70] = 1.88
    x_true[85] = -2

    y_clean = H_mat @ x_true
    np.random.seed(pd.get('seed', 42))
    noise_std = float(pd.get('noise_std', 0.03))
    noise = np.random.normal(0, noise_std, len(y_clean))
    y_test = y_clean + noise

    h = np.asarray(pd['h'], dtype=float)
    h = h / h.sum()
    H_func = lambda x: np.convolve(h, x)
    Ht_func = lambda g: convt(h, g)

    total_ista_time, total_lista_time = 0.0, 0.0
    runs = int(inf.get('benchmark_runs', 1000))
    x_ista = None
    x_lista = None
    for _ in range(runs):
        start = perf_counter()
        x_ista, _ = ista_fns(y_test, H_func, Ht_func, ista_lambda_param, alpha, 500, tol=ista_tol, noise_std=noise_std)
        total_ista_time += perf_counter() - start

        with torch.no_grad():
            y_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(0).to(device)
            start = perf_counter()
            x_lista_tensor = model(y_tensor)
            total_lista_time += perf_counter() - start
            x_lista = x_lista_tensor.squeeze(0).cpu().numpy()

    print(f'Avg ISTA time: {total_ista_time:.4f} s over {runs} runs')
    print(f'Avg LISTA time: {total_lista_time:.4f} s over {runs} runs')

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
    print(f'Saved signal plot to {fig1_path}')


if __name__ == '__main__':
    main()
