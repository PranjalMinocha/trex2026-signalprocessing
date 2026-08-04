import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from utils import LISTANetwork, build_convolution_matrix, build_ista_initialization


cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']
tr = cfg['train']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

N = int(pd['N'])
H_mat = build_convolution_matrix(pd['h'], N)
Ny = H_mat.shape[0]

lambda_param = float(tr.get('lambda_param', 0.1))
alpha = float(tr.get('alpha', 1.5))
B_init, S_init, T_init = build_ista_initialization(H_mat, lambda_param, alpha)

data_file = os.path.join(os.path.dirname(__file__), pd.get('data_file', 'data/synthetic_data.npz'))
checkpoint_dir = os.path.join(os.path.dirname(__file__), tr.get('checkpoint_dir', 'checkpoints'))
checkpoint_file = tr.get('checkpoint_file', 'lista_checkpoint.pth')
os.makedirs(checkpoint_dir, exist_ok=True)
outputs_dir = os.path.join(os.path.dirname(__file__), tr.get('outputs_dir', 'outputs'))
os.makedirs(outputs_dir, exist_ok=True)

batch_size = int(tr.get('batch_size', 64))
lr = float(tr.get('lr', 0.001))
max_epochs = int(tr.get('max_epochs', 50))
val_loss_delta_tol = float(tr.get('val_loss_delta_tol', 1e-5))
num_layers = int(tr.get('num_layers', 6))


def load_data(npz_path):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f'Data file not found: {npz_path}. Run 1_prepare_data.py first.')
    data = np.load(npz_path)
    Y_train = torch.tensor(data['Y_train'], dtype=torch.float32)
    X_train = torch.tensor(data['X_train'], dtype=torch.float32)
    Y_val = torch.tensor(data['Y_val'], dtype=torch.float32)
    X_val = torch.tensor(data['X_val'], dtype=torch.float32)
    return Y_train, X_train, Y_val, X_val


def train():
    Y_train, X_train, Y_val, X_val = load_data(data_file)
    train_loader = DataLoader(TensorDataset(Y_train, X_train), batch_size=batch_size, shuffle=True)

    model = LISTANetwork(x_dim=N, y_dim=Ny, B_init=B_init, S_init=S_init, T_init=T_init, num_layers=num_layers)
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_loss_hist, val_loss_hist = [], []
    prev_val_loss = None
    stopped_early = False
    stop_reason = f'reached max_epochs={max_epochs}'

    for epoch_index in tqdm(range(max_epochs), desc='Training'):
        model.train()
        train_loss = 0.0
        for batch_y, batch_x in train_loader:
            batch_y = batch_y.to(device)
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            output = model(batch_y)
            loss = criterion(output, batch_x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_y.size(0)
        train_loss /= len(train_loader.dataset)
        train_loss_hist.append(train_loss)

        model.eval()
        with torch.no_grad():
            val_output = model(Y_val.to(device))
            val_loss = criterion(val_output, X_val.to(device)).item()
            val_loss_hist.append(val_loss)

        if prev_val_loss is not None:
            val_loss_improvement = prev_val_loss - val_loss
            if val_loss_improvement <= val_loss_delta_tol:
                stopped_early = True
                stop_reason = (
                    f'validation loss improvement {val_loss_improvement:.6g} <= tol {val_loss_delta_tol:.6g} '
                    f'at epoch {epoch_index + 1}'
                )
                break
        prev_val_loss = val_loss

    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)
    print(f'Saved checkpoint to {checkpoint_path}')
    if stopped_early:
        print(f'Stopped early: {stop_reason}')
    else:
        print(f'Stopped after {max_epochs} epochs: {stop_reason}')

    fig_path = os.path.join(outputs_dir, 'LossCurve.png')
    plt.figure(figsize=(8, 6))
    plt.plot(train_loss_hist, label='train')
    plt.plot(val_loss_hist, label='val')
    plt.title('LOSS CURVE')
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    print(f'Saved loss curve to {fig_path}')


if __name__ == '__main__':
    train()
