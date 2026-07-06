import os
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

# LISTA model classes (copied here per request)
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


# Load config
cfg_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(cfg_path, 'r') as f:
    cfg = yaml.safe_load(f)

pd = cfg['prepare_data']
tr = cfg['train']

# Device
device = torch.device('cuda' if torch.cuda.is_available() and tr.get('device','auto') == 'auto' else 'cpu')

# Build H_mat from prepare_data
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

# ISTA analytical inits
lambda_param = float(tr.get('lambda_param', 0.1))
alpha = float(tr.get('alpha', 1.5))
T_init = lambda_param / (2 * alpha)
B_init = (1.0 / alpha) * H_mat.T
S_init = np.eye(N) - (1.0 / alpha) * (H_mat.T @ H_mat)

# Training params
data_file = os.path.join(os.path.dirname(__file__), pd.get('data_file', 'data/synthetic_data.npz'))
checkpoint_dir = os.path.join(os.path.dirname(__file__), tr.get('checkpoint_dir', 'checkpoints'))
checkpoint_file = tr.get('checkpoint_file', 'lista_checkpoint.pth')
os.makedirs(checkpoint_dir, exist_ok=True)

batch_size = int(tr.get('batch_size', 64))
lr = float(tr.get('lr', 0.001))
epochs = int(tr.get('epochs', 15))
num_layers = int(tr.get('num_layers', 6))


def load_data(npz_path):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Data file not found: {npz_path}. Run 1_prepare_data.py first.")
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

    for epoch in tqdm(range(epochs), desc='Training'):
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

    # Save checkpoint (store loss histories as plain Python lists to avoid numpy-specific pickling)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
    torch.save({'model_state_dict': model.state_dict(), 'train_loss_hist': list(train_loss_hist), 'val_loss_hist': list(val_loss_hist)}, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == '__main__':
    train()
