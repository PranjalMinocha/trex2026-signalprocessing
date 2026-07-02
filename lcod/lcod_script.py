import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from time import perf_counter
from tqdm import tqdm

from lcod_model import LCODNetwork

# Seeding for reproducibility
np.random.seed(42)
torch.manual_seed(42)

h = np.array([1, 2, 3, 4, 3, 2, 1]) / 16
N = 100
Nh = len(h)
Ny = N + Nh - 1

# Explicit convolution matrix H (Ny x N)
H_mat = np.zeros((Ny, N))
for i in range(Ny):
    for j in range(N):
        if 0 <= i - j < Nh:
            H_mat[i, j] = h[i - j]

# Initialization derived from ISTA update
lambda_param = 0.1
alpha = 1.5
T_init = lambda_param / (2 * alpha)
B_init = (1.0 / alpha) * H_mat.T
S_init = np.eye(N) - (1.0 / alpha) * (H_mat.T @ H_mat)

def generate_synthetic_data(H_matrix, num_samples=8000):
    Ny_local, N_local = H_matrix.shape
    X_data = np.zeros((num_samples, N_local))

    for i in range(num_samples):
        num_nonzero = np.random.randint(2, 7)
        idx = np.random.choice(N_local, num_nonzero, replace=False)
        X_data[i, idx] = np.random.uniform(1.0, 2.0, num_nonzero)

    Y_data = X_data @ H_matrix.T
    noise = np.random.normal(0, 0.03, Y_data.shape)
    Y_data = Y_data + noise

    return (
        torch.tensor(Y_data, dtype=torch.float32),
        torch.tensor(X_data, dtype=torch.float32),
    )

def run_cod(y, H, lambda_p, sweeps=200, tol=1e-8):
    x = np.zeros(H.shape[1])
    r = y.copy()
    h_sq = np.sum(H * H, axis=0)
    T = lambda_p / 2.0

    J = []
    for _ in range(sweeps):
        for i in range(H.shape[1]):
            di = h_sq[i]
            if di <= 1e-12:
                continue

            xi_old = x[i]
            rho = H[:, i].T @ r + di * xi_old
            xi_new = np.sign(rho) * max(abs(rho) - T, 0.0) / di
            delta = xi_new - xi_old

            if delta != 0:
                r = r - H[:, i] * delta
                x[i] = xi_new

        J_curr = np.sum(np.abs(r) ** 2) + lambda_p * np.sum(np.abs(x))
        J.append(J_curr)

        if len(J) > 1 and abs(J[-2] - J[-1]) < tol:
            break

    return x, np.array(J)


Y_train, X_train = generate_synthetic_data(H_mat, num_samples=10000)
Y_val, X_val = generate_synthetic_data(H_mat, num_samples=1000)
train_loader = DataLoader(TensorDataset(Y_train, X_train), batch_size=64, shuffle=True)

# One coordinate update per layer, so we use more layers than LISTA.
model = LCODNetwork(x_dim=N, y_dim=Ny, B_init=B_init, S_init=S_init, T_init=T_init, num_layers=60)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

print("Training LCOD network...")
epochs = 15
train_loss_hist, val_loss_hist = [], []
for epoch in tqdm(range(epochs)):
    model.train()
    train_loss = 0.0

    for batch_y, batch_x in train_loader:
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
        val_output = model(Y_val)
        val_loss = criterion(val_output, X_val).item()
        val_loss_hist.append(val_loss)


x_true = np.zeros(N)
x_true[7] = 1.25
x_true[27] = 1.18
x_true[32] = 1.55
x_true[68] = 1.88
x_true[88] = 1.20

y_clean = H_mat @ x_true
np.random.seed(42)
noise = np.random.normal(0, 0.03, len(y_clean))
y_test = y_clean + noise

print("\nRunning benchmark 500 times")
model.eval()
repeats = 500
total_cod_time, total_lcod_time = 0.0, 0.0

for _ in range(repeats):
    start = perf_counter()
    x_cod, _ = run_cod(y_test, H_mat, lambda_param, sweeps=200)
    end = perf_counter()
    total_cod_time += end - start

    with torch.no_grad():
        y_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(0)
        start = perf_counter()
        x_lcod_tensor = model(y_tensor)
        end = perf_counter()
        total_lcod_time += end - start
        x_lcod = x_lcod_tensor.squeeze(0).numpy()

avg_cod_ms = (total_cod_time / repeats) * 1000.0
avg_lcod_ms = (total_lcod_time / repeats) * 1000.0

cod_mse = np.mean((x_cod - x_true) ** 2)
lcod_mse = np.mean((x_lcod - x_true) ** 2)

print(f"Avg COD time: {avg_cod_ms:.4f} ms")
print(f"Avg LCOD time: {avg_lcod_ms:.4f} ms")
print(f"COD MSE: {cod_mse:.6f}")
print(f"LCOD MSE: {lcod_mse:.6f}")


plt.figure(figsize=(12, 10))

plt.subplot(4, 1, 1)
plt.stem(x_true, linefmt="k-", markerfmt="ko", basefmt="k-")
plt.title("SPARSE SIGNAL")
plt.xlim(0, N)
plt.ylim(0, 2.2)

plt.subplot(4, 1, 2)
plt.stem(y_test, linefmt="k-", markerfmt="ko", basefmt="k-")
plt.title("OBSERVED SIGNAL")
plt.xlim(0, Ny)

plt.subplot(4, 1, 3)
plt.stem(x_cod, linefmt="k-", markerfmt="ko", basefmt="k-")
plt.title(f"RESTORED SIGNAL VIA COD ({avg_cod_ms:.3f} ms avg)")
plt.xlim(0, N)
plt.ylim(0, 2.2)

plt.subplot(4, 1, 4)
plt.stem(x_lcod, linefmt="k-", markerfmt="ko", basefmt="k-")
plt.title(f"RESTORED SIGNAL VIA LCOD ({avg_lcod_ms:.3f} ms avg)")
plt.xlim(0, N)
plt.ylim(0, 2.2)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
plt.plot(train_loss_hist, label="train")
plt.plot(val_loss_hist, label="val")
plt.title("LCOD LOSS CURVE")
plt.legend()
plt.show()
