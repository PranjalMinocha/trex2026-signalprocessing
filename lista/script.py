import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from time import perf_counter
from tqdm import tqdm

from lista_model import LISTANetwork

# Seeding for reproducibility
np.random.seed(42)
torch.manual_seed(42)

h = np.array([1, 2, 3, 4, 3, 2, 1]) / 16
N = 100             # Dimension of sparse signal x
Nh = len(h)
Ny = N + Nh - 1     # Dimension of observed signal y

# Construct explicit convolution matrix H (Size: Ny x N)
H_mat = np.zeros((Ny, N))
for i in range(Ny):
    for j in range(N):
        if 0 <= i - j < Nh:
            H_mat[i, j] = h[i - j]

# Analytical ISTA hyper-parameters
lambda_param = 0.1
alpha = 1.5
T_init = lambda_param / (2 * alpha)

# Weight initialization
B_init = (1.0 / alpha) * H_mat.T                            # Shape: (N, Ny)
S_init = np.eye(N) - (1.0 / alpha) * (H_mat.T @ H_mat)      # Shape: (N, N)

# Synthetic data generation
def generate_synthetic_data(H_matrix, num_samples=8000):
    Ny, N = H_matrix.shape
    X_data = np.zeros((num_samples, N))
    
    for i in range(num_samples):
        # Generate random active sparse spikes (5% sparsity)
        num_nonzero = np.random.randint(2, 7)
        idx = np.random.choice(N, num_nonzero, replace=False)
        X_data[i, idx] = np.random.uniform(1.0, 2.0, num_nonzero)
        
    # Apply forward operator and add Gaussian noise
    Y_data = X_data @ H_matrix.T
    noise = np.random.normal(0, 0.03, Y_data.shape)
    Y_data = Y_data + noise
    
    return (torch.tensor(Y_data, dtype=torch.float32), 
            torch.tensor(X_data, dtype=torch.float32))

Y_train, X_train = generate_synthetic_data(H_mat, num_samples=10000)
Y_val, X_val = generate_synthetic_data(H_mat, num_samples=1000)

# Dataloader
train_loader = DataLoader(TensorDataset(Y_train, X_train), batch_size=64, shuffle=True)

# 6-layer LISTA network
model = LISTANetwork(x_dim=N, y_dim=Ny, B_init=B_init, S_init=S_init, T_init=T_init, num_layers=6)

# Training
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Training LISTA network...")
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
    
    # Validation
    model.eval()
    with torch.no_grad():
        val_output = model(Y_val)
        val_loss = criterion(val_output, X_val).item()
        val_loss_hist.append(val_loss)

# True signal
x_true = np.zeros(N)
x_true[7] = 1.25
x_true[27] = 1.18
x_true[32] = 1.55
x_true[68] = 1.88
x_true[88] = 1.20

# Noisy observation
y_clean = H_mat @ x_true
np.random.seed(42)
noise = np.random.normal(0, 0.03, len(y_clean)) 
y_test = y_clean + noise

# Original ISTA
def run_ista(y, H, lambda_p, alpha_p, iterations):
    x = np.zeros(H.shape[1])
    T = lambda_p / (2 * alpha_p)
    for _ in range(iterations):
        Hx = H @ x
        grad = H.T @ (Hx - y)
        z = x - (grad / alpha_p)
        x = np.sign(z) * np.maximum(np.abs(z) - T, 0)
    return x

# Benchmark
print("\nRunning benchmark 1000 times")
model.eval()
total_ista_time, total_lista_time = 0, 0
for _ in range(1000):
    start = perf_counter()
    x_ista = run_ista(y_test, H_mat, lambda_param, alpha, iterations=500)
    end = perf_counter()

    ista_time = end - start
    total_ista_time += ista_time

    # LISTA
    with torch.no_grad():
        y_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(0)

        start = perf_counter()
        x_lista_tensor = model(y_tensor)
        end = perf_counter()

        lista_time = end - start
        total_lista_time += lista_time

        x_lista = x_lista_tensor.squeeze(0).numpy()

# perf_counter in seconds, not averaging for 1000 samples means converting to ms
print(f"Avg ISTA time: {total_ista_time} ms\nAvg LISTA time: {total_lista_time} ms")

# Visualization
plt.figure(figsize=(12, 10))

plt.subplot(4, 1, 1)
plt.stem(x_true, linefmt='k-', markerfmt='ko', basefmt='k-', label='True Spikes')
plt.title("SPARSE SIGNAL")
plt.xlim(0, N)
plt.ylim(0, 2.2)

plt.subplot(4, 1, 2)
plt.stem(y_test, linefmt='k-', markerfmt='ko', basefmt='k-', label='Noisy Observation')
plt.title("OBSERVED SIGNAL")
plt.xlim(0, Ny)

plt.subplot(4, 1, 3)
plt.stem(x_ista, linefmt='k-', markerfmt='ko', basefmt='k-', label='ISTA (500 steps)')
plt.title(f"RESTORED SIGNAL VIA ISTA ({total_ista_time:.2f} ms)")
plt.xlim(0, N)
plt.ylim(0, 2.2)

plt.subplot(4, 1, 4)
plt.stem(x_lista, linefmt='k-', markerfmt='ko', basefmt='k-', label='LISTA (6 layers)')
plt.title(f"RESTORED SIGNAL VIA LISTA ({total_lista_time:.2f} ms)")
plt.xlim(0, N)
plt.ylim(0, 2.2)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))

plt.plot(train_loss_hist, label="train")
plt.plot(val_loss_hist, label="val")
plt.title("LOSS CURVE")
plt.legend()
plt.show()