import torch
import torch.nn as nn

class LISTALayer(nn.Module):
    def __init__(self, x_dim, y_dim, B_init, S_init, T_init):
        super(LISTALayer, self).__init__()
        # Linear layers without biases to mimic matrix multiplication
        self.B = nn.Linear(y_dim, x_dim, bias=False)
        self.S = nn.Linear(x_dim, x_dim, bias=False)
        # Learnable threshold parameter (initialized to analytical ISTA threshold)
        self.thr = nn.Parameter(torch.tensor(T_init, dtype=torch.float32))
        
        # Initialize weights with analytical ISTA matrices
        with torch.no_grad():
            self.B.weight.copy_(torch.tensor(B_init, dtype=torch.float32))
            self.S.weight.copy_(torch.tensor(S_init, dtype=torch.float32))
            
    def forward(self, x, y):
        # S*x + B*y
        z = self.S(x) + self.B(y)
        # soft-thresholding: sign(z) * max(|z| - threshold, 0)
        return torch.sign(z) * torch.relu(torch.abs(z) - torch.abs(self.thr))

class LISTANetwork(nn.Module):
    def __init__(self, x_dim, y_dim, B_init, S_init, T_init, num_layers=6):
        super(LISTANetwork, self).__init__()
        self.x_dim = x_dim
        # Unrolled sequence of layers
        self.layers = nn.ModuleList([
            LISTALayer(x_dim, y_dim, B_init, S_init, T_init) 
            for _ in range(num_layers)
        ])
        
    def forward(self, y):
        batch_size = y.size(0)
        # Initialize sparse signal x_0 to zeros
        x = torch.zeros(batch_size, self.x_dim, device=y.device)
        
        # Pass sequentially through the unrolled iterations
        for layer in self.layers:
            x = layer(x, y)
        return x