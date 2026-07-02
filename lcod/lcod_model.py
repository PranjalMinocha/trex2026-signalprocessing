import torch
import torch.nn as nn


class LCODLayer(nn.Module):
    def __init__(self, x_dim, y_dim, B_init, S_init, T_init):
        super(LCODLayer, self).__init__()
        self.B = nn.Linear(y_dim, x_dim, bias=False)
        self.S = nn.Linear(x_dim, x_dim, bias=False)

        # Per-coordinate threshold is more flexible than a single scalar.
        self.thr = nn.Parameter(torch.full((x_dim,), float(T_init), dtype=torch.float32))

        with torch.no_grad():
            self.B.weight.copy_(torch.tensor(B_init, dtype=torch.float32))
            self.S.weight.copy_(torch.tensor(S_init, dtype=torch.float32))

    def forward(self, x, y):
        z = self.S(x) + self.B(y)
        thr_abs = torch.abs(self.thr)
        z_abs = torch.abs(z)
        x_soft = torch.sign(z) * torch.relu(z_abs - thr_abs)

        # Select a single coordinate per sample (largest threshold violation).
        violation = z_abs - thr_abs
        max_violation, idx = torch.max(violation, dim=1)

        x_next = x.clone()
        idx_col = idx.unsqueeze(1)
        picked_val = x_soft.gather(1, idx_col)

        update_mask = (max_violation > 0).float().unsqueeze(1)
        current_val = x.gather(1, idx_col)
        new_val = update_mask * picked_val + (1.0 - update_mask) * current_val
        x_next.scatter_(1, idx_col, new_val)
        return x_next


class LCODNetwork(nn.Module):
    def __init__(self, x_dim, y_dim, B_init, S_init, T_init, num_layers=60):
        super(LCODNetwork, self).__init__()
        self.x_dim = x_dim
        self.layers = nn.ModuleList([
            LCODLayer(x_dim, y_dim, B_init, S_init, T_init)
            for _ in range(num_layers)
        ])

    def forward(self, y):
        batch_size = y.size(0)
        x = torch.zeros(batch_size, self.x_dim, device=y.device)

        for layer in self.layers:
            x = layer(x, y)
        return x
