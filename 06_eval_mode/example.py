# BatchNorm left in training mode: one row's answer depends on its batch. CPU only.
import torch
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1))
row = torch.tensor([[1.0, 0.5, -0.2]])
calm = torch.cat([row, torch.randn(7, 3) * 0.1])     # same row, quiet neighbours
wild = torch.cat([row, torch.randn(7, 3) * 5.0])     # same row, noisy neighbours
with torch.no_grad():
    net.train()
    print(f"train mode: calm batch {net(calm)[0].item():+.3f}  wild batch {net(wild)[0].item():+.3f}")
    net.eval()
    print(f"eval mode : calm batch {net(calm)[0].item():+.3f}  wild batch {net(wild)[0].item():+.3f}")
