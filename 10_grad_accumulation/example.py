# Gradient accumulation: 4 micro-batches should equal one big batch. CPU only.
import torch
torch.manual_seed(0)
X, y = torch.randn(16, 5), torch.randn(16, 1)
def grad(divide):
    torch.manual_seed(1); m = torch.nn.Linear(5, 1)
    for chunk in range(4):
        xb, yb = X[chunk*4:(chunk+1)*4], y[chunk*4:(chunk+1)*4]
        loss = torch.nn.functional.mse_loss(m(xb), yb)
        (loss / 4 if divide else loss).backward()
    return m.weight.grad.norm().item()
torch.manual_seed(1); big = torch.nn.Linear(5, 1)
torch.nn.functional.mse_loss(big(X), y).backward()
print(f"one batch of 16       grad norm {big.weight.grad.norm().item():.4f}")
print(f"4 x 4, divided by 4   grad norm {grad(True):.4f}")
print(f"4 x 4, not divided    grad norm {grad(False):.4f}")
