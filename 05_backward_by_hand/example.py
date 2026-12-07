# Cross-entropy gradient by hand (softmax minus one-hot) vs. autograd. CPU only.
import torch
torch.manual_seed(0)
logits = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)   # 4 rows, 3 classes
target = torch.tensor([0, 2, 1, 2])
loss = torch.nn.functional.cross_entropy(logits, target)
loss.backward()
by_hand = torch.softmax(logits.detach(), 1)
by_hand[torch.arange(4), target] -= 1
by_hand /= 4                                                          # mean over rows
print(f"{logits.shape[0]} rows, {logits.shape[1]} classes")
print("autograd row 0:", [round(v, 4) for v in logits.grad[0].tolist()])
print("by hand  row 0:", [round(v, 4) for v in by_hand[0].tolist()])
print(f"max difference: {(logits.grad - by_hand).abs().max().item():.1e}")
