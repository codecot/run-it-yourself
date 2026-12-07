# Before training: what loss should a model that knows nothing have?
import numpy as np
rng = np.random.default_rng(1)
k, n, d = 10, 1000, 50                       # 10 classes, 1000 rows, 50 inputs
X = rng.normal(size=(n, d)); y = rng.integers(0, k, n)
def first_loss(scale):
    W = rng.normal(size=(d, k)) * scale
    z = X @ W; z -= z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return -np.mean(np.log(p[np.arange(n), y]))
print(f"expected for a blind guess: ln(10) = {np.log(k):.3f}")
print(f"weights scale 1.0  -> first loss {first_loss(1.0):.3f}")
print(f"weights scale 0.01 -> first loss {first_loss(0.01):.3f}")
