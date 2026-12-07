# Self-attention weights for 4 bars, with and without the causal mask.
import numpy as np
rng = np.random.default_rng(3)
T, d = 4, 8
q, k = rng.normal(size=(T, d)), rng.normal(size=(T, d))
s = q @ k.T / np.sqrt(d)
def softmax(a): a = a - a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)
np.set_printoptions(precision=2, suppress=True)
print("no mask: row = bar asking, column = bar it reads\n", softmax(s))
s_masked = np.where(np.tril(np.ones((T, T))) == 1, s, -np.inf)
print("causal mask:\n", softmax(s_masked))
