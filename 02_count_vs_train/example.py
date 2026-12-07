# Next event after each event in a toy audit log: count it, then train it.
import numpy as np
log = ("proposed approved fill proposed rejected proposed approved fill "
       "proposed approved fill proposed rejected proposed blocked").split()
ev = sorted(set(log)); ix = {e: i for i, e in enumerate(ev)}; k = len(ev)
pairs = [(ix[a], ix[b]) for a, b in zip(log, log[1:])]
# 1) counting
C = np.zeros((k, k))
for a, b in pairs: C[a, b] += 1
P = C / C.sum(1, keepdims=True).clip(min=1)
nll_count = -np.mean([np.log(P[a, b]) for a, b in pairs])
# 2) a one-layer net (a table of logits) trained by gradient descent
W = np.zeros((k, k))
for step in range(3000):
    Z = np.exp(W - W.max(1, keepdims=True)); Q = Z / Z.sum(1, keepdims=True)
    G = np.zeros_like(W)
    for a, b in pairs: G[a] += Q[a]; G[a, b] -= 1
    W -= 1.0 * G / len(pairs)
nll_train = -np.mean([np.log(Q[a, b]) for a, b in pairs])
print(f"{len(log)} events, {len(pairs)} pairs, {step+1} gradient steps")
print("after 'proposed':", {e: round(float(P[ix['proposed'], ix[e]]), 2) for e in ev})
print("trained          :", {e: round(float(Q[ix['proposed'], ix[e]]), 2) for e in ev})
print(f"loss by counting {nll_count:.4f}   loss by training {nll_train:.4f}")
