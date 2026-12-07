# Train loss keeps falling with model size; held-out loss does not.
import numpy as np
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 40)); y = np.sin(3 * x) + rng.normal(0, 0.3, 40)
tr, dv = np.arange(40) % 4 != 0, np.arange(40) % 4 == 0      # 30 train, 10 held out
print(f"{len(x)} points: {tr.sum()} for fitting, {dv.sum()} held out")
for deg in [1, 3, 9, 15]:
    c = np.polyfit(x[tr], y[tr], deg)
    mse = lambda m: np.mean((np.polyval(c, x[m]) - y[m]) ** 2)
    print(f"degree {deg:2d}  train {mse(tr):.3f}  held-out {mse(dv):.3f}")
