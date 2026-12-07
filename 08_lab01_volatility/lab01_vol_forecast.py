"""Lab 01. Train a small neural network to forecast next-day volatility,
compare it with the EWMA baseline (RiskMetrics), backtest 99% VaR.
Data is SIMULATED (no download): log-variance follows an AR(1) with its own noise,
negative returns push volatility up more than positive ones, shocks are fat-tailed.
Because the data is simulated, the true volatility is known and the error can be measured.
"""
import math, json, time, sys
import numpy as np, torch, torch.nn as nn

out_dir = sys.argv[1]
torch.manual_seed(7); rng = np.random.default_rng(7)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- 1. data ----------
N, T, W = 300, 3000, 60                      # assets, days, look-back window
mu, phi, sig_eta, a_lev, a_mag, df = math.log(1.0), 0.97, 0.10, -0.10, 0.12, 5
z = rng.standard_t(df, size=(N, T)) * math.sqrt((df - 2) / df)   # unit-variance fat tails
e_abs = np.abs(z).mean()
eta = rng.standard_normal((N, T))
h = np.full((N, T), mu)
for t in range(1, T):
    h[:, t] = mu + phi * (h[:, t-1] - mu) + sig_eta * eta[:, t] \
              + a_lev * z[:, t-1] + a_mag * (np.abs(z[:, t-1]) - e_abs)
r = np.exp(h / 2) * z                        # daily returns in percent, ~1% typical vol
true_vol = np.exp(h / 2)

# ---------- 2. split BY TIME (never shuffle days across the split) ----------
t_train, t_val = 2100, 2550                  # train: days 60..2099, val: 2100..2549, test: 2550..2999
R = torch.tensor(r, dtype=torch.float32, device=dev)
win = R.unfold(1, W, 1)[:, : T - W, :]       # win[a, j] = r[a, j:j+W], target day = j+W
tgt = R[:, W:]
def part(lo, hi):
    a, j = torch.meshgrid(torch.arange(N, device=dev), torch.arange(lo - W, hi - W, device=dev), indexing="ij")
    return a.reshape(-1), j.reshape(-1)
idx = {"train": part(W, t_train), "val": part(t_train, t_val), "test": part(t_val, T)}

# ---------- 3. baselines ----------
def ewma(lam):
    v = np.empty_like(r); v[:, 0] = r[:, :W].var(axis=1)
    for t in range(1, T):
        v[:, t] = lam * v[:, t-1] + (1 - lam) * r[:, t-1] ** 2
    return v
def qlike(v, lo, hi):                        # Gaussian negative log-likelihood, lower is better
    return float(np.mean(np.log(v[:, lo:hi]) + r[:, lo:hi] ** 2 / v[:, lo:hi]))
grid = [round(x, 3) for x in np.arange(0.80, 0.991, 0.01)]
lam_best = min(grid, key=lambda l: qlike(ewma(l), W, t_train))   # tuned on train only
v_e94, v_etuned = ewma(0.94), ewma(lam_best)
v_const = np.repeat(r[:, :t_train].var(axis=1, keepdims=True), T, axis=1)

# ---------- 4. model ----------
class VolNet(nn.Module):
    def __init__(s, hid=32):
        super().__init__(); s.gru = nn.GRU(2, hid, batch_first=True); s.head = nn.Linear(hid, 1)
    def forward(s, x):                       # x: (batch, W) returns
        base = torch.log((x ** 2).mean(1) + 1e-6)          # start from the plain window variance
        o, _ = s.gru(torch.stack([x, x.abs()], dim=2))
        return base + s.head(o[:, -1]).squeeze(1)          # the network learns the correction
net = VolNet().to(dev); opt = torch.optim.Adam(net.parameters(), lr=2e-3)
n_params = sum(p.numel() for p in net.parameters())
def loss_fn(logv, y): return (logv + y ** 2 / torch.exp(logv)).mean()
def evaluate(name, bs=65536):
    a, j = idx[name]; tot = 0.0; outs = []
    with torch.no_grad():
        for k in range(0, len(a), bs):
            lv = net(win[a[k:k+bs], j[k:k+bs]]); outs.append(lv)
            tot += loss_fn(lv, tgt[a[k:k+bs], j[k:k+bs]]).item() * len(lv)
    return tot / len(a), torch.cat(outs)

# ---------- 5. training loop with early stopping ----------
hist, best, best_state, bad, t0 = [], 1e9, None, 0, time.time()
a_tr, j_tr = idx["train"]
for ep in range(1, 31):
    net.train(); perm = torch.randperm(len(a_tr), device=dev); run = 0.0; nb = 0
    for k in range(0, len(perm), 4096):
        p = perm[k:k+4096]
        loss = loss_fn(net(win[a_tr[p], j_tr[p]]), tgt[a_tr[p], j_tr[p]])
        opt.zero_grad(); loss.backward(); opt.step(); run += loss.item(); nb += 1
    net.eval(); vl, _ = evaluate("val"); hist.append((ep, run / nb, vl))
    print(f"epoch {ep:2d}  train {run/nb:.4f}  val {vl:.4f}", flush=True)
    if vl < best - 1e-4: best, bad, best_state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= 3: break
train_sec = time.time() - t0
net.load_state_dict(best_state); net.eval()

# ---------- 6. test: forecast quality and VaR backtest ----------
v_nn = np.full((N, T), np.nan)
for name, (lo, hi) in {"val": (t_train, t_val), "test": (t_val, T)}.items():
    v_nn[:, lo:hi] = torch.exp(evaluate(name)[1]).reshape(N, hi - lo).cpu().numpy()
def report(v):
    lo, hi = t_val, T
    sres_val = (r[:, t_train:t_val] / np.sqrt(v[:, t_train:t_val])).ravel()
    q = np.quantile(sres_val, 0.01)                       # 1% quantile calibrated on validation
    exc = (r[:, lo:hi] < q * np.sqrt(v[:, lo:hi]))
    per_asset = exc.sum(axis=1)                           # exceptions per asset over 450 days, expected 4.5
    return {"qlike": round(qlike(v, lo, hi), 4),
            "rmse_vol_vs_truth": round(float(np.sqrt(np.mean((np.sqrt(v[:, lo:hi]) - true_vol[:, lo:hi]) ** 2))), 4),
            "var99_exception_rate_pct": round(float(exc.mean() * 100), 3),
            "assets_with_10plus_exceptions": int((per_asset >= 10).sum())}
res = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "train_seconds": round(train_sec, 1),
       "epochs_run": len(hist), "params": n_params, "train_samples": int(len(a_tr)),
       "test_samples": N * (T - t_val), "ewma_lambda_tuned": lam_best,
       "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else 0,
       "models": {"constant_vol": report(v_const), "ewma_0.94": report(v_e94),
                  f"ewma_{lam_best}": report(v_etuned), "neural_net": report(v_nn)}}
json.dump(res, open(f"{out_dir}/lab01_result.json", "w"), indent=1); print(json.dumps(res, indent=1))

# ---------- 7. picture ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 2.2]})
ax[0].plot([h_[0] for h_ in hist], [h_[1] for h_ in hist], label="train"); ax[0].plot([h_[0] for h_ in hist], [h_[2] for h_ in hist], label="validation")
ax[0].set_title("Loss by epoch"); ax[0].set_xlabel("epoch"); ax[0].legend()
a0, days = 0, np.arange(t_val, T)
ax[1].plot(days, true_vol[a0, t_val:], color="black", lw=1.6, label="true volatility (known: simulated)")
ax[1].plot(days, np.sqrt(v_etuned[a0, t_val:]), color="tab:orange", lw=1.1, label=f"EWMA, lambda {lam_best}")
ax[1].plot(days, np.sqrt(v_nn[a0, t_val:]), color="tab:blue", lw=1.1, label="neural net")
ax[1].set_title("Test period, one asset: daily volatility, %"); ax[1].set_xlabel("day"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{out_dir}/lab01_vol_forecast.png", dpi=110)
