# Chain rule by hand vs. a numeric nudge. Plain Python, CPU.
w, x, b, y = 0.5, 3.0, 0.2, 2.0          # weight, input, bias, target
p = w * x + b                             # forward: prediction
err = p - y
loss = err ** 2
# backward, one link at a time
dloss_derr = 2 * err
derr_dp = 1.0
dp_dw = x
dloss_dw = dloss_derr * derr_dp * dp_dw   # chain rule: multiply the links
# check: nudge w a little and watch the loss move
h = 1e-6
loss_up = ((w + h) * x + b - y) ** 2
print(f"nudge size h = {h:g}")
print(f"prediction {p:.2f}  loss {loss:.4f}")
print(f"chain rule  dloss/dw = {dloss_dw:.4f}")
print(f"nudge test  dloss/dw = {(loss_up - loss) / h:.4f}")
