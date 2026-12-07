# Run It Yourself

Small scripts behind the "Run It Yourself" shorts. Each short makes one point about how neural networks work, and every number it quotes comes from the script in its folder. Run it and you get the same output.

| # | Folder | The point |
|---|---|---|
| 01 | `01_chain_rule` | Backprop is the chain rule: a gradient by hand matches a numeric nudge |
| 02 | `02_count_vs_train` | Counting and gradient descent learn the same next-event table |
| 03 | `03_held_out_split` | Train loss keeps falling with model size; held-out loss does not |
| 04 | `04_first_loss` | Check the loss at step zero: a model that knows nothing should score ln(classes) |
| 05 | `05_backward_by_hand` | Cross-entropy gradient written by hand matches autograd |
| 06 | `06_eval_mode` | BatchNorm left in training mode: one row's answer depends on its batch |
| 07 | `07_causal_mask` | The causal mask: a bar may only look at bars before it |
| 08 | `08_lab01_volatility` | A small network vs. EWMA for volatility, with a 99% VaR backtest, on simulated data |
| 09 | `09_bpe_tokens` | Byte-pair encoding on a log line |
| 10 | `10_grad_accumulation` | Gradient accumulation without dividing by the number of steps is off by that factor |

## Run

```
pip install numpy torch
python 01_chain_rule/example.py
```

Folders 01–07, 09 and 10 run on a CPU in seconds; `output.txt` next to each script is the recorded output.
Lab 01 takes an output folder: `python 08_lab01_volatility/lab01_vol_forecast.py out/` (uses a GPU if one is available). Its recorded result is `lab01_result.json` and the chart `lab01_vol_forecast.png`.

## Notes

- All data is synthetic or simulated. Nothing here is a model of any real market, and nothing here is investment advice.
- Seeds are fixed, so the outputs should match. Different library versions may change the last digits.

License: MIT.
