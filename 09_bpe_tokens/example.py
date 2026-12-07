# Byte-pair encoding on a toy log line: merge the most frequent pair, repeat.
from collections import Counter
text = "acme buy acme sell acme buy bolt buy acme sell"
ids = list(text.encode("utf-8"))
print(f"start: {len(ids)} tokens (one per byte)")
next_id = 256
for step in range(5):
    pair, n = Counter(zip(ids, ids[1:])).most_common(1)[0]
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair: out.append(next_id); i += 2
        else: out.append(ids[i]); i += 1
    ids = out
    print(f"merge {step+1}: {bytes([pair[0]]) if pair[0] < 256 else pair[0]!s:>6} + "
          f"{bytes([pair[1]]) if pair[1] < 256 else pair[1]!s:>6} -> {next_id}  ({n}x)  now {len(ids)} tokens")
    next_id += 1
for w in ["price", "ціна"]:
    print(f"'{w}': {len(w)} letters, {len(w.encode('utf-8'))} bytes")
