"""Track 1 write up plots.

Reads loss_log.csv and kv_cache_benchmark_results.txt from the repo folder
and saves two figures with units on every axis:
  perplexity_vs_step.png
  kv_cache_speedup.png
"""
import csv
import math
import re

import matplotlib.pyplot as plt

# Perplexity vs. training step
steps, train_ppl, val_ppl = [], [], []
with open("loss_log.csv", newline="") as f:
    for row in csv.DictReader(f):
        steps.append(int(row["step"]))
        train_ppl.append(math.exp(float(row["train_loss"])))
        val_ppl.append(math.exp(float(row["val_loss"])))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(steps, train_ppl, marker="o", markersize=3, label="Train")
ax.plot(steps, val_ppl, marker="o", markersize=3, label="Validation")
ax.set_yscale("log")
ax.set_xlabel("Training step (optimizer updates)")
ax.set_ylabel("Perplexity (e^loss, unitless, log scale)")
ax.set_title("Perplexity vs. training step")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("perplexity_vs_step.png", dpi=150)
print(f"perplexity_vs_step.png: {len(steps)} points, "
      f"val perplexity {val_ppl[0]:,.0f} at step {steps[0]} to "
      f"{val_ppl[-1]:,.1f} at step {steps[-1]}")

# KV cache speedup vs. number of generated tokens
pattern = re.compile(
    r"Num new tokens:\s*(\d+)\s*\|\s*Uncached:\s*([\d.]+)s\s*\|"
    r"\s*Cached:\s*([\d.]+)s\s*\|\s*Speedup:\s*([\d.]+)x"
)
tokens, speedup = [], []
with open("kv_cache_benchmark_results.txt") as f:
    for line in f:
        m = pattern.search(line)
        if m:
            tokens.append(int(m.group(1)))
            speedup.append(float(m.group(4)))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(tokens, speedup, marker="o")
for x, y in zip(tokens, speedup):
    ax.annotate(f"{y:.2f}x", (x, y), textcoords="offset points",
                xytext=(0, 8), ha="center")
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="No speedup (1x)")
ax.set_xlabel("New tokens generated (tokens)")
ax.set_ylabel("Speedup (uncached time / cached time, x)")
ax.set_ylim(0, max(speedup) * 1.25)
ax.set_title("KV cache speedup vs. tokens generated")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("kv_cache_speedup.png", dpi=150)
print(f"kv_cache_speedup.png: {len(tokens)} points, "
      f"speedup {min(speedup):.2f}x to {max(speedup):.2f}x")
