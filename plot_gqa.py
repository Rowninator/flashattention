"""GQA vs. MHA side by side plot for the Track 1 write up.

Reads gqa_memory_results.txt, gqa_speed_results.txt and gqa_quality_results.txt
from the repo folder and saves gqa_comparison.png with units on every axis.
All three were measured with torch 2.14.0+cpu (CPU only).
"""
import re

import matplotlib.pyplot as plt

MHA_COLOR, GQA_COLOR = "#1f77b4", "#ff7f0e"


def read(path):
    with open(path) as f:
        return f.read()


# Memory (8 query heads, 8 vs. 2 KV heads)
mem = read("gqa_memory_results.txt")
mha_bytes = int(re.search(r"Multihead Attention cache size:\s*(\d+)", mem).group(1))
gqa_bytes = int(re.search(r"Grouped Query Attention cache size:\s*(\d+)", mem).group(1))

# Speed (same 8 vs. 2 config)
spd = read("gqa_speed_results.txt")
steps = [int(x) for x in re.findall(r"Num new steps:\s*(\d+)", spd)]
mha_s = [float(x) for x in re.findall(r"Multihead Attention time:\s*([\d.]+)", spd)]
gqa_s = [float(x) for x in re.findall(r"Grouped Query Attention time:\s*([\d.]+)", spd)]

# Quality (separate config: 4 query heads, 4 vs. 2 KV heads)
qual = read("gqa_quality_results.txt")
mha_ppl = float(re.search(r"Original MHA:.*?ppl\s*([\d.]+)", qual).group(1))
gqa_ppl = float(re.search(r"uptrained GQA:.*?ppl\s*([\d.]+)", qual).group(1))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))

ax = axes[0]
vals = [mha_bytes / 1024, gqa_bytes / 1024]
bars = ax.bar(["MHA\n(8 KV heads)", "GQA\n(2 KV heads)"], vals, color=[MHA_COLOR, GQA_COLOR])
ax.bar_label(bars, labels=[f"{v:,.0f} KiB" for v in vals], padding=3)
ax.set_ylabel("KV cache size (KiB)")
ax.set_ylim(0, max(vals) * 1.2)
ax.set_title(f"Memory: {mha_bytes / gqa_bytes:.0f}x smaller cache\n(8 query heads)")

ax = axes[1]
ax.plot(steps, [t * 1000 for t in mha_s], marker="o", color=MHA_COLOR, label="MHA (8 KV heads)")
ax.plot(steps, [t * 1000 for t in gqa_s], marker="o", color=GQA_COLOR, label="GQA (2 KV heads)")
ax.set_xlabel("New decoding steps (tokens)")
ax.set_ylabel("Time (ms)")
ax.set_ylim(0, max(mha_s + gqa_s) * 1000 * 1.2)
ratios = [m / g for m, g in zip(mha_s, gqa_s)]
ax.set_title(f"Speed on CPU: {min(ratios):.2f}x to {max(ratios):.2f}x\n(MHA time / GQA time)")
ax.grid(True, alpha=0.3)
ax.legend()

ax = axes[2]
vals = [mha_ppl, gqa_ppl]
bars = ax.bar(["MHA\n(4 KV heads)", "GQA, uptrained\n(2 KV heads)"], vals, color=[MHA_COLOR, GQA_COLOR])
ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=3)
ax.set_ylabel("Validation perplexity (unitless, lower is better)")
ax.set_ylim(0, max(vals) * 1.2)
ax.set_title(f"Quality: perplexity {gqa_ppl / mha_ppl:.2f}x higher before further training\n(separate model, 4 query heads)", fontsize=10)

fig.suptitle("GQA vs. MHA (torch 2.14.0+cpu, CPU only)")
fig.tight_layout()
fig.savefig("gqa_comparison.png", dpi=150)
print(f"gqa_comparison.png: cache {mha_bytes:,} to {gqa_bytes:,} bytes; "
      f"speed {min(ratios):.2f}x to {max(ratios):.2f}x; "
      f"perplexity {mha_ppl:.2f} to {gqa_ppl:.2f}")
