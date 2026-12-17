"""Checkpoint 1.2: compare my MultiheadAttention with torch.nn.MultiheadAttention.

Copies my layer's weights into PyTorch's layer, runs both on the same input
(with and without a causal mask), and prints the largest absolute difference
in the outputs and in every gradient. Saves the printout to
mha_vs_torch_results.txt.
"""
import sys

import torch
import torch.nn as nn

from attention import MultiheadAttention, make_causal_mask

D_MODEL, NUM_HEADS, BATCH, SEQ = 128, 4, 2, 10  # same d_model and heads as the trained model


def compare(dtype, use_mask):
    torch.manual_seed(0)
    mine = MultiheadAttention(D_MODEL, NUM_HEADS).to(dtype)
    ref = nn.MultiheadAttention(D_MODEL, NUM_HEADS, batch_first=True).to(dtype)

    # PyTorch stores Q, K and V projections stacked in one matrix: [Wq; Wk; Wv]
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.wq.weight, mine.wk.weight, mine.wv.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.wq.bias, mine.wk.bias, mine.wv.bias]))
        ref.out_proj.weight.copy_(mine.wo.weight)
        ref.out_proj.bias.copy_(mine.wo.bias)

    x = torch.randn(BATCH, SEQ, D_MODEL, dtype=dtype)
    x_mine = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)
    mask = make_causal_mask(SEQ).to(dtype) if use_mask else None

    out_mine, _, _ = mine(x_mine, x_mine, x_mine, mask=mask)
    out_ref, _ = ref(x_ref, x_ref, x_ref, attn_mask=mask, need_weights=False)

    # Same arbitrary loss on both, so the gradients can be compared
    upstream = torch.randn_like(out_mine)
    (out_mine * upstream).sum().backward()
    (out_ref * upstream).sum().backward()

    d = D_MODEL
    g_in = ref.in_proj_weight.grad
    g_in_b = ref.in_proj_bias.grad
    rows = [
        ("output", out_mine, out_ref),
        ("grad input x", x_mine.grad, x_ref.grad),
        ("grad wq.weight", mine.wq.weight.grad, g_in[:d]),
        ("grad wk.weight", mine.wk.weight.grad, g_in[d:2 * d]),
        ("grad wv.weight", mine.wv.weight.grad, g_in[2 * d:]),
        ("grad q/k/v biases", torch.cat([mine.wq.bias.grad, mine.wk.bias.grad, mine.wv.bias.grad]), g_in_b),
        ("grad wo.weight", mine.wo.weight.grad, ref.out_proj.weight.grad),
        ("grad wo.bias", mine.wo.bias.grad, ref.out_proj.bias.grad),
    ]
    label = f"{str(dtype).replace('torch.', '')}, {'causal mask' if use_mask else 'no mask'}"
    lines = [f"== {label} (d_model {D_MODEL}, {NUM_HEADS} heads, batch {BATCH}, seq {SEQ})"]
    worst = 0.0
    for name, a, b in rows:
        diff = (a - b).abs().max().item()
        worst = max(worst, diff)
        lines.append(f"  {name:<18} max abs diff {diff:.3e}")
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    lines.append(f"  largest difference {worst:.3e}, within {tol:.0e}: {worst < tol}")
    return lines


out = [f"torch {torch.__version__}"]
for dtype in (torch.float32, torch.float64):
    for use_mask in (False, True):
        out += compare(dtype, use_mask)

text = "\n".join(out)
print(text)
with open("mha_vs_torch_results.txt", "w") as f:
    f.write(text + "\n")
