# Track 1 write up: attention from scratch

Attention, multi head attention, a KV cache and grouped query attention (GQA), each written by hand in PyTorch, then trained, checked and measured. Everything here ran on the CPU (torch `2.14.0+cpu`, `torch.cuda.is_available()` False).

## What was built

1. **Scaled dot product attention**, with scores divided by √d_k.
2. **Multi head attention (MHA):** split into heads, reshape, attend, concatenate (`attention.py`).
3. **Causal masking**, so each token attends only to itself and earlier tokens.
4. **A small GPT style decoder** (`model.py`, `transformer_block.py`): 4 layers, 4 heads, d_model 128, d_ff 512, GPT 2 tokenizer (50,257 tokens), trained on Tiny Shakespeare for 3,000 steps (`train.py`).
5. **A KV cache** for generation, so each new token reuses the keys and values of earlier tokens instead of recomputing them.
6. **Grouped query attention** (`GroupedQueryAttention` in `attention.py`): several query heads share one K and V head. The GQA model was converted from the trained MHA weights (`uptrain.py`) with no further training.

## How it was validated

1. **MHA against PyTorch:** [TODO: script name and max absolute difference against `torch.nn.MultiheadAttention`]
2. **Causal mask:** a perturbation test. Changing future tokens leaves the outputs for earlier positions unchanged.
3. **Starting loss:** validation loss at step 0 was 10.77, and ln(50,257) = 10.82. The untrained model started almost exactly at uniform guessing over the vocabulary, which is what a correctly initialized model should do.
4. **GQA cache size by hand:** the bytes per token worked out by hand (table below) predict the measured cache sizes exactly. 819,200 / 4,096 = 200 tokens and 204,800 / 1,024 = 200 tokens, the same number of cached tokens for both.

## What was measured

### Training

![Perplexity vs. training step](perplexity_vs_step.png)

Validation perplexity fell from 47,610 at step 0 to about 126 at its best (step 2,200, loss 4.84), then rose to 162.2 by step 2,999 (loss 5.09) while training loss kept falling. The model started to overfit after step 2,200. Source: `loss_log.csv`.

### KV cache

![KV cache speedup vs. tokens generated](kv_cache_speedup.png)

Cached generation ran **1.59× to 1.77×** faster than uncached generation at 10, 50, 100 and 200 new tokens. The benchmark uses its own small model (vocabulary 50, d_model 128, 4 heads, 4 layers), not the trained one. Source: `benchmark_kv_cache.py`, `kv_cache_benchmark_results.txt`.

### GQA vs. MHA

![GQA vs. MHA: memory, speed and quality](gqa_comparison.png)

Memory and speed come from one config (d_model 512, 8 query heads, 8 vs. 2 KV heads). Quality comes from a separate config, the trained model (d_model 128, 4 query heads, 4 vs. 2 KV heads).

KV cache bytes per token per layer, float32 (4 bytes per value), head dim 512 / 8 = 64:

| Attention | Query heads | KV heads | Bytes per token per layer |
| --- | --- | --- | --- |
| MHA | 8 | 8 | 2 × 8 × 64 × 4 = 4,096 |
| GQA | 8 | 2 | 2 × 2 × 64 × 4 = 1,024 |

My GQA uses 2 KV heads while MHA used 8, so the cache stores 4× fewer bytes per token, because each token stores one K and one V per KV head, and 8 / 2 = 4. Each KV head is shared by 4 query heads, so the cache drops from 4,096 to 1,024 bytes per token per layer. These numbers come from the 8 → 2 memory benchmark. The quality cost was measured on a separate 4 → 2 config.

| Measure | MHA | GQA | Result |
| --- | --- | --- | --- |
| KV cache size (8 → 2) | 819,200 bytes | 204,800 bytes | 4× smaller |
| Time, 10 / 20 / 50 decoding steps (8 → 2) | 1.19 / 2.68 / 5.80 ms | 1.28 / 2.47 / 7.30 ms | 0.93× / 1.09× / 0.79× (no speedup) |
| Validation perplexity (4 → 2) | 143.12 | 299.67 | 2.09× higher before further training |

**Speed:** GQA was not faster on the CPU. A suspected cause, not yet tested: `attention.py` uses `repeat_interleave` to copy K and V back to the full number of heads before attention, so GQA does the same math as MHA plus the copy. GQA saves time when reading the cache from memory is the bottleneck (large batches, long contexts, a GPU), which this small CPU test is not. Timings this short (about 1 to 7 ms) are also noisy. An earlier run recorded 1.2× to 1.6×, but its output was never saved, and this rerun did not reproduce it.

**Quality:** converting MHA to GQA with no further training doubled perplexity. The GQA paper recovers most of that loss with a short period of further training ("uptraining"), which was not done here.

Sources: `benchmark_gqa.py`, `benchmark_gqa_speed.py`, `benchmark_gqa_quality.py` and their `gqa_*_results.txt` files.

## What I'd do differently

1. Next time I would save every benchmark's output to a file as it runs, because my GQA results only ever printed to the console, and when I reran them the recorded 1.2 to 1.6× speedup came out as 0.79 to 1.09×.
2. Next time I would build my venv on a regular Python install, because the Python bundled with Codex broke and stopped every script from running.

## Open before commit

1. The MHA validation number (item 1 under "How it was validated").
2. Which checkpoint the GQA quality run used. Its MHA validation loss (4.9637) matches neither the best (4.84) nor the final (5.09) loss in `loss_log.csv`, so it may come from a different checkpoint or a different validation sample.
