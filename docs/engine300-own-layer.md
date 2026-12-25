# engine-300: own qwen4 decode layer (design)

## Why
Decode: 24.1 ms/token (41.3 tps) on the 13.7 GB slim file, 27.9 ms (36 tps) on IQ3_XXS.
Traffic 2.5 GB/token -> at 200 GB/s = 12.5 ms (80 tps). All per-kernel tuning attempts
(iq math v2..v8, nr0/nsg, threadgroup tables, fuses, slots, K-quant) did not move it.
Current graph: ~40 dispatches per layer, dozens of tiny dispatches, low ALU utilisation (~6%).

## Goal
Replace the llama.cpp qwen4 decode graph with a small set of OWN Metal kernels:
4 kernels per layer instead of ~40 dispatches.

## Per-layer blocks (linear-attn layer)
1. `qwen4_hc_block`   : hc-attn and hc-ffn pairs
   (norm[2048,4] -> q6_K 8192x260 -> scale*silu -> q6_K 256x8192 -> hc_mixed)
2. `qwen4_linattn_block` : qkv q4_K 12288x2048 -> conv/silu -> L2_norm x2 -> softplus/sigmoid
   -> gate -> qwen4_step -> out q4_K 4096x2048
3. `qwen4_moe_block`  : router (2x q8_0 2048x256) -> top8 -> gate/up (iq*, 8 experts) -> swiglu
   -> down -> + shared expert -> ffn_out
4. (hc block again)

## Phase plan
P0. Capture per-layer shapes/types/strides from the current [graph] dump; golden outputs
    for 1 token from the current engine (fp32 dumps of block inputs/outputs).
P1. `qwen4_hc_block` prototype (smallest, self-contained; q6_K weights; compare vs golden).
P2. `qwen4_moe_block` (biggest: 0.12 ms/layer incl. router; target 0.035).
P3. `qwen4_linattn_block` (0.14 ms/layer).
P4. Wire into llama-graph behind env; verify text equality; measure tps.

## Design constraints
- Weights stay in the GGUF format (iq*/q6_K/q4_K) - no re-quantization.
- One command buffer per token; blocks chained by dependencies only (no intermediate CB splits).
- Activations stay in threadgroup memory inside each block.
- Baseline numbers to beat per layer: hc 0.047, linattn 0.14, moe 0.12, router 0.03 -> 0.43 ms/layer.
