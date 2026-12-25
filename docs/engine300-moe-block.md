# engine-300: qwen4_moe_block (fused decode MoE)

## Замеры (cbsplit N=32, в модели, M4 Pro, qwen4-35b-a3b iq3_xxs, decode 41.3 tps)

Линейный слой (0.43 ms), по кускам:
- 3x MUL_MAT_ID late (iq1_m/iq2_xxs ...): 0.074 (gate+up) + ~0.045 (down) = ~0.12 ms  (29%)
- qkv q4_K 2048x12288: 0.069 (203 GB/s  - эталон)
- hc x4 (q6_K 8192x260 / 256x8192): 0.080 ms (86 GB/s)
- linear_attn_out (q4_K 4096x2048): 0.034 (130 GB/s)
- qwen4_step: 0.014, router+argsort ~0.03, rest ~0.02

test-backend-ops: MUL_MAT_ID iq, 8 experts, m=512,k=2048: 31-37 us (57 GB/s);
single iq1_m 512x2048: 8.2 us; q8_0 same shape: 5.6 us (198 GB/s).
t(n_used) = 4.3 + 4.0*n  -> marginal 4.0 us/expert-matrix = 57 GB/s.
iq1_m n_used=1: 8.31; 2: 12.84; 8: 36.13.
iq-ядро не реагирует на перестройку математики (v2 float4: 38.7, v3 float2 таблица: 40.5 vs 41.3 base)
и не реагирует на nr0 (4/8/16) / nsg (1/2/4).

Прочие провалы:
- CPU slots fast-path (22% hit) - tps ноль.
- PROTECTED_SLOTS 24->64 (hit 22%->52%) - tps ноль (miss path бесплатен).
- q6_K hc: nr0=1 nsg=2 - -3 us/layer (шум).

## План блока (один Metal dispatch на весь MoE слоя)

Вход: x [2048] f32 (выход hc_mixed), w_r (router q8_0 2048x256),
      gate/up/down expert weights (тип по слою: iq1_m/iq2_xxs/iq2_xs/iq2_s/iq3_xxs/iq3_s),
      slot-ids [8] (через GPU slots: table[256] ids -> slot).

Шаги одного кернела (threadgroup = 1024 потока? / несколько TG):
1. router logits: w_r . x -> 256
2. top-8 (sort 256), softmax over top-8 -> weights[8]
3. для 8 экспертов: gate[512] = w_g[e].x, up[512] = w_u[e].x
4. h[512] = silu(gate)*up (swiglu)
5. down[2048] = w_d[e].h; out += weight[e] * down
6. (+ shared expert: отдельная ветка; + shared_expert_gate)

Всё в одном kernel: активации в threadgroup memory (2048*4=8KB + 512*4=2KB),
никаких промежуточных записей в DRAM; один dispatch вместо ~15 узлов.

Цель: experts 0.12 -> 0.035 ms/layer (-3.6 ms/token) => ~48-52 tps.
