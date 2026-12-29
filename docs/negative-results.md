# What does not work on GP100, and the rule that explains it

Two plausible optimisations were tried and both lost. They are recorded because
the reason they lost is a general property of this card, and it predicts which
future changes are worth attempting.

## The rule

**Launch-count reductions buy nothing here. Instruction-count reductions are
everything.**

| change | mechanism | result |
|---|---|---|
| CUDA graphs | 4572 -> 254 kernel launches per token | **-1.4%** |
| MMVQ fusion | -4992 launches, +instructions in the hot loop | **-2.1%** |
| patch 0002 (GP100 MMVQ table) | fewer instructions per weight | **+17 to +33%** |
| f16 KV cache | fp16 unit instead of emulated `dp4a` | **+24%** |

Every measurement below is one binary with the behaviour toggled by an
environment variable, so there is no cross-build confound; mirrored ordering;
cooldown gate before each arm.

---

## 1. CUDA graphs — enabled, works, costs 1.4%

`ggml_cuda_graph_set_enabled` disables CUDA graphs for `cc < GGML_CUDA_CC_VOLTA`.
That is not a capability test — `cudaGraph*` is CUDA 10+ and
architecture-independent, and nothing in the capture path uses a Volta-only
construct. Lowering the gate to PASCAL does enable them.

    graphs ON    tg128  24.690 / 24.706
    graphs OFF   tg128  25.043 / 25.035

**The gate is right; its stated reason is wrong.**

### Why it does nothing — four hypotheses, all refuted

The premise: batch-1 decode issues **4572 kernel launches per token** (994
`quantize_q8_1` at 2.3 us each, 418 `rms_norm_f32`, 352 `k_bin_bcast`, 352
`unary_gated_op_kernel`). That part is real and still true.

The other half of the premise — that the GPU was ~31% idle between them — turned
out to be a **measurement error on our side**, see the correction at the end of
this document. Steady-state decode is 98.7% utilized. Three hypotheses were
chased before that was discovered, and they are kept here because each is ruled
out on its own evidence:

1. **Architecture** — no. Graphs run once the gate is lowered.
2. **Launch overhead is the bottleneck** — no. Graphs changed utilization by
   0.5 pp and made throughput worse.
3. **Graph thrash** (KV pointers changing each token would trip
   `ggml_cuda_graph_update_required`, resetting warmup forever) — no.
   `llama-bench -v` over 64 tokens: **0** warmup resets, **16254** graph reuses,
   0 disables.

### The decisive test

Two cards fragment the work: the ggml scheduler splits at every device boundary
and each split becomes its own graph.

| config | distinct graphs | launches/token | kernels per graph |
|---|---:|---:|---:|
| 2 cards, `-sm tensor` | 516 | 254 | 18.0 |
| **1 card, llama-3.1-8b** | **1** | **1.0** | **~1000** |

Single card is the ideal case — the whole token is ONE graph:

    1 card, graphs ON    tg256  52.222 / 52.218
    1 card, graphs OFF   tg256  52.211 / 52.207     -> +0.02%

**Replacing ~1000 kernel launches with one changes nothing.** The CPU enqueues
faster than the GPU drains. The 2-card regression is then just per-graph
bookkeeping across 254 graphs with no launch saving to offset it.

---

## 2. MMVQ fusion — enabled, works, costs 2.1%

`ggml_cuda_should_fuse_mul_mat_vec_q` refuses fusion for `cc <=
GGML_CUDA_CC_PASCAL` with the comment *"fusion is not universally faster on
Pascal"*. Note `GGML_CUDA_CC_PASCAL` is **600**, so that test excludes GP100 and
Maxwell while **sm_61 (P40/P4, 610) is allowed through** — it singles GP100 out
rather than lumping it in.

    fusion ON    tg128  24.533 / 24.517
    fusion OFF   tg128  25.060 / 25.053

### Mechanism, confirmed by profile

`nvprof --print-gpu-summary`, 64 tokens, same binary both arms:

| kernel | OFF ms | OFF calls | ON ms | ON calls |
|---|---:|---:|---:|---:|
| `mul_mat_vec_q` | 3894.5 | 63616 | **3995.8** | 58624 |
| `unary_gated_op_kernel` | 60.5 | 22528 | 49.1 | 17536 |
| `k_bin_bcast` | 69.3 | 22528 | 69.4 | 22528 |

Fusion does exactly what it claims: 4992 `unary_gated` launches absorbed,
**saving 11.4 ms**. The matmul then costs **+101.3 ms**. Net ~90 ms worse.

The fused instantiation carries `has_fusion = true`, adding predicates and
register pressure to an inner loop that on GP100 is instruction-issue bound (no
`__dp4a`, emulated as four scalar int8 MADs). Trading hot-loop instructions for
kernel launches is the wrong trade on this card.

---

## The "~31% idle" was a measurement error — CORRECTED

Everything above about a ~31% GPU idle was wrong, and the error was in the
analysis, not the hardware.

`nvidia-smi utilization.gpu` was sampled across a whole `llama-bench` run and
averaged over every sample where utilization was non-zero. That run contains two
completely different phases, and the distribution is bimodal:

    203 samples @ 98.7%   <- steady-state decode
    104 samples @ 10.3%   <- model load, which is memcpy-bound
    -----------------------
    mean of both = 68.8%  <- what was reported as "utilization while active"

**Steady-state decode runs at 98.7%.** Measured independently through llama-swap
on a real 700-token completion: **95.8%** for `qwen3.8-27b` and 92.8% for the MTP
entry. The GPUs are saturated; there is no idle worth chasing.

This makes the CUDA-graph result ordinary rather than mysterious. With ~1-4% idle
there is no launch gap to recover, so graphs can only add their own per-graph
bookkeeping — which is exactly the -1.4% measured. The premise that motivated
trying them ("4572 launches per token and a third of the time idle") was half
right: the launch count is real, the idle was not.

The single-card control stands on its own and is the durable result: collapsing
~1000 launches into ONE graph moved throughput 0.02%.

**Lesson for the next person.** `nvidia-smi utilization.gpu` is usable for this
question, but only on a steady-state window. Averaging across model load silently
mixes a memcpy phase into the number. And `nvprof --print-gpu-trace` cannot
substitute: it inflated the same workload 22x in wall time, and its reported
GPU-busy time alone is 2.23x the entire unprofiled wall time.

## Deferring a read past its tensor's last graph consumer (2026-09-24): +1.7% and wrong

A first version of `0009`'s alpha/beta fusion skipped `ADD(alpha, dt)`, `SOFTPLUS*A`
and `SIGMOID(beta)` and had gated_delta_net read the raw projections itself. It was
**+1.7% on tg128 and produced KLD 0.0855 against the 0.0113 bar (top-1 88.0%)**:
ggml-alloc frees a buffer after its last *graph* consumer, and the beta projection,
executed in between, was placed on alpha's buffer. Benchmarks cannot see this. `0009`
now proves at match time that nothing that runs in between overlaps a deferred
source (`ggml_cuda_gp100_not_clobbered`) and splits that fusion into two whose reads
are safe. See [`delta-net-fusions.md`](delta-net-fusions.md).

## 8 rows per warp for the Q6_K output head (2026-09-20): null

The output head is the one Q6_K shape with short rows under `-sm tensor` (K = 2560,
124160 rows), and it ran at ~237 GB/s vs ~466 for the rest of Q6_K. R=8 instead of 4
measured **-0.2% tg128** (33.61/33.63 vs 33.69/33.69, alternating, cooled) — noise.
It is carried in `0009` only because it is part of the tree that was tested.

## Loop-carried activation pointers in the multi-column Q4_K/Q5_K kernel (2026-09-25): -4.4%

The 4-column kernel spends a lot of its issue slots on integer address arithmetic,
so the obvious change was to hoist the per-column pointers out of the loop and
advance them by four super-blocks per iteration. With 4 concurrent sequences it
measured **76.2 vs 79.7 tok/s** (alternating, twice). Computing the column offsets
once in 32-bit instead left the SASS all but unchanged: 65 -> 66 XMAD, so the
multiplies come from somewhere else. The epilogue half of the same experiment
(2 FMUL + 4 FFMA per row and column) was +0.6% on its own and is in `0011`. This is
the same lesson as `0007`'s kernel body: rank variants in situ, because ptxas
placement decides.

## More rows per warp at 4 columns (2026-09-25): R=4 is the peak

Multi-column MMVQ at 4 sequences, decode tok/s aggregate: R=1 42.8, R=2 62.3,
**R=4 74.3**, R=8 66.9. At R=8 x 4 columns the accumulators push the kernel to 250+
registers and it loses occupancy.

## nvprof metrics under `-sm tensor` (2026-09-25): not available

`nvprof --metrics` (as root, since the driver restricts counters) fails with
`CUDA profiling error` on the two-GPU tensor-split process even with a kernel
filter. Counting SASS instruction classes per loop iteration was the workable
substitute. It found the Q6_K redundant loads in `0011`.

---

## Fork additions (`0021`–`0027`, single P100, `gpt-oss:20B` MXFP4)

Recorded from the `0021`–`0027` investigation (Dec 2026, 1× Tesla P100-PCIE-16GB, CUDA 12.4.1). See [`mxfp4-and-gpt-oss.md`](mxfp4-and-gpt-oss.md) for the wins.

### Latent shared-memory WAR race in `fattn_gemm_softmax` (exposed by `0025`)

In `0010`’s `fattn_gemm_softmax`, pass 1 broadcast `vmax` through `red[0]` and pass 2 reused the same `red[]` array for `sum` without a `__syncthreads()` in between. With the original scalar HBM2-bound pass 2 this rarely triggered on CUDA 12.4, though a scalar register-cached pass 2 already showed a `+1–2%` `-c 8192` perplexity drift (`207.79` vs `205.98`). Once `0025` vectorized pass 2 (`uint4`) so warp 0 no longer waited on HBM2 loads, warp 0 overwrote `red[0]` before slower warps read `vmax = red[0]`, causing non-deterministic single-head `Inf`/`NaN` corruption (`53 NaNs + 11 Infs = 64` on one run, `62 + 2 = 64` on another) and `nan` perplexity. Splitting into separate `red_max[]` and `red_sum[]` eliminated it completely (`20/20` runs: `0 NaNs`, `0 Infs`, `0 bit mismatches`; `-c 8192` PPL `202.52`).

### `fattn-gemm.cu` `PREC=32` at `D = 64`: -26% to -40% slower than `flash_attn_tile`

At `D = 64`, `S` and `P` HBM2 traffic is 4× heavier per FLOP than at `D = 256`, while `flash_attn_tile` already reaches `5.1–6.2 TFLOPS`. Running `fattn-gemm.cu` in FP32 (`GGML_CUDA_FA_GEMM_PREC=32`) measured `3.5–3.9 TFLOPS` (`282 ms/L` vs `215 ms/L` for `flash_attn_tile` at `32k`), losing at every depth `4k–32k`. `0025` explicitly declines `D < 128` when `prec32` is active.

### `fattn-gemm.cu` `NN` `PV` with `CUBLAS_GEMM_DEFAULT` vs `ALGO4`: 3.5× worse NMSE

Testing `CUBLAS_GEMM_DEFAULT` (`ALGO0/1`) on `NN` `PV` at `D = 64, nt = 2048, nkv = 16384` saved only `3 ms/L` (`90.2 → 87.2 ms`) while increasing `NMSE` 3.5× (`1.20e-5 → 4.27e-5`) due to long FP16 accumulation chains. Transposing `PV` to `TT` (`Otmp_T = P^T V^T`) for `DV < 128` (`0025`) avoided the 50% wasted M-tile height of `maxwell_hgemm_128x64_nn` cleanly (`+37%` `PV` throughput, `6.7 → 9.3 TFLOPS`, `-c 8192` PPL `202.52` vs `205.98` tile).

### `fattn-vec.cuh` `Q8_0` `HFMA2` with `Q` kept in registers at `ncols = 6..8`: heavy stack spilling

An initial `0026` draft kept `Q_h2`, `Q_off`, and `Q_post` in registers up to `ncols <= 8`. Under `P100_FA_VEC_MINBLOCKS = 4` (128-reg cap), `cuobjdump` showed `REG:128 STACK:992` at `D=256, ncols=6` and `STACK:2096` at `ncols=8`, leaving `q8_0/q8_0` still `2.5–3.2×` slower than `f16/f16`. Moving folded `Q` to shared memory for `fattn-vec` fallbacks and routing `q8_0/q8_0` through a direct-tile `flash_attn_tile_load_tile_q8_0` loader (`0026`) cut `q8_0` decode attention `2.3–3.4×` (`tg128 @ d64k`: `43.4 → 70.7 t/s`).

### Mixed `q8_0/f16` KV cache without `-DGGML_CUDA_FA_ALL_QUANTS=ON`: silent CPU fallback

Default CUDA builds only instantiate `fattn-vec` for uniform KV types (`f16/f16`, `q8_0/q8_0`, `q4_0/q4_0`, `bf16/bf16`). Passing `-ctk q8_0 -ctv f16` (or `llama-bench -ctk q8_0,f16 -ctv q8_0,f16`, which takes the Cartesian product) silently falls back to CPU FlashAttention (`23 t/s` prefill at `0%` GPU utilization).

### Speculative n-gram settings & batch limits on `gpt-oss:20B`

- **`m >= 16` (or total logit outputs `> 32`):** `1 + 16 = 17` spills MoE `MUL_MAT_ID` past `0022`’s `mmid <= 8` cap into `0023` MMQ and loses on every workload. Before `0024`’s `lm_head` chunking, `ne11 > 8` also triggered a `1,158 MiB` cuBLAS FP16 dequant OOM on `201k`-vocab `output.weight`.
- **`ngram-simple (n=4, m=7)`:** `-9.4%` regression on free-form chat (`94.36 → 85.46 t/s`, `40.5%` acceptance) and `-1.5%` on JSON from excessive false-positive drafts.
- **`ngram-simple (n=8, m=7)`:** `n > m` never drafted a single token (`0%` fired).
- **`ngram-simple (n=6, m=7)` on long transcripts (`6k–24k`):** 48h production audit showed 6-gram false-positive collisions dragging `<40%`-acceptance prose/transcripts (`99.3 → 90.2 t/s`); tightening to `n=7, m=7` eliminated the drag while keeping `110–122 t/s` on structured/edit workloads.
- **`ngram-map-k (n=6, m=7)`:** Strictly weaker than `ngram-simple` (`+4.9%` vs `+12.1%` JSON; `+2.1%` vs `+30.9%` config edits).
- **`-ub 2048 -fa 0`:** Hit `16,241 / 16,384 MiB` (99.1% VRAM, edge of OOM) and trailed `-fa 1` by `7–33%`.
- **Further `0023` MXFP4 GEMM micro-tuning:** Already at `11–12 TFLOPS` on 4-bit MoE (vs ~15.8–19 TFLOPS dense FP16 peak); diminishing returns.
- **`--cache-reuse` (KV shifting):** Left at `0` because `gpt-oss:20B` uses Sliding Window Attention (SWA).

### `0027` `gp100_mmvq_mxfp4` micro-variants that lost to staged `V4` (`E2M1 -> FP16`)

Tested on locked-P0 boost clocks (`2880×2880 × 4` experts, `17.63 MB` `down_proj` / `35.25 MB` `gate+up`):
- **Zero-smem direct stride-17 `__ldg` (`5× uint32_t` + `__funnelshift_rc`, `REG 48–71`, `0 B` smem):** Lost by `7–14%` (`47.7 / 89.2 µs` vs `44.6 / 78.5 µs` staged `uint4`) because Pascal's L1 texture coalescer prefers 16-byte coalesced `LDG.128` bursts over 5 uncoalesced stride-17 `LDG.32`s.
- **Software-pipelined next-`b0` prefetching (`REG 71 → 94`):** Lost by `7–9%` (`48.9 / 87.1 µs` vs `44.6 / 78.5 µs`) because holding double-buffered `v0`/`v1` across the compute loop dropped occupancy from 7 → 5 blocks/SM on a 3-iteration (`nb = 90`) loop.
- **Forcing `__launch_bounds__(128, 8)` (64-reg cap) with single-row reused `stage`:** Triggered `72 B` stack frame (`84–88 B` spill stores/loads) and regressed **~2×** (`97.0 / 186.4 µs`).
- **`R = 6` / `R = 8` (`down_proj`) and `R = 3` / `R = 4` (`gate+up`) with `NW = 2`:** Lost to `R = 4` / `R = 2` (`47.0–52.6 µs` vs `44.6 µs`, `81.1–90.4 µs` vs `78.5 µs`) due to higher register pressure and fewer blocks on `K = 2880`.
