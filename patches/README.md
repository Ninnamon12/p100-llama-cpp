# Patches

Against llama.cpp **`b10660`** (commit `6c84c7d`).

    git checkout b10660
    git am *.patch

The result is already in [`../llama.cpp/`](../llama.cpp) — all 33 patches applied,
verified by `../tools/verify-source.sh`.

| patch | scope | effect |
|---|---|---|
| `0001` reuse the stored q8_1 block sum | all architectures | 148 → 138 instructions per 16 weights, +4% tg on GP100 |
| `0002` GP100 MMVQ parameter table | `__CUDA_ARCH__ == 600` only | 4 rows per block for K-quants, the bulk of the win |
| `0003` internal AllReduce on Pascal | `-sm tensor`, cc >= 600 | +10.1% pp / +9.6% tg on qwen3.8-27b; applies on top of `0002` |
| `0004` AllReduce H2D on its own stream | `-sm tensor`, copy-engine path, all architectures | +5.1% real-request pp on qwen3.8-27b, tg unchanged; needs `0003` on Pascal |
| `0005` vectorise contiguous `convert_unary` | all architectures; contiguous + aligned only | +4.6% real-request pp on qwen3.8-27b, tg unchanged; independent of `0001`-`0004` |
| `0006` internal AllReduce for N GPUs | `-sm tensor` on 3+ GPUs, all architectures | lets `0003`/`0004` apply beyond two cards; correctness-tested only, no 3-GPU speed data; needs `0003` on Pascal |
| `0007` GP100 fp16 matrix-vector path | `__CUDA_ARCH__ == 600` device code only; batch 1..8 | qwen3.8-27b tg128 25.04 -> 33.22, MTP (draft 3) 26.15 -> 40.91 tok/s on real prompts, KLD vs Q8_0 better than stock; see [`../docs/fp16-mmvq.md`](../docs/fp16-mmvq.md). Replaces the `0001`/`0002` MMVQ path on GP100 for the types it covers |
| `0008` split-K Q8_0/IQ4_NL MMVQ | `__CUDA_ARCH__ == 600` | splits short-row walk across 4 warps so 24-row matrices leave the serial chain |
| `0009` gated delta-net state fusions | `__CUDA_ARCH__ == 600`, single-seq decode | folds recurrent state plumbing into kernels (+9.1% real-use decode, bit-identical); see [`../docs/delta-net-fusions.md`](../docs/delta-net-fusions.md) |
| `0010` pre-Volta long-context FlashAttention (Kmic-68) | `cc < 700`, `nt >= 128`, `nkv >= 4096` | cuBLAS-GEMM FA + GQA-6 tile + direct `q4_0` tile (+23.6% pp2048 at 32k on cuBLAS 12.4); see [`../docs/long-context-attention.md`](../docs/long-context-attention.md) |
| `0011` GP100 batched decode | `__CUDA_ARCH__ == 600`, `--parallel N` | extends fp16 MMVQ, in-place state reads, norm fusion, and Q6_K multi-col to 2..8 seqs (+28% at 4 seqs); see [`../docs/concurrent-decode.md`](../docs/concurrent-decode.md) |
| `0012` gate GQA-6 FA tiles to GP100 | `cc == 600` | prevents zero-occupancy launch assertion on `sm_61` P40 |
| `0013` drop unused 8-row GLU Q6_K instantiation | `cc == 600` | fixes CUDA 12.8 `ptxas` 56 KB smem build failure (#3) |
| `0014` clear recurrent states with fill | all architectures | avoids `0 * NaN = NaN` slot poisoning on reset |
| `0015` cuBLAS 12.4 gate for FP16 GEMM FA | `cc < 700` | keeps FP16 GEMM FA on cuBLAS 12.4 and falls back to FP32 elsewhere (#4); override via `GGML_CUDA_FA_GEMM_PREC` |
| `0016` multi-col Q3_K & large Q8_0 MMVQ + batched softplus | `__CUDA_ARCH__ == 600` | closes remaining 2..8-column int8 fallbacks |
| `0017` size uncached activation pool buffer dynamically | `__CUDA_ARCH__ == 600` | fixes buffer overrun when `K * ncols > 8 * 17408` |
| `0018` 4-column gated delta-net prefill + Q3_K R=8 | `__CUDA_ARCH__ == 600` | +3.8% pp2048/pp8192 on gated delta-net models, bit-identical |
| `0019` block `MUL_MAT + ADD` int8 fallback | `cc == 600` | stops biased matmuls from fusing into int8 kernel (+15% on single-card Llama-3.1-8B, PR #8) |
| `0020` gate GP100 MMVQ fusion on `gp100_mmvq_supported` | `cc == 600` | blocks all unsupported fusions from falling back to int8 on GP100 |
| `0021` relax Q8_0/IQ4_NL MMVQ & RMSNorm to `K % 32 == 0` *(fork)* | `__CUDA_ARCH__ == 600` | misaligned row staging unlocks `K = 2880` (`gpt-oss:20B` `output.weight`, `attn_qkv`, `RMSNorm`) |
| `0022` FP16 `HFMA2` `MXFP4` MMVQ + `MUL_MAT_ID` *(fork)* | `__CUDA_ARCH__ == 600` | `+12`-shifted `PRMT` lookups, `mmid` cap `4 -> 8`, fused GLU/bias; `gpt-oss:20B` `tg128` +23.1%, `n=8` `MUL_MAT_ID` 4.13x |
| `0023` FP16 `HFMA2` `MXFP4` `MUL_MAT_ID` tiled GEMM *(fork)* | `__CUDA_ARCH__ == 600` | double-buffered `16 KB` smem prefill GEMM + fused GLU/bias; `gpt-oss:20B` `pp2048` 503.6 -> 1,529.3 t/s (3.04x at `-ub 2048`) |
| `0024` MoE decode fusion, post-`down_proj` reduce, `Q8_0` bias/res, chunked `lm_head` *(fork)* | `__CUDA_ARCH__ == 600` | eliminates all unfused MoE/bias decode ops & 1.16 GiB `lm_head` dequant OOM; `tg128` 97.2 -> 107.4 t/s (+10.5%) |
| `0025` `fattn-gemm` `sinks`, `vec8` softmax WAR-race fix, `DV < 128` transposed `PV` *(fork)* | `cc < 700` | unlocks `fattn-gemm` for `attn_sinks` models, fixes `red[0]` WAR race (`red_max`/`red_sum`), 1.8x softmax, +37% `DV=64` `PV`; `gpt-oss:20B` `pp2048` +7.1% (`4k`) to +32.9% (`64k`) |
| `0026` direct-tile + `HFMA2`-vec `Q8_0` KV FlashAttention *(fork)* | `__CUDA_ARCH__ == 600` | direct `Q8_0 -> half2` tile dequant (`D ∈ {64,128,256}`, 0 MiB staging) + `fattn-vec` `HFMA2` fallback; `gpt-oss:20B` `q8_0` `tg128` +32.3% (`d0`) to +63.1% (`d64k`); `Qwen3.8` `D=256` FA 2.34–2.61x |
| `0027` direct `E2M1->FP16` MXFP4 MMVQ + direct-`LDS` `b32` + wave tuning *(fork)* | `__CUDA_ARCH__ == 600` | bit-exact IEEE-754 `E2M1->FP16` unpack (`18 -> 11` instr/8w, 5.2–7.9x lower NMSE), kills 64-bit `XMAD` rematerialization (`-67%`) & generic `LD.E -> LDS` (`0` left), 56-SM wave tuning; `gpt-oss:20B` `tg128 @ d0` 107.6 -> 135.1 t/s (+25.6%), `@ d32k` 89.1 -> 107.7 t/s (+20.9%), `q8_0 @ d0` 103.7 -> 129.5 t/s (+24.9%) |
| `0028` `BN=128` packed-B + `E2M1->FP16` MXFP4 MMQ prefill *(fork)* | `__CUDA_ARCH__ == 600` | ports `E2M1->FP16` unpack, fixes `apply_glu` I-cache bloat (`58.6 -> ~30 KB`, `cmem[2] 808 -> 4 B`), adds fused `gather_pack128` + `BN=128` (`3 blk/SM`, `14.47 TFLOPS` `gate+up`) with `rem_split = 96` compact worklist + `5 blk/SM` non-GLU `BN=64`; `gpt-oss:20B` `pp2048 @ d0` 1,529.5 -> 1,563.1 t/s (+2.2%), `pp512` 1,344.5 -> 1,367.7 t/s, `pp2048 @ d4k` 1,277.3 -> 1,293.3 t/s |
| `0029` unified direct-`LDS` helper for staged MMVQ kernels *(fork)* | `__CUDA_ARCH__ == 600` | factors `gp100_lds_reader` to remove `(uintptr_t)` `__shared__` erasure (`0` generic `LD.E` left) across `q6_K`/`q6_K_nc`/`q3_K`/`b32_nc`/`q3_K_nc` + `b32`, dropping regs up to `-65` (`q6_K<8>` `202 -> 137`) and `q3_K_nc` stack spills; unlocks `Q6_K_nc` `5..8` cols (`n=5` 1.66x vs generic) & `IQ4_NL_nc` `2..3` cols (+17–27%); `MUL_MAT` `q6_K` +10–17%, `q3_K` +3–15%, `q8_0` +1.7–6.0%, `iq4_nl n=1` +4.2% |
| `0030` extract `mmq-gp100.cu` TU + `Q8_0`/`Q4_0` MoE prefill *(fork)* | `__CUDA_ARCH__ == 600` | splits MoE prefill GEMM out of `mmvq-gp100.cu` (`3,966 -> 2,661` lines, `-33%`, parallel TU compile) into `mmq-gp100.{cu,cuh}` and factors pluggable `gp100_mmq_a_loader` (`MXFP4`, `Q8_0`, `Q4_0`; `STACK:0` across all 75 kernels, `MXFP4` `b128` `REG:80`, `Q8_0` `REG:79`, `Q4_0` `REG:78`); `Q4_0` `MUL_MAT_ID` **2.23–4.43x** (up to `14.25 TFLOPS` fused `gate+up`), `Q8_0` **1.77–3.09x** (up to `13.61 TFLOPS` fused `gate+up`), `MXFP4` `gpt-oss:20B` `pp2048` `1,563.2 t/s` / `pp512` `1,366.4 t/s` (zero regression) |
| `0031` broaden `fattn-gemm.cu` (asymmetric `D/DV`, `softcap`, `mask->ne[3]`) + skip masked KV chunks *(fork)* | `cc < 700` | lifts `K->ne[0] != V->ne[0]` (unlocking MLA `192/128` **2.25–2.30x** up to `11.02 TFLOPS` and `576/512` **2.69–2.78x** up to `14.16 TFLOPS`), adds templated `logit_softcap` (Gemma 2/3 `D=256` **1.84–2.05x** up to `10.83 TFLOPS`, 0 instructions added when `softcap==0`), adds multi-seq `mask->ne[3]` indexing, and skips 100%-`-inf` KV chunks (`gpt-oss:20B` `50%`-masked `kv-unified` **1.98–1.99x** vs `0030` / **2.42–2.59x** vs tile; `SWA-128` **7.35x** vs `0030`; full unmasked parity `+0.09%`) |
| `0032` GP100 `fattn-tile.cuh` config sweep (`D=64/128/256`) + `Q4_0` `fattn-vec.cuh` `HFMA2` *(fork)* | `__CUDA_ARCH__ == 600` | adds GP100-only `ggml_cuda_fattn_tile_get_config_nvidia_gp100` (9 zero-spill `STACK=0`, `<= 29.2 KB` smem entries swept over 453 configs at `1328 MHz`: `D=64 nc=8` F16 `-3.8%` / `-5.7%` at 32k; `D=128 nc=8` F16 `-11.5%` / `-16.6%` at 32k; `D=128 nc=2/4` Q8_0 `-21.0%`/`-7.5%`; `D=256 nc=4` Q8_0 `-10.8%`, `nc=8` F16 `-4.0%` / Q8_0 `-3.1%`) and extends `0026`'s `HFMA2` `fattn-vec` K-cache path to `Q4_0` with a branchless warp-parallel prologue (`12x` smaller prologue, `0` `frexpf`/`ldexpf`); `gpt-oss:20B` `f16` `tg128 @ d32k` `108.54 -> 109.65 t/s` (`+1.02%`), `q4_0` `tg128` `+2.9%` (`d0`) to **`+7.7%` (`d32k`: `62.14 -> 66.90 t/s`)**, `Q4_0` `fattn-vec` standalone up to **1.48x**; max audited smem `32,256 B <= 48 KB`, `2,936/2,936` `FLASH_ATTN_EXT` pass |
| `0033` fix `fattn-vec.cuh` `KQ` shared-memory OOB (`D=64`, `ncols > 4`, `P0-1`) *(fork)* | all architectures | sizes `ne_KQ = ncols * (D > nthreads ? D : nthreads)` so `KQ[j*nthreads + tid]` no longer overruns `KQ[512]` by `1,024–2,048 B` and clobbers `Q_h2_s`/`Q_off_s`/`Q_post_s`/`KQ_max_shared` on `D=64, gqa ∈ {6, 8}` quantized-KV decode (`Q_h2_s` moves to `0x1000` / `0xc00`, `SHARED=7,712 B / 5,792 B`, zero occupancy loss); live P100 `nkv=4096` `NaN` drops from `4,096/4,096` (`gqa=8 q4_0`), `2,944/3,072` (`gqa=6 q4_0`), and `3,904/4,096` (`gqa=8 q8_0 TILE=0`) to **`0 NaN`** (`NMSE ~ 1.7–2.2e-6`); `2,936/2,936` `FLASH_ATTN_EXT` pass |

See [`../docs/mxfp4-and-gpt-oss.md`](../docs/mxfp4-and-gpt-oss.md) for the full write-up of fork patches `0021`–`0033` and [`../docs/negative-results.md`](../docs/negative-results.md) for negative results.

`0005` targets the f32<->f16 conversions that feed the cuBLAS prefill path.
`convert_unary` handles arbitrary strides one element per thread, and the
contiguous entry point always hits the degenerate `y[i] = cast(x[i])` case — a
4-byte load and a 2-byte store per thread. On GP100 that measured **164 GB/s**
against ~500 GB/s achievable for mixed read+write traffic, while accounting for
**6.1% of prefill**. Processing 4 elements per thread makes it a 16-byte load and
an 8-byte store. Guarded on element count and pointer alignment, with a fallback
to the generic kernel, so it is a no-op wherever those do not hold. Perplexity is
bit-identical: 3.5330 / 3.5372 on the 60-chunk corpus, matching the baseline to
four decimals in both wire formats.

`0004` lets the two copy directions of each cross-card exchange overlap on the
second copy engine. It adds a stream, so it needs a new ordering edge: the compute
stream must wait for its *own* D2H too. A build without that edge was just as fast
and gave perplexity 7.68 instead of 3.53 — the full series is gated on perplexity
for exactly this reason. Verified 2026-09-11: `git am 0001..0004` onto `b10660`
reproduces the tested tree byte for byte; perplexity identical to `0003` alone;
35-min concurrent soak clean.

`0003` spin-loop safety (pre-Volta has no independent thread scheduling) was
audited 2026-09-11: the only spinner is lane 0 of each block, the flag it polls
is written by the *peer GPU*, and every `BAR.SYNC` is reached converged. See
`/mnt/llm-cache/tools/src/gp100-phase0-2026-09-11/`.

`0002` is a strict no-op elsewhere — verified by compiling the tree with and
without it for sm_61 and sm_75 and diffing `cuobjdump -sass`; byte-identical.

`0001` deliberately is not: it removes 4 `dp4a` per call on every backend. It is
also not bit-identical, since `ds.y` holds the sum of the original floats rather
than `d * sum(quants)`. That is the approximation `vec_dot_q4_K_q8_1_impl_mmq`
already uses. Perplexity is unchanged to four decimals.

They apply independently, but the sweep that picked 4 rows for `0002` was run with
`0001` in place.

## Rebasing onto a newer llama.cpp

Both touch small, stable areas — `vec_dot_q4_K_q8_1{,_impl_vmmq}` in `vecdotq.cuh`
and the parameter tables in `mmvq.cu`. If `calc_rows_per_block` has since gained a
`ggml_type` parameter upstream, `0002`'s signature change will conflict; take
upstream's and keep the `MMVQ_PARAMETERS_PASCAL` branch.
