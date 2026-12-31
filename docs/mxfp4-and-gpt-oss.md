# Fork extensions (`patches/0021`–`0032`): MXFP4/MoE, `gpt-oss:20B`, and GP100 FlashAttention

This fork (`Ninnamon12/p100-llama-cpp`) builds on upstream [`qr0n/p100-llama-cpp`](https://github.com/qr0n/p100-llama-cpp) (`b10660` + `patches/0001`–`0020`) with twelve additional `sm_60` patches (`0021`–`0032`). All measurements below were taken on a single **Tesla P100-PCIE-16GB** (PCIe 3.0 x4, CUDA 12.4.1, driver `580.196.07`, Ubuntu 26.04.1 LTS) running **`gpt-oss:20B` MXFP4** (`24` layers, `D=DV=64`, `64` Q / `8` KV heads, `32` experts top-4, `K=2880`, 12 SWA-128 + 12 full-attention layers with `attn_sinks`, `201,088`-vocab `Q8_0` `output.weight`).

---

## End-to-end summary (`0020` baseline → `0028` live)

| Metric (`gpt-oss-20b-MXFP4.gguf`, `-fa 1 -ctk f16 -ctv f16`) | `0001`–`0020` baseline | With `0021`–`0028` | Gain |
|---|---:|---:|---:|
| `llama-bench pp2048 @ d0` (`-ub 512 → 2048`) | `503.6 t/s` | **`1,563.05 t/s`** | **3.10×** (+2.2% over `0027`) |
| `llama-bench pp2048 @ d4096` (`-ub 2048`) | `1,193.1 t/s` (`0024`) | **`1,293.33 t/s`** | **+8.4%** (2.77× vs `0020`) |
| `llama-bench pp2048 @ d16384` (`-ub 2048`) | `756.7 t/s` (`0024`) | **`891.32 t/s`** | **+17.8%** |
| `llama-bench pp2048 @ d32768` (`-ub 2048`) | `504.1 t/s` (`0024`) | **`629.70 t/s`** | **+24.9%** |
| `llama-bench pp2048 @ d65536` (`-ub 2048`) | `302.4 t/s` (`0024`) | **`401.7 t/s`** (`0025`) | **+32.9%** |
| `llama-bench tg128 @ d0` | `79.1 t/s` | **`135.50 t/s`** | **+71.3%** (+25.9% over `0026`) |
| `llama-bench tg128 @ d4096` (`0026 → 0028`) | `103.3 t/s` (`0026`) | **`130.58 t/s`** | **+26.4%** |
| `llama-bench tg128 @ d16384` (`0026 → 0028`) | `96.4 t/s` (`0026`) | **`119.91 t/s`** | **+24.4%** |
| `llama-bench tg128 @ d32768` (`0026 → 0028`) | `89.1 t/s` (`0026`) | **`108.96 t/s`** | **+22.3%** |
| `q8_0/q8_0` KV `tg128 @ d0` (`0025 → 0027`) | `78.4 t/s` (`0025`) | **`129.49 t/s`** | **+65.2%** (+24.9% over `0026`) |
| `q8_0/q8_0` KV `tg128 @ d32768` (`0025 → 0027`) | `56.1 t/s` (`0025`) | **`99.70 t/s`** | **+77.7%** (+19.6% over `0026`) |

All new device paths are guarded to `sm_60` (`GGML_CUDA_CC_PASCAL`) and carry runtime kill switches. `tools/verify-source.sh` passes (`OK: llama.cpp/ == b10660 + 32 patches`).

---

## What worked (patches `0021`–`0032`)

### `0021` — Relax `Q8_0`/`IQ4_NL` MMVQ and `RMSNorm` to `K % 32 == 0`
Models whose hidden size is a multiple of 32 but not `QK_K = 256` (such as `gpt-oss:20B` with `K = 2880`, where `Q8_0` rows are `3060` bytes = 4-byte aligned) previously bypassed `gp100_mmvq_b32` and `gp100_rms_norm_mul`.
- Adds arbitrary row-alignment staging to `gp100_mmvq_b32` / `gp100_mmvq_b32_nc` (matching `Q6_K`/`Q3_K`), passes `nb = K / 32` directly, and relaxes `gp100_rms_norm_mul` to `K % 32 == 0`.
- Unlocks `gpt-oss:20B`’s `615 MB` `Q8_0` `output.weight`, 72 `attn_q/k/v` projections, and 48 `RMSNorm`s.

### `0022` — FP16 `HFMA2` `MXFP4` MMVQ + `MUL_MAT_ID` decode
Adds a GP100 `sm_60` `HFMA2` matrix-vector path (`gp100_mmvq_mxfp4`) for `GGML_TYPE_MXFP4` supporting both dense `MUL_MAT` and MoE `MUL_MAT_ID` (`ids` expert indexing, `K % 32 == 0`, 17-byte misaligned block staging, and fused `gate/up/bias/SWIGLU/GEGLU/SWIGLU_OAI`).
- Uses `+12`-shifted `PRMT` register lookups (zero shared-memory LUT bank conflicts), reuses `gp100_cache` from preceding RMSNorms, and raises the `sm_60`-only MXFP4 `mmid` batch cap from `4` to `8`.
- **Measured (`0021` + `0022`):** `llama-bench tg128` `79.10 → 97.37 t/s` (**+23.1%**); `test-backend-ops perf MUL_MAT_ID` (`32×4`, `2880×2880`): `n=1` `184.7 → 111.2 µs` (`1.66×`), `n=4` `654.3 → 393.6 µs` (`1.66×`), `n=8` `3,121 → 756.3 µs` (**`4.13×`**).
- **Kill switch:** `GGML_CUDA_GP100_MMVQ_DISABLE=1`.

### `0023` — FP16 `HFMA2` `MXFP4` `MUL_MAT_ID` tiled GEMM prefill
Replaces emulated-`dp4a` MMQ for MoE MXFP4 prefill with a GPU-native double-buffered tiled GEMM (`gp100_mmq_mxfp4_id`).
- Reuses `ggml_cuda_launch_mm_ids_helper` (zero host sync) and gathers compacted activations to exact power-of-2 row-normalized FP16 (`max |B_f16| ∈ [0.125, 0.25)`) so `half2` accumulation stays overflow-free and scale-invariant across arbitrary `K`.
- `128`-thread `TM=8, TN=8` (`BN=64`) / `TN=4` (`BN=32`), double-buffered `BK_SH=16` (`16 KB` smem → 4 blocks/SM, `REG 72–88`, `STACK 0`), pure-register `PRMT` MXFP4→`half2` unpacking, bank-conflict-free `STS.32` warp-transpose (`A_STRIDE=160, B_STRIDE=96`), hybrid `BN=64`/`BN=32` tail-tile dispatch, and fused `gate+up+bias+GLU` + standalone `ADD_ID` bias (eliminating all `add_id_kernel` and `swiglu_oai_kernel` prefill launches).
- **Measured (`-ub 512 -fa 1`):** `pp512` `484.0 → 1,344.5 t/s` (**2.78×**), `pp2048` `503.6 → 1,291.9 t/s` (**2.57×**), `pp2048 @ d4096` `467.0 → 1,061.6 t/s` (**2.27×**). With `-ub 2048` (cutting `BN=32` tail-tile share `26.8% → 8.2%`), `pp2048` reaches **`1,529.3 t/s`** (`11.99 TFLOPS` MoE).
- **Kill switch:** `GGML_CUDA_GP100_MMQ_DISABLE=1`.

### `0024` — MoE decode fusion, post-`down_proj` reduction, `Q8_0` bias/residual, and chunked `lm_head` MMVQ
Eliminates the remaining unfused decode launches on `gpt-oss:20B` and fixes a concurrent-speculation VRAM OOM:
- Unlocks `0022`’s fused MXFP4 `MUL_MAT_ID` decode paths (`gate+up+bias+SWIGLU_OAI`, `down+bias`) for `n_tokens = 1..8`.
- Fixes `gp100_cache` hits across `reshape_3d` views and multi-token batches (`-67%` `gp100_prep_act_2d` calls).
- Folds router-weight scaling into same-expert `gp100_mmvq_mxfp4` (preserving L1/HBM2 expert locality) followed by deterministic L2-resident `gp100_moe_sum_add` (+ optional residual add).
- Adds zero-overhead templated `HAS_EPILOGUE` bias / bias+residual fusion to `gp100_mmvq_b32` (`Q8_0` `Q/K/V` bias and `O+bias+inpSA`).
- Chunks large vocabulary heads (`ne01 >= 32768`) across `gp100_mmvq` for `ne11 ∈ [9..32]` instead of spilling to cuBLAS FP16 dequantization, preventing the `1,158 MiB` VMM spike on `201k`-vocab `output.weight` when two concurrent slots speculate simultaneously (`8 + 8 = 16`).
- **Measured:** `nvprof tg32`: `0` `add_id_kernel`, `0` `swiglu_oai_kernel`, `0` `k_bin_bcast` calls; `llama-bench tg128` `97.24 → 107.40 ± 0.03 t/s` (**+10.45%**); live decode `102.7–103.2 t/s` free-form / `121.7 t/s` config edit / `114.5 t/s` aggregate across 2 concurrent speculating slots (`+0 MiB` VMM growth).
- **Kill switch:** `GGML_CUDA_GP100_MOE_REDUCE_DISABLE=1`.

### `0025` — `fattn-gemm.cu` `sinks` support, `vec8` softmax + WAR-race fix, and `DV < 128` transposed `PV`
Previously `fattn-gemm.cu` declined every layer with `sinks != nullptr`, locking `gpt-oss:20B` completely out of the cuBLAS-GEMM FlashAttention path (`0%` active) and leaving long-context prefill on `flash_attn_tile`.
- Adds overflow-free attention sink folding (`m_new = fmaxf(m, s)`, `scale_O = expf(m - m_new)`) to `fattn_gemm_finalize` and removes the `!sinks` guard.
- Fixes a **latent shared-memory WAR race in `fattn_gemm_softmax`** by splitting `red[]` into separate `red_max[]` and `red_sum[]` arrays so pass 2 cannot overwrite `red_max[0]` before slower warps finish reading `vmax` (see `docs/negative-results.md`).
- Caches the `<= 8` logits/thread in registers across passes 1 and 2 and vectorizes `half` loads/stores to 16-byte `uint4` (8 halves/thread) with exact `expf()`, cutting softmax time **1.8×** (`29.1 → 16.1 ms/layer` at `nt=2048, nkv=16384`).
- For FP16 mode with `DV < 128`, transposes `PV` to `Otmp_T = P^T V^T` (`M = nt*gqa, N = DV, K = nkv_c`) with coalesced `fattn_gemm_accum_O_T` / `fattn_gemm_finalize_T`, eliminating the 50% wasted M-tile height of `maxwell_hgemm_128x64_nn` at `DV=64` (**+37% `PV` throughput**: `6.7 → 9.3 TFLOPS`).
- Declines `D < 128` under `GGML_CUDA_FA_GEMM_PREC=32` (non-12.4 cuBLAS), where FP32 GEMM at `D=64` is slower than `flash_attn_tile`.
- **Measured (`gpt-oss-20b-MXFP4`, `-b 2048 -ub 2048 -fa 1`):**
  - `pp2048 @ d4096`: `1,193.1 → 1,277.3 t/s` (**+7.1%**)
  - `pp2048 @ d8192`: `1,005.7 → 1,103.6 t/s` (**+9.7%**)
  - `pp2048 @ d16384`: `756.7 → 893.2 t/s` (**+18.0%**)
  - `pp2048 @ d32768`: `504.1 → 625.3 t/s` (**+24.1%**)
  - `pp2048 @ d65536`: `302.4 → 401.7 t/s` (**+32.9%**)
  - Live `7,439`-token prompt: **`1,286.7 t/s`** (`5.78 s`); `20/20` repeated `nt=2048, nkv=8192` permuted-KV stress runs: `0 NaNs`, `0 Infs`, `0 bit mismatches`; `-c 8192` PPL `205.98 → 202.52` (`0 NaNs`).
- **Kill switch:** `GGML_CUDA_FA_GEMM=0`.

### `0026` — Direct-tile + `HFMA2`-vec `Q8_0` KV FlashAttention
Eliminates the GP100 emulated-`dp4a` cliff for `q8_0` KV caches (historically `-24%` to `-44%` slower than `f16` KV) and removes the `256–512 MiB` whole-cache FP16 staging allocation on multi-token/speculative batches:
- Adds `flash_attn_tile_load_tile_q8_0` (`NPAIR=4`, 8 `int8`s/slot via the exact `0x6400` FP16 bias trick `(1024 + (q + 128) - 1152) * d`) and `ggml_cuda_fattn_tile_q8_0_direct()` for `DKQ == DV ∈ {64, 128, 256}` on `sm_60`.
- Adds an `sm_60`-only `HFMA2` `Q8_0` K-cache path in `fattn-vec.cuh` (power-of-2 scaled `half2` `Q` + shared subnormal `PRMT` `K` unpack across folded GQA heads) for fallback shapes (`K->ne[1] % 256 != 0`, ALiBi, softcap, or mixed KV types).
- **Measured (`gpt-oss-20b-MXFP4`, `-ctk q8_0 -ctv q8_0`):**
  - `tg128 @ d0`: `78.38 → 103.68 t/s` (**+32.3%**, vs `107.58` `f16`)
  - `tg128 @ d4096`: `73.77 → 99.58 t/s` (**+35.0%**, vs `103.36` `f16`)
  - `tg128 @ d16384`: `66.47 → 91.58 t/s` (**+37.8%**, vs `96.44` `f16`)
  - `tg128 @ d32768`: `56.08 → 83.35 t/s` (**+48.6%**, vs `89.09` `f16`)
  - `tg128 @ d65536`: `43.36 → 70.73 t/s` (**+63.1%**, vs `76.89` `f16`)
  - `pp2048 @ d16384`: `871.65 t/s` (vs `893.19` `f16`, `-2.4%`); `pp2048 @ d32768`: `617.94 t/s` (vs `625.33` `f16`, `-1.2%`)
  - Standalone `Qwen3.8` `D=256` (`nh=12, nhkv=2`) decode FA: `16k` `0.337 → 0.129 ms` (**2.61×**), `32k` `0.526 → 0.225 ms` (**2.34×**).
  - `test-backend-ops FLASH_ATTN_EXT (type_K=q8_0)`: **`361/361` passed**; `-c 8192` PPL `206.10 ± 7.41` (`0 NaNs`).
- **Trade-off:** When `f16` KV fits in VRAM (as on 16 GB P100 at `131k` ctx / `parallel=2`), `f16` stays ~`3.6–8%` faster on decode; when you need the extra **`~1.44 GiB` VRAM** (for `--parallel 3–4`, `262k` context, or larger models), `0026` makes `q8_0/q8_0` viable with almost no prefill loss and a minor decode delta.
- **Kill switch:** `GGML_CUDA_FA_TILE_Q8_0=0`.

### `0027` — Direct `E2M1 -> FP16` MXFP4 MMVQ, direct-`LDS` `b32`, and 56-SM wave tuning
A post-`0026` `nvprof` decode audit revealed that `gp100_mmvq_mxfp4` accounted for **50% of decode** (`4.49 ms/tok`) at only `262–294 GB/s` (vs `577 GB/s` on `Q8_0` `output.weight`), and `cuobjdump -sass` exposed four root causes:
- **Direct IEEE-754 `E2M1 -> FP16` bit-shift unpack:** Every MXFP4 nibble `[s, e1, e0, m0]` maps bit-exact to FP16 high byte `(s<<7) | (e1<<3) | (e0<<2) | (m0<<1)` with low byte `0x00` (= exact `w * 2^-14`, including subnormal `0.5` and signed zeros). Replaces the `+12`-shifted `3× PRMT` LUT (`18 → 11` instructions per 8 weights via `2× LOP3.0xF8 + 4× PRMT`, zero LUT registers, zero `-12*sc.y` bias subtraction, and **5.2×–7.9× lower NMSE vs FP64**). Folds `2^-10` into `scx` once outside the row loop so `ggml_cuda_e8m0_to_fp32(e)` keeps full normal FP32 range under `-ftz=true`.
- **Eliminates `nvcc` 64-bit address rematerialization inside `LDG` branches:** Previously `nvcc` sank `(int64_t)row_idx * stride_row_bytes` and `vec_y * nb` into all 8 conditional `LDG` branches (`245 XMAD` in `down_proj`, `230 XMAD` in `gate+up`, `24–50 SYNC`). Computing one `row0` base offset, stepping rows in 32-bit, pinning `gp`/`y`/`ys`, using clamped unconditional `v0` loads, and hoisting epilogue pointers/router weights cut `XMAD` by **67%** (`245 → 82` / `230 → 75`) and total instructions by **38–45%** (`1,139 → 709` / `1,535 → 837`).
- **Restores pure 32-bit `LDS` in `gp100_mmvq_mxfp4` and `gp100_mmvq_b32`:** Casting `&stage[warp][r][0]` through `uintptr_t` lost the `__shared__` address space and emitted `20` (`MXFP4`) and `44` (`Q8_0`) generic 64-bit `LD.E` + `LEA.HI.X` instructions. Direct integer indexing removes all generic `LD.E` (`0` remaining) and drops `Q8_0 R=4` registers from `113 → 96–97` (`0` stack spills).
- **56-SM GP100 wave tuning:** Uses `NW=2` (64 threads) for `KS=1` `gp100_mmvq_mxfp4`, and in `Q8_0` `gp100_mmvq_b32`, `R=2, KS=1` for `2048 <= nrows <= 3360` (eliminating the 12-block 2nd-wave tail on 2880-row `attn_o`) and `R=2, KS=2` for `256 <= nrows < 2048` (512-row `attn_k/v`).
- **Measured (`gpt-oss-20b-MXFP4`, `-ngl 99 -fa 1 -b 2048 -ub 2048`):**
  - `f16/f16` `tg128 @ d0`: `107.6 → 135.13 ± 0.02 t/s` (**+25.6%**, `-1.89 ms/tok`)
  - `f16/f16` `tg128 @ d4096`: `103.3 → 129.17 ± 1.62 t/s` (**+25.0%**)
  - `f16/f16` `tg128 @ d16384`: `96.4 → 118.56 ± 1.35 t/s` (**+23.0%**)
  - `f16/f16` `tg128 @ d32768`: `89.1 → 107.69 ± 1.15 t/s` (**+20.9%** — faster at 32k context than `0026` was at 0 context)
  - `q8_0/q8_0` `tg128 @ d0`: `103.7 → 129.49 ± 0.04 t/s` (**+24.9%**); `@ d32768`: `83.4 → 99.70 ± 1.36 t/s` (**+19.6%**)
  - `f16/f16` `pp2048 @ d0`: **`1,529.50 ± 1.09 t/s`** (unchanged)
  - `nvprof tg64 @ d0`: `gate+up` `120.0 → 77.7 µs` (`294 → 454 GB/s`, **1.54×**), `down_proj` `67.2 → 43.8 µs` (`262 → 402 GB/s`, **1.53×**), `attn_q`/`attn_o` `34.3 → 28.7 / 27.9 µs` (`365 → 436 / 450 GB/s`, **1.21×**), `attn_k`/`attn_v` `8.96 → 7.11 µs` (`175 → 221 GB/s`, **1.26×**), `output.weight` `1,066 → 1,044 µs` (`577 → 589 GB/s`, **+2.1%**).
  - `test-backend-ops` (`MUL_MAT` + `MUL_MAT_ID` for `mxfp4|q8_0|iq4_nl`): **`152/152` passed**; decode PPL (`-b 1 -ub 1 -c 512`): `17.9333 ± 2.435` vs `MMVQ_DISABLE` `18.0753 ± 2.457` (`0` NaNs); batched `-b 4 -ub 4`: `18.0236 ± 2.442` (`0` NaNs).
- **Kill switch:** `GGML_CUDA_GP100_MMVQ_DISABLE=1`.

### `0028` — `BN=128` packed-B + `E2M1 -> FP16` MXFP4 MMQ prefill
Optimizes `0023`'s `gp100_mmq_mxfp4_id` MoE prefill GEMM based on SASS profiling and roofline analysis:
- **Direct `E2M1 -> FP16` bit-shift unpack:** Ports `0027`'s `2× LOP3.0xF8` unpack (`e ∈ [99, 128]` exact FP16 scale `d16 = (e - 98) << 10`, FP32 fallback `ggml_cuda_e8m0_to_fp32(e) * 16384.0f`) across all MXFP4 MMQ kernels (bit-identical `max_diff = 0.000e+00` vs `0023`).
- **Eliminates `apply_glu` I-cache bloat:** Replaces `template <bool GLU, bool HAS_BIAS>` with `template <int GLU_OP>` (`-1`, `SWIGLU`, `GEGLU`, `SWIGLU_OAI`), stopping `nvcc` from inlining a 4-way `switch (glu_op)` 64 times in the unrolled epilogue (`CONSTANT[2]` `808 B → 4 B`, `gate+up` code size `~58.6 KB → ~30 KB`, fitting Pascal's 32 KB L1 I-cache).
- **Large-batch `BN=128` double-buffered GEMM (`avg_toks_exp > 64`) + fused `B_packed` gather:**
  - `gp100_mmq_build_b128_tiles` builds compact GPU tile worklists with optimal `rem_split = 96` (`rem > 96 → BN=128`, `64 < rem <= 96 → BN=64 + BN=32`, `33..64 → BN=64`, `1..32 → BN=32`), matching `0023`'s minimal 16-col average tail padding while eliminating ~87.5% empty-block grid launches.
  - `gp100_mmq_gather_pack128` fuses gather, power-of-2 `amax` normalization, and `32×32` shared-memory transpose directly into contiguous per-tile `B_packed[tile_idx][K][128]` (64B coalesced writes, no `B_f16` buffer allocated).
  - `gp100_mmq_mxfp4_b128` (`256` threads, `3 blk/SM`, `REG:80`, `SHARED:18432`, `STACK:0`) splits `qs` bytes `0..7` / `8..15` across warps `0..3` / `4..7` (halving per-thread `A` `LDG`s and registers, zero `STS.32` bank conflicts, true stage-0/stage-1 double-buffering) with coalesced `LDG.128 -> STS.128` for `B`.
  - `gp100_mmq_mxfp4_b128_tail<64/32>` consumes tail tiles directly from `B_packed`.
- **Upgraded small/medium-batch path (`avg_toks_exp <= 64`):** Uses `E2M1 -> FP16`, specialized `GLU_OP`, and `5 blk/SM` (`12,800 B` smem) for non-GLU `BN=64`.
- **Measured (`gpt-oss-20b-MXFP4`, `-ngl 99 -fa 1 -b 2048 -ub 2048`):**
  - Standalone MoE microbenchmark (`32` experts × `256` toks, `2880×2880`): `gate+up` `20.81 → 18.78 ms` (`13.06 → 14.47 TFLOPS`, **+10.8%**, `91.3%` of `MMA-only`); `down` `10.54 → 9.77 ms` (`12.90 → 13.91 TFLOPS`, **+7.8%**, `88.3%` of `MMA-only`).
  - `pp512 @ d0`: `1,344.5 → 1,367.69 ± 6.63 t/s`
  - `pp2048 @ d0`: `1,529.5 → 1,563.05 ± 0.28 t/s` (**+2.2%**)
  - `pp2048 @ d4096`: `1,277.3 → 1,293.33 ± 1.91 t/s` (**+1.3%**)
  - `pp2048 @ d32768`: `625.3 → 629.70 ± 2.30 t/s` (**+0.7%**)
  - `tg128 @ d0`: **`135.50 ± 0.02 t/s`** (no decode regression)
  - `test-backend-ops` (all MXFP4 ops): **`161/161` passed**; exhaustive `B128 + Tail(64/32) + Fused GLU + Bias` non-uniform routing stress suite: **`9/9` passed** (`0` NaNs); `-c 2048 -b 2048 -ub 2048` PPL `55.85 ± 3.17` vs stock `55.01 ± 3.11` (`0` NaNs, `1.97×` faster).
- **Kill switch:** `GGML_CUDA_GP100_MMQ_DISABLE=1`.

### `0029` — Unified direct-`LDS` helper for all remaining staged MMVQ kernels
Ports `0027`'s `__shared__` address-space fix across the remaining five staged MMVQ kernels (`gp100_mmvq_q6_K`, `gp100_mmvq_q6_K_nc`, `gp100_mmvq_q3_K`, `gp100_mmvq_b32_nc`, `gp100_mmvq_q3_K_nc`) and unifies `gp100_mmvq_b32` onto the same `gp100_lds_reader` helper:
- **Zero generic `LD.E` on shared staging:** Replaces `(uintptr_t) bb` casts with integer word offsets on `const uint32_t * stage_u32` (`u32`, `u64`, `u16_even`, plus streaming `d_and_seed`/`next_u32_p2` using `__funnelshift_rc` to cut 1 `LDS`/row in `b32`/`b32_nc`). `cuobjdump -sass` confirms **`0` generic `LD.E`** and **`0` shared-memory `LEA.HI.X`** across every instantiation (`gp100_mmvq_q6_K<8,false>` `REG 202 → 137`, `<4,false>` `121 → 91`; `q6_K_nc<4,6>` `254 → 208`; `q3_K_nc<4,4>` `203 → 168`, `<4,6>` `STACK 8 → 0`, `<4,8>` `STACK 80 → 48`; `b32_nc<Q8_0>` `NC=5` `176 → 168`, `NC=7` `214 → 181`).
- **Updated multi-column dispatch:** Unlocks `Q6_K_nc` across all `2..8` columns (`n=5` `232.2` vs `384.6 µs` generic = **`1.66×`**, `n=8` `502.7` vs `545.1 µs` = **`1.08×`**) and enables `IQ4_NL_nc` for `2..3` columns on large matrices (`ne[1] >= 2048`: `n=2` `108.8` vs `127.5 µs` = **`+17.2%`**, `n=3` `124.6` vs `158.4 µs` = **`+27.2%`**; `n=4..8` stay generic because cross-row activation CSE breaks at `NC >= 4`).
- **Measured (`test-backend-ops perf MUL_MAT`, `4096×14336`, `0028 → 0029`):**
  - `q6_K`: `n=1` `142.25 → 127.44 µs` (**+11.6%**), `n=2` `165.80 → 142.22 µs` (**+16.6%**), `n=4` `217.36 → 197.42 µs` (**+10.1%**), `n=5` `384.64 → 232.18 µs` (**+65.7%**), `n=8` `544.39 → 502.70 µs` (**+8.3%**)
  - `q3_K`: `n=1` `111.82 → 98.65 µs` (**+13.4%**), `n=2` `137.72 → 124.95 µs` (**+10.2%**), `n=4` `236.67 → 228.93 µs` (**+3.4%**), `n=8` `412.12 → 358.11 µs` (**+15.1%**)
  - `q8_0`: `n=1` `115.60 → 115.60 µs` (HBM2-bound), `n=2` `134.60 → 132.33 µs` (**+1.7%**), `n=4` `251.77 → 237.45 µs` (**+6.0%**), `n=8` `515.11 → 502.68 µs` (**+2.5%**)
  - `iq4_nl`: `n=1` `74.29 → 71.27 µs` (**+4.2%**), `n=2` `127.20 → 108.75 µs` (**+17.0%**), `n=3` `158.41 → 124.55 µs` (**+27.2%**)
  - `test-backend-ops test`: `MUL_MAT (q6_K|q3_K|q8_0|iq4_nl)` **`145/145` passed**, `MUL_MAT_VEC_FUSION` **`446/446` passed**.
- **Kill switch:** `GGML_CUDA_GP100_MMVQ_DISABLE=1`.

### `0030` — Extract `mmq-gp100.cu` TU + pluggable A-tile loader (`MXFP4`, `Q8_0`, `Q4_0` MoE prefill)
Splits the ~1,300-line MoE prefill GEMM out of `mmvq-gp100.cu` into its own translation unit and generalizes its A-tile loader so `Q8_0` and `Q4_0` MoE models share the full `BN=128`/`64`/`32` packed-B `HFMA2` GEMM and fused `gate+up+bias+GLU` / `ADD_ID` bias epilogues:
- **Structural split (`mmvq-gp100.cu` `3,966 → 2,661` lines, `-33%`):** Moves `gp100_mmq_gather_f16`, `gp100_mmq_build_b128_tiles`, `gp100_mmq_gather_pack128`, `gp100_mmq_b128`, `gp100_mmq_b128_tail`, `gp100_mmq_id`, and generalized `ggml_cuda_gp100_mmq_supported` / `ggml_cuda_gp100_mmq` into `mmq-gp100.cu` / `mmq-gp100.cuh` (compiled in parallel with `mmvq-gp100.cu` via `CMakeLists.txt`'s `*.cu` glob; incremental `mmq-gp100.cu` rebuild takes ~23 s). Updates `mmq.cu` and `ggml-cuda.cu` call sites.
- **Pluggable `QK=32` A-tile loader (`gp100_mmq_a_loader<type, B128_SPLIT>`):**
  - **`MXFP4`**: Preserves `0028`'s exact IEEE-754 `E2M1 -> FP16` `2× LOP3.0xF8` unpack and `prefetch_stage1` schedule (`b128`: `REG:80`, `STACK:0`, `3 blk/SM`; `b128_tail<64>`: `REG:85`, `5/4 blk/SM`; `mmq_id<64>`: `REG:87`, `5/4 blk/SM`).
  - **`Q8_0`**: `34`-byte blocks (`half d` + `32 × int8_t qs`); streams `qs[0..15]` and `qs[16..31]` in-place across stage 0 / stage 1 reusing `d` (peak `W+1` regs, overlapping every half-block load with MMA) and unpacks via the exact `0x6400` FP16 bias trick (`(__byte_perm(q ^ 0x80, 0x6400, 0x5150) - 1152) * d`, `b128`: `REG:79`, `STACK:0`).
  - **`Q4_0`**: `18`-byte blocks (`half d` + `16` packed nibble bytes); unpacks via the exact `0x6400` FP16 bias trick (`(__byte_perm(nibble, 0x6400, 0x5150) - 1032) * d`) with deferred `kb+1` prefetch overlapped with `mma_stage(1)` (`b128`: `REG:78`, `STACK:0`).
  - `cuobjdump -res-usage`: **`STACK:0` across all 75 kernels** in `mmq-gp100.cu.o`.
- **Measured (`1× Tesla P100-PCIE-16GB`, CUDA 12.4.1, `0030` vs `GGML_CUDA_GP100_MMQ_DISABLE=1`):**
  - `test-backend-ops perf MUL_MAT_ID` (`32` experts top-4, `1792×2048`):
    - `q4_0`: `n=32` `1,808 → 703 µs` (**2.57×**), `n=64` `3,179 → 717 µs` (**4.43×**, `2.62 TFLOPS`), `n=256` `3,229 → 1,096 µs` (**2.95×**, `6.86 TFLOPS`), `n=512` `4,832 → 1,690 µs` (**2.86×**, `8.90 TFLOPS`).
    - `q8_0`: `n=32` `1,849 → 1,045 µs` (**1.77×**), `n=64` `3,090 → 1,134 µs` (**2.73×**, `1.66 TFLOPS`), `n=256` `3,143 → 1,298 µs` (**2.42×**, `5.79 TFLOPS`), `n=512` `4,718 → 2,378 µs` (**1.98×**, `6.32 TFLOPS`) _(note: at `n=8` with `avg = 1 tok/expert`, `q8_0` `BN=32` is `0.69–0.71×` vs generic `BN=8` until `MUL_MAT_ID` MMVQ covers `n=5..8`)_.
  - `test-backend-ops perf MUL_MAT_ID` (`128` experts top-8, `768×2048`, Qwen3-MoE shape):
    - `q4_0`: `n=64` **4.29×**, `n=128` **4.20×**, `n=256` **4.08×**, `n=512` **2.81×** (`6.33 TFLOPS`).
    - `q8_0`: `n=64` **2.65×**, `n=128` **2.62×**, `n=256` **2.53×**, `n=512` **2.42×** (`5.60 TFLOPS`).
  - `test-backend-ops perf MUL_MAT_ID` (`32` experts top-4, `2880×2880`, `mxfp4`): `n=512` `12,519 → 3,830 µs` (**3.27×**, `8.87 TFLOPS`).
  - Standalone MoE prefill microbenchmark (`32` experts top-4, `2880×2880`, `n=2048` `BN=128`):
    - `mxfp4`: plain `10.39 ms` (`13.08 TFLOPS`, **3.24×**), fused `gate+up` `19.66 ms` (`13.82 TFLOPS`, **3.39×**).
    - `q4_0`: plain `10.11 ms` (`13.44 TFLOPS`, **3.15×**), fused `gate+up` `19.08 ms` (**`14.25 TFLOPS`**, **3.37×**).
    - `q8_0`: plain `10.39 ms` (`13.08 TFLOPS`, **2.94×**), fused `gate+up` `19.97 ms` (**`13.61 TFLOPS`**, **3.09×**).
  - `llama-bench gpt-oss-20b-MXFP4` (`-ngl 99 -fa 1 -b 2048 -ub 2048`): `pp512` **`1,366.42 ± 5.88 t/s`** (`0028`: `1,367.69 ± 6.63`), `pp2048` **`1,563.20 ± 1.66 t/s`** (`0028`: `1,563.05 ± 0.28`, zero regression).
  - Correctness: `test-backend-ops test` `MUL_MAT_ID` (`mxfp4|q8_0|q4_0`) **`223/223`**, `MUL_MAT_ID_FUSION` **`3/3`**, `MUL_MAT` **`153/153`**, plus skewed-routing `BN=128/64/32` + fused `SWIGLU`/`GEGLU`/`SWIGLU_OAI`/bias stress suite **`60/60`** (`NMSE ≤ 1.24e-4`, `0` NaNs).
- **Kill switch:** `GGML_CUDA_GP100_MMQ_DISABLE=1`.

### `0031` — Broaden `fattn-gemm.cu` across models and skip fully-masked KV chunks
Lifts stale guardrails in `ggml_cuda_flash_attn_ext_gemm_supported` that blocked major model families (MLA, Gemma 2/3, multi-sequence batches) and avoids running `QK^T` + `softmax` + `PV` on 100%-`-inf` masked KV chunks:
- **Asymmetric head dimensions (`K->ne[0] != V->ne[0]`):** Removes the `K->ne[0] != V->ne[0]` rejection to unlock DeepSeek/Kimi MLA (`DKQ=192, DV=128` and `DKQ=576, DV=512`, including `v_is_view_of_k` views) and Mistral (`320/256`), aligns the `PREC=32` small-dim gate to `std::min(K->ne[0], V->ne[0]) < 128`, and checks `t->nb[1] % ggml_type_size(t->type) == 0` for strided K/V dequantizers.
- **`logit_softcap` support (Gemma 2/3):** Templates `fattn_gemm_softmax<block_size, T, bool use_softcap>` so `logit_softcap == 0.0f` adds zero instructions, and applies `logit_softcap * tanhf((4.0f / logit_softcap) * S)` strictly **before** adding `mask` so `-inf` mask entries are never squashed by `tanhf`.
- **Multi-sequence masks (`mask->ne[3] >= 1`):** Keeps per-head `mask->ne[2] != 1` declined while indexing per sequence via `(s % mask->ne[3]) * mask->nb[3]` (matching `fattn-tile.cuh`), computing `mask_first`/`chunk_active` once before the loop when `mask->ne[3] == 1` or per sequence when `mask->ne[3] > 1`.
- **Skip fully-masked KV chunks:** Extends `fattn_gemm_mask_first_nz` to record a `uint8_t chunk_active[n_chunks]` array in the same pass over `mask` (marking chunk `ci` active iff any row has `!(mf <= -FLT_MAX/4)`, treating `NaN` conservatively as active), copies the `<= 128 B` vector D2H once per sequence (guarded against CUDA stream capture), and `continue`s past `chunk_active[ci] == 0`. All-masked inputs produce exact `0.0` with `0` NaNs both with and without `sinks` (`fattn_gemm_finalize` and `fattn_gemm_finalize_T`).
- **Measured (`1× Tesla P100-PCIE-16GB`, CUDA 12.4.1, F16 KV, `0031` vs `0030` / `GGML_CUDA_FA_GEMM=0` tile, `0` NaNs):**
  - MLA `192/128` (`v_is_view_of_k=1`): `nt=512, kv=8k` `10.02 → 4.45 ms` (**2.25×**, `9.65 TFLOPS`, `NMSE 3.99e-6`); `nt=2048, kv=8k` `36.30 → 15.76 ms` (**2.30×**, `10.90 TFLOPS`); `nt=2048, kv=16k` `71.26 → 31.19 ms` (**2.28×**, `11.02 TFLOPS`; `PREC=32`: `58.51 ms`, `1.22×`, `NMSE 2.47e-7`).
  - MLA `576/512` (`v_is_view_of_k=1`): `nt=512, kv=8k` `28.78 → 10.69 ms` (**2.69×**, `13.66 TFLOPS`); `nt=1024, kv=16k` `114.66 → 41.26 ms` (**2.78×**, **`14.16 TFLOPS`**, `NMSE 5.18e-6`; `PREC=32`: `82.51 ms`, `1.39×`); `nt=2048, kv=16k` `113.47 → 41.34 ms` (**2.74×**, **`14.13 TFLOPS`**).
  - Gemma `D=256, logit_softcap=50.0`: `nt=1024, kv=8k` `13.22 → 7.20 ms` (**1.84×**, `9.54 TFLOPS`); `nt=2048, kv=16k` `51.99 → 25.39 ms` (**2.05×**, `10.83 TFLOPS`, `NMSE 1.42e-5`; `PREC=32`: `46.16 ms`, `1.13×`).
  - `gpt-oss:20B` `D=64, GQA=8, sinks`, `nt=2048`:
    - `50%`-masked `kv-unified` (`kv=16k`): `79.78 ms` (`0030`) / `97.10 ms` (tile) → **`40.21 ms`** (**1.98×** vs `0030`, **2.42×** vs tile, bit-identical to `0030`).
    - `50%`-masked `kv-unified` (`kv=32k`): `158.99 ms` (`0030`) / `207.21 ms` (tile) → **`79.99 ms`** (**1.99×** vs `0030`, **2.59×** vs tile, bit-identical to `0030`).
    - `SWA-128` (`kv=16k`, 7/8 chunks `-inf`): `79.76 ms` (`0030`) → **`10.85 ms`** (**7.35×** vs `0030`).
    - Full unmasked (`kv=16k`, 0 chunks skipped): `77.14 → 77.21 ms` (parity, `+0.09%`).
  - Correctness: `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT`: **`2,936/2,936` passed** in default `PREC=16` and **`2,936/2,936` passed** in `GGML_CUDA_FA_GEMM_PREC=32`; targeted suite (`192/128`, `576/512`, `320/256`, `128/64`, `softcap=30/50`, `mask->ne[3]=2/4` + wraparound, first/mid/half/SWA/all-`-inf` ± `sinks`): **`20/20` passed** (`PREC=16`, `NMSE 8.1e-7..2.4e-5`, exact `0.0` on all-`-inf`) and all `fattn-gemm` cases passed in `PREC=32` (`NMSE 2.5e-9..1.8e-5`, exact `0.0`).
- **Kill switch:** `GGML_CUDA_FA_GEMM=0`.

### `0032` — GP100 `fattn-tile.cuh` config sweep (`D = 64, 128, 256`) + `Q4_0` `fattn-vec.cuh` `HFMA2`
Replaces the untuned generic `occupancy=2, nbatch_fa=64, nbatch_K=64` tile parameters on GP100 (`sm_60`) for non-GQA-6 shapes and removes emulated `dp4a` from `Q4_0` KV decode in `fattn-vec.cuh`:
- **Strict GP100 guard (`fattn-tile.cuh`):** Volta (`sm_70`) also calls `ggml_cuda_fattn_tile_get_config_nvidia_fp16` for `nt * gqa <= 16`, so P100-tuned entries live in a dedicated `ggml_cuda_fattn_tile_get_config_nvidia_gp100(DKQ, DV, ncols)` dispatched only when `GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_PASCAL` on host and `__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL && !defined(GGML_USE_MUSA)` on device. Volta+ and `sm_61` keep stock behavior; cross-arch compilation verified clean for `sm_61` and `sm_70`.
- **Systematic 453-config sweep (`D ∈ {64, 128, 256}`, `ncols ∈ {2, 4, 8, 16, 32}`):** Swept `(nthreads, occupancy, nbatch_fa, nbatch_K)` on `1× Tesla P100-PCIE-16GB` (CUDA 12.4.1, boost-clock matched at `1328 MHz` with 350 ms GPU warmup per binary) across `kv = 2k..32k` for both `F16` and direct-tile `Q8_0` KV. Only 9 zero-spill (`STACK=0`), `<= 29,184 B` static-smem, zero-regression wins were kept (`D=64 nc=2,4,32` and `D=256 nc=2,16,32` stay stock because candidates spilled or regressed on `Q8_0` / prefill):
  - `( 64,  64,  8)` → `(256, 3, 128,  64)` [`20,480 B`, `REG 72/80`, `3 blk/SM`]: F16 **`-3.8%`** geomean (**`-5.7%`** at `32k`: `159.0 → 150.0 µs`), Q8_0 parity (`+0.05%`, `-2.4%` at `32k`: `191.2 → 186.7 µs`).
  - `( 64,  64, 16)` → `(256, 3,  64,  64)` [`12,800 B`, `REG 70/77`, `3 blk/SM`]: F16 `-0.5%`, Q8_0 `-1.7%` (`-4.3%` at `16k`).
  - `(128, 128,  2)` → `( 64, 2,  32, 128)` [` 9,088 B`, `REG 94/167`, `7/6 blk`]: F16 `-0.9%`, Q8_0 **`-21.0%`** (**`-25.8%`** at `32k`).
  - `(128, 128,  4)` → `(128, 3,  64, 128)` [`18,432 B`, `REG 109/157`, `3 blk`]: F16 `-1.3%`, Q8_0 **`-7.5%`** (**`-12.6%`** at `32k`).
  - `(128, 128,  8)` → `(128, 5,  32, 128)` [`11,008 B`, `REG 88/96`, `5 blk/SM`]: F16 **`-11.5%`** (**`-16.6%`** at `32k`), Q8_0 `-1.3%`.
  - `(128, 128, 16)` → `(256, 2,  64, 128)` [`23,040 B`, `REG 119/128`, `2 blk`]: F16 `-2.3%`, Q8_0 parity (`+0.2%`).
  - `(128, 128, 32)` → `(256, 2,  64, 128)` [`29,184 B`, `REG 127/128`, `2 blk`]: F16 `-1.2%`, Q8_0 `-1.9%`.
  - `(256, 256,  4)` → `(128, 3,  32, 256)` [`18,944 B`, `REG 143/162`, `3 blk`]: F16 `-1.6%`, Q8_0 **`-10.8%`** (**`-13.4%`** at `32k`).
  - `(256, 256,  8)` → `(256, 3,  32,  64)` [` 8,960 B`, `REG 80/80`, `3 blk/SM`]: F16 **`-4.0%`** (`-15.0%` at `4k`), Q8_0 **`-3.1%`** (`-16.0%` at `4k`).
- **`Q4_0` `HFMA2` K-cache path + branchless warp-parallel prologue (`fattn-vec.cuh`):** Generalizes `0026`'s `sm_60`-only `gp100_q8_fp16` path to `gp100_q_fp16 = (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_Q4_0)` (`q_bias = -8.0f`, unsigned nibble unpack `((uint32_t) v >> shift) & 0x0F0F0F0Fu` into subnormal `half2` `HFMA2`), replaces `frexpf()`/`ldexpf()` with exact branchless IEEE-754 exponent bit-shifts, distributes `ncols` across warps when `gp100_q_in_smem` is active (shrinking the `D=64 ncols=8 Q4_0` prologue **12×** from `26.7 KB → 2.23 KB`, cutting total SASS `15,013 → 11,684` lines / `828` lines smaller than `0031`, branches `193 → 45`, and `MUFU.EX2` `228 → 28`), and silences unused-variable warnings on non-`sm_60` targets.
- **Measured (`1× Tesla P100-PCIE-16GB`, CUDA 12.4.1, `0031 → 0032`):**
  - End-to-end `llama-bench gpt-oss-20b-MXFP4` (`-ngl 99 -fa 1 -b 2048 -ub 2048 -r 3`, matched `<= 48 °C` start):
    - `f16/f16`: `tg128 @ d16384` `118.95 → 119.62 t/s` (**`+0.56%`**), `tg128 @ d32768` `108.54 → 109.65 t/s` (**`+1.02%`**), `tg128 @ d4096` `130.22 → 130.25 t/s`, `pp2048 @ d0/d4k/d32k` parity (`1,562.9 / 1,292.7 / 629.7 t/s`).
    - `q8_0/q8_0`: `tg128 @ d0` `129.12 → 128.21 t/s` (`-0.7%` on 12 SWA-128 layers), `@ d16384` `112.36 → 111.50 t/s`, `@ d32768` `99.91 → 100.04 t/s` (`+0.13%`).
    - `q4_0/q4_0`: `tg128 @ d0` `104.01 → 107.03 t/s` (**`+2.90%`**), `@ d4096` `90.66 → 94.03 t/s` (**`+3.72%`**), `@ d16384` `76.54 → 81.37 t/s` (**`+6.31%`**), `@ d32768` `62.14 → 66.90 t/s` (**`+7.66%`**).
  - `test-backend-ops perf FLASH_ATTN_EXT`: `D=64 GQA=8 f16 kv=7680` `48.62 → 46.92 µs` (`-3.5%`, `1.04×`); `D=64 GQA=8 q4_0 kv=7680` `211.15 → 194.34 µs` (`-8.0%`, `1.09×`); `D=128 GQA=4 f16 kv=4096` `43.99 → 42.39 µs` (`-3.6%`, `1.04×`); `D=256 GQA=16 q8_0 kv=2048` `43.70 → 35.44 µs` (`-18.9%`, `1.23×`) and `kv=4096` `64.67 → 59.19 µs` (`-8.5%`, `1.09×`).
  - Standalone `Q4_0` `fattn-vec` decode (`0031 → 0032`): `D=64 GQA=8` `kv=4k/16k/32k` `167.3 → 154.5 µs` (`-7.7%`), `342.6 → 301.8 µs` (`-11.9%`), `597.3 → 523.2 µs` (`-12.4%`); `D=128 GQA=4 kv=16k` `188.1 → 157.7 µs` (**`-16.2%`, `1.19×`**); `D=128 GQA=8 kv=32k` `540.7 → 476.4 µs` (`-11.9%`, `1.13×`); `D=256 GQA=4 kv=16k` `278.1 → 188.4 µs` (**`-32.3%`, `1.48×`**); `D=256 GQA=8 kv=32k` `913.9 → 824.1 µs` (`-9.8%`, `1.11×`).
  - `cuobjdump -res-usage` audit: `386 flash_attn_tile + 116 flash_attn_ext_vec` kernels checked; max static `SHARED = 32,256 B` (`<= 48 KB`, safe on CUDA 12.4 and 12.8), `STACK = 0` on all 9 tuned shapes (`F16`, `Q8_0`, and `softcap`).
  - Correctness: `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT`: **`2,936/2,936` passed** (`GGML_CUDA_FA_GEMM=1` and `=0`).

---

## Runtime & server tuning that worked (`llama-server`)

- **`batch-size = 2048` / `ubatch-size = 2048` + `flash-attn = true`:** Cuts `0023` `BN=32` tail-tile share (`26.8% → 15.1% → 8.2%` across `ub 512 → 1024 → 2048`), lifting live prefill `+10.9%` (`1,238 → 1,373 t/s` on 3.7k prompts) for `+446 MiB` loaded VRAM (`~1,000 MiB` free).
- **`ngram-simple (n=7, m=7)`:** Keeps verification batches (`1 + 7 = 8`) inside `0022`/`0024`’s fast `mmid <= 8` FP16 MMVQ path (`+4 MiB` VRAM, mathematically lossless). Tightened from `n=6 → 7` after a 48h production audit showed 6-gram false-positive collisions on `6k–24k` prose/transcripts (`99.3 → 90.2 t/s` at `<40%` acceptance) while preserving big speedups on JSON/config/code edits (`110–122 t/s`).
- **`slot-prompt-similarity = 0.03`:** Lowered `0.25 → 0.05 → 0.03` so ~500-token system prompts on 10k-token chunks hit LCP KV reuse instead of LRU eviction (driving >82% KV reuse at zero VRAM cost).
- **NVMe model storage + resident (no idle sleep):** Moving GGUFs off HDD/bcache onto NVMe cut cold wake `~48–55 s → ~6.0 s`, and removing `--sleep-idle-seconds` keeps warm KV resident across idle gaps.

---

## What did NOT work (summary — full details in [`negative-results.md`](negative-results.md))

1. **Large draft lengths (`m >= 16`) or total logit batch `> 32`:** `1 + 16 = 17` spills MoE `MUL_MAT_ID` past `0022`’s `mmid <= 8` cap into `0023` MMQ and is slower on every workload; before `0024`’s `lm_head` chunking, `ne11 > 8` also triggered a `1,158 MiB` cuBLAS FP16 dequant OOM on `201k`-vocab `output.weight`.
2. **Aggressive n-gram drafting (`n=4, m=7`; `n=8, m=7`; `ngram-map-k`):** `n=4` regressed free-form chat by `-9.4%` (`94.4 → 85.5 t/s`) from false positives; `n=8 > m=7` fired `0%` of the time; `ngram-map-k (n=6, m=7)` was strictly weaker than `ngram-simple` on both JSON (`+4.9%` vs `+12.1%`) and edits (`+2.1%` vs `+30.9%`).
3. **`-ub 2048 -fa 0`:** Hit `16,241 / 16,384 MiB` (99.1%, edge of OOM) and lost to `-fa 1` by `7–33%` at every length.
4. **`fattn-gemm.cu` `PREC=32` at `D = 64`:** Ran `3.5–3.9 TFLOPS` (`26–40%` slower than `flash_attn_tile`’s `5.1–6.2 TFLOPS`) because `S`/`P` HBM2 traffic is 4× heavier per FLOP at `D=64` than `D=256`. Gated out in `0025`.
5. **Switching `fattn-gemm.cu` `NN` `PV` from `ALGO4` to `DEFAULT`:** Only ~3% faster at `D=64` while degrading `NMSE` 3.5× (`1.20e-5 → 4.27e-5`); transposing `PV` to `TT` (`0025`) gave `+37%` throughput cleanly instead.
6. **Putting `Q_h2`/`Q_off`/`Q_post` in registers in `fattn-vec.cuh` at `ncols=6..8`:** Forced `ptxas` to spill `992–2,096 B` of stack per thread under the 128-reg occupancy target; moving folded `Q` to shared memory and routing `q8_0/q8_0` through direct-tile `flash_attn_tile` (`0026`) solved it completely.
7. **Mixed `q8_0/f16` KV cache without `-DGGML_CUDA_FA_ALL_QUANTS=ON`:** Silently falls back to CPU FlashAttention (`23 t/s` prefill at `0%` GPU utilization).
8. **Further `0023`/`0028` MXFP4 GEMM micro-tuning & `--cache-reuse` on SWA:** `0028` pushes MXFP4 MoE GEMM to `13.9–14.5 TFLOPS` (`88–91%` of Pascal's `MMA-only` `HFMA2` roofline; further gains hit hardware `HFMA2` / TDP limits), and `--cache-reuse` (KV shifting) is deliberately left at `0` for Sliding Window Attention models.
