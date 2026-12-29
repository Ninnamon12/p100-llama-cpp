# Fork extensions (`patches/0021`–`0026`): MXFP4 MoE, `gpt-oss:20B`, and GP100 FlashAttention

This fork (`Ninnamon12/p100-llama-cpp`) builds on upstream [`qr0n/p100-llama-cpp`](https://github.com/qr0n/p100-llama-cpp) (`b10660` + `patches/0001`–`0020`) with six additional `sm_60` patches (`0021`–`0026`). All measurements below were taken on a single **Tesla P100-PCIE-16GB** (PCIe 3.0 x4, CUDA 12.4.1, driver `580.196.07`, Ubuntu 26.04.1 LTS) running **`gpt-oss:20B` MXFP4** (`24` layers, `D=DV=64`, `64` Q / `8` KV heads, `32` experts top-4, `K=2880`, 12 SWA-128 + 12 full-attention layers with `attn_sinks`, `201,088`-vocab `Q8_0` `output.weight`).

---

## End-to-end summary (`0020` baseline → `0026` live)

| Metric (`gpt-oss-20b-MXFP4.gguf`, `-fa 1 -ctk f16 -ctv f16`) | `0001`–`0020` baseline | With `0021`–`0026` | Gain |
|---|---:|---:|---:|
| `llama-bench pp2048 @ d0` (`-ub 512 → 2048`) | `503.6 t/s` | **`1,529.9 t/s`** | **3.04×** |
| `llama-bench pp2048 @ d4096` (`-ub 2048`, `0024 → 0025`) | `1,193.1 t/s` (`0024`) | **`1,277.3 t/s`** | **+7.1%** (2.73× vs `0020`) |
| `llama-bench pp2048 @ d16384` (`-ub 2048`, `0024 → 0025`) | `756.7 t/s` (`0024`) | **`893.2 t/s`** | **+18.0%** |
| `llama-bench pp2048 @ d32768` (`-ub 2048`, `0024 → 0025`) | `504.1 t/s` (`0024`) | **`625.3 t/s`** | **+24.1%** |
| `llama-bench pp2048 @ d65536` (`-ub 2048`, `0024 → 0025`) | `302.4 t/s` (`0024`) | **`401.7 t/s`** | **+32.9%** |
| `llama-bench tg128 @ d0` | `79.1 t/s` | **`107.6 t/s`** | **+36.0%** |
| `llama-bench tg128 @ d4096` | — | **`103.3 t/s`** | — |
| `q8_0/q8_0` KV `tg128 @ d0` (`0025 → 0026`) | `78.4 t/s` | **`103.7 t/s`** | **+32.3%** |
| `q8_0/q8_0` KV `tg128 @ d32768` (`0025 → 0026`) | `56.1 t/s` | **`83.4 t/s`** | **+48.6%** |
| `q8_0/q8_0` KV `tg128 @ d65536` (`0025 → 0026`) | `43.4 t/s` | **`70.7 t/s`** | **+63.1%** |
| Live `llama-server` free-form decode (`131k` ctx, 2 slots) | `77.8 t/s` | **`102.7–104.3 t/s`** | **+33%** |
| Live `llama-server` config/JSON edit (`ngram-simple n=7, m=7`) | `~78 t/s` | **`110–122 t/s`** | **+41–56%** |

All new device paths are guarded to `sm_60` (`GGML_CUDA_CC_PASCAL`) and carry runtime kill switches. `tools/verify-source.sh` passes (`OK: llama.cpp/ == b10660 + 26 patches`).

---

## What worked (patches `0021`–`0026`)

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
8. **Further `0023` MXFP4 GEMM micro-tuning & `--cache-reuse` on SWA:** `0023` is already at `12.0 TFLOPS` on 4-bit MoE (diminishing returns), and `--cache-reuse` (KV shifting) is deliberately left at `0` for Sliding Window Attention models.
