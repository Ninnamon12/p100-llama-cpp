# Further Improvements & Roadmap (`0033+`)

_Last updated: 2026-12-31. Grounded in `qr0n/p100-llama-cpp` (`b10660` + `patches/0001`–`0020`) and fork patches `0021`–`0032` (`Ninnamon12/p100-llama-cpp`)._

---

## 1. Established Repo Trend & Patch Discipline

The commit history across `0001`–`0028` follows a clear pattern that keeps patches reviewable, verifiable, and safe to rebase:

1. **Strictly additive, single-concern patches on `b10660`:** Each patch isolates one mechanism rather than rewriting earlier patches (`0007` single-col → `0008` split-K → `0011` multi-col → `0016` Q3_K/Q8_0 multi-col → `0017` overrun fix → `0020` fusion gate).
2. **Small, self-contained PRs (1–3 patches):** Strictly guarded to `sm_60` (`NO_DEVICE_CODE` off GP100), equipped with runtime kill switches, and verified with `test-backend-ops`, perplexity/KLD, and `tools/verify-source.sh`.
3. **Prove on one target, then close remaining fallbacks:** `0001`–`0020` proved `HFMA2` on dense K-quants and GDN; `0021`–`0028` proved MoE (`MUL_MAT_ID` decode + tiled GEMM prefill), `K % 32` relaxation, `fattn-gemm` fixes, and direct-tile `Q8_0` KV FlashAttention. The next wave generalizes those wins across all P100 workloads.

---

## 2. Phase 1 — Upstream Existing `0021`–`0028` in Clean PRs

Keep upstream PRs tightly scoped rather than bundling all 8 patches together:

1. **PR #9 (open, keep focused): `0021`–`0023`** — `K % 32` `Q8_0`/`IQ4_NL`/RMSNorm + MXFP4 `MUL_MAT_ID` MMVQ & tiled GEMM foundation.
2. **Independent Attention PR: `0025` + `0026`** — Zero dependency on `0021`–`0024` and benefits every P100 user immediately:
   - `0025` fixes the latent `red[0]` shared-memory WAR race in `0010`'s `fattn_gemm_softmax`, adds `sinks` support, vectorizes softmax (`uint4`), and transposes FP16 `PV` for `DV < 128`.
   - `0026` adds direct-tile + `HFMA2`-vec `Q8_0` KV FlashAttention (`0 MiB` FP16 staging; `2.34–2.61×` faster `Qwen3.8` `D=256` FA and `+32%` to `+63%` `gpt-oss` `q8_0` decode).
3. **Follow-up MXFP4/MoE PR (after #9): `0024` + `0027` + `0028`** — MoE decode fusion + post-`down_proj` reduction + `lm_head` chunking, direct `E2M1 -> FP16` + direct-`LDS` + wave tuning, and `BN=128` packed-B GEMM.

### Quick Doc Cleanups Before Upstreaming
- [x] Remove the verbatim duplicate `### 0028` section in `docs/mxfp4-and-gpt-oss.md` (done with `0029`).
- [x] Update `README.md` references from `0021`–`0026` / `all 26 patches` to `0021`–`0029` / `all 29 patches`, and update the `-ctk q8_0` note to mention `0026`'s direct-tile `q8_0/q8_0` path when VRAM is tight (done with `0029`).
- [ ] Add a brief superseding note to `docs/further-work.md` (still dated `2026-09-12`).

---

## 3. Phase 2 — Broadening Patches (`0029`–`0035`)

### `0029` — Port `0027`'s direct-`LDS` fix to the remaining 5 staged MMVQ kernels _(Done)_
- **Target:** `llama.cpp/ggml/src/ggml-cuda/mmvq-gp100.cu` (`gp100_mmvq_q6_K`, `gp100_mmvq_q6_K_nc`, `gp100_mmvq_q3_K`, `gp100_mmvq_b32_nc`, `gp100_mmvq_q3_K_nc`, plus `gp100_mmvq_b32`).
- **Implemented:** Factored `gp100_lds_reader` (`u32`, `u64`, `u16_even`, streaming `d_and_seed`/`next_u32_p2` via `__funnelshift_rc`), eliminating all generic 64-bit `LD.E` (`0` left) and shared-memory `LEA.HI.X` across all staged MMVQ kernels (`q6_K<8>` `REG 202 → 137`, `q6_K<4>` `121 → 91`, `q3_K_nc<4,4>` `203 → 168`, `<4,6>` `STACK 8 → 0`, `b32_nc<Q8_0>` `NC=5` `176 → 168`, `NC=7` `214 → 181`).
- **Measured (`test-backend-ops perf MUL_MAT`, `4096×14336`, `0028 → 0029`):**
  - `q6_K`: `n=1` `+11.6%`, `n=2` `+16.6%`, `n=4` `+10.1%`, `n=5` `+65.7%` (`232.2` vs `384.6 µs` generic), `n=8` `+8.3%` (`502.7` vs `544.4 µs`) — **unlocked `Q6_K_nc` across all `2..8` cols**.
  - `q3_K`: `n=1` `+13.4%`, `n=2` `+10.2%`, `n=4` `+3.4%`, `n=8` `+15.1%`.
  - `q8_0`: `n=2` `+1.7%`, `n=4` `+6.0%`, `n=8` `+2.5%` (note: at `n=5..8`, `b32_nc` still trails generic int8 `397.5` vs `502.7 µs` at `n=8` when cross-row activation CSE breaks; kept enabled for `0024`'s `lm_head` chunking).
  - `iq4_nl`: `n=1` `+4.2%`, `n=2` `+17.0%` (`108.8` vs `127.2 µs`), `n=3` `+27.2%` (`124.6` vs `158.4 µs`) — **enabled `IQ4_NL_nc` for `2..3` cols on `ne[1] >= 2048`** (`n=4..8` stay generic because cross-row activation CSE breaks at `NC >= 4`: `262.1` vs `189.2 µs`).
  - Correctness: `MUL_MAT` `145/145`, `MUL_MAT_VEC_FUSION` `446/446`, `tools/verify-source.sh` passes (`b10660 + 29 patches`).

### `0030` — Extract `mmq-gp100.cu` TU + pluggable A-tile loader (`MXFP4`, `Q8_0`, `Q4_0` MoE prefill) _(Done)_
- **Target:** `mmvq-gp100.{cu,cuh}`, new `mmq-gp100.{cu,cuh}`, `mmq.cu`, and `ggml-cuda.cu`.
- **Implemented:**
  - Extracted the entire MoE prefill GEMM (`1,305` lines) out of `mmvq-gp100.cu` (`3,966 → 2,661` lines, `-33%`) into `mmq-gp100.{cu,cuh}` so MMVQ and MMQ compile in parallel.
  - Factored a templated `QK=32` A-tile loader trait (`gp100_mmq_a_loader<type, B128_SPLIT>`) sharing the quant-agnostic `BN=128`/`64`/`32` packed-B gather, `HFMA2` MMA core, and fused `gate+up+bias+GLU` / `ADD_ID` bias epilogues across `MXFP4`, `Q8_0` (in-place stage 0/1 streaming, exact `0x6400` FP16 bias unpack), and `Q4_0` (exact `0x6400` nibble unpack + deferred `kb+1` prefetch).
  - `cuobjdump -res-usage`: `STACK:0` across all 75 kernels (`b128`: `MXFP4` `REG:80`, `Q8_0` `REG:79`, `Q4_0` `REG:78`, all `3 blk/SM`).
- **Measured (`0030` vs `GGML_CUDA_GP100_MMQ_DISABLE=1`):**
  - `test-backend-ops perf MUL_MAT_ID` (`32` experts top-4, `1792×2048`): `q4_0` **2.57–4.43×** (`n=512` `8.90 TFLOPS`), `q8_0` **1.77–2.73×** (`n=512` `6.32 TFLOPS`); (`128` experts top-8, `768×2048`): `q4_0` **2.23–4.29×**, `q8_0` **1.84–2.65×**.
  - Standalone `32×4` `2880×2880` `n=2048` (`BN=128`): `q4_0` fused `gate+up` **`14.25 TFLOPS`** (**3.37×**), `q8_0` **`13.61 TFLOPS`** (**3.09×**), `mxfp4` **`13.82 TFLOPS`** (**3.39×**).
  - `llama-bench gpt-oss-20b-MXFP4`: `pp512` `1,366.42 ± 5.88 t/s`, `pp2048` `1,563.20 ± 1.66 t/s` (`0028` parity).
  - Correctness: `MUL_MAT_ID` `223/223`, `MUL_MAT_ID_FUSION` `3/3`, `MUL_MAT` `153/153`, skewed-routing `BN=128/64/32` + fused GLU/bias `60/60`, `tools/verify-source.sh` passes (`b10660 + 30 patches`).

### `0031` — Broaden `fattn-gemm.cu` across models + skip fully-masked KV chunks _(Done)_
- **Target:** `llama.cpp/ggml/src/ggml-cuda/fattn-gemm.cu`.
- **Implemented:**
  - Lifted `K->ne[0] != V->ne[0]` (unlocking MLA `192/128`, `576/512`, and `320/256`, including `v_is_view_of_k`), aligned the `PREC=32` gate to `std::min(K->ne[0], V->ne[0]) < 128`, and validated `t->nb[1] % ggml_type_size(t->type) == 0`.
  - Added `template <..., bool use_softcap>` to `fattn_gemm_softmax` applying `logit_softcap * tanhf((4.0f / logit_softcap) * S)` strictly before adding `mask` (zero extra instructions when `logit_softcap == 0.0f`).
  - Added multi-sequence mask support (`mask->ne[3] >= 1`, indexing `(s % mask->ne[3]) * mask->nb[3]`, while keeping per-head `mask->ne[2] != 1` declined).
  - Extended `fattn_gemm_mask_first_nz` to emit `uint8_t chunk_active[n_chunks]` (`<= 128 B` D2H once per sequence, guarded against CUDA stream capture) and skipped chunks with `chunk_active[ci] == 0` (verified exact `0.0` / `0` NaNs on all-`-inf` masks ± `sinks`).
- **Measured (`0031` vs `0030` / tile, F16 KV, `0` NaNs):**
  - MLA `192/128` (`v_view`): **2.25–2.30×** (up to `11.02 TFLOPS`); MLA `576/512` (`v_view`): **2.69–2.78×** (up to `14.16 TFLOPS`); Gemma `D=256, softcap=50`: **1.84–2.05×** (up to `10.83 TFLOPS`).
  - `gpt-oss:20B` `D=64, GQA=8, sinks`, `nt=2048`: `50%`-masked `kv-unified` `kv=16k/32k` **1.98–1.99×** vs `0030` (**2.42–2.59×** vs tile); `SWA-128` `kv=16k` **7.35×** vs `0030`; full unmasked `kv=16k` parity (`+0.09%`).
  - Correctness: `test-backend-ops FLASH_ATTN_EXT` **`2,936/2,936`** (`PREC=16`) and **`2,936/2,936`** (`PREC=32`), targeted edge-case suite `20/20` (`PREC=16`), `tools/verify-source.sh` passes (`b10660 + 31 patches`).

### `0032` — GP100 `fattn-tile.cuh` config sweep (`D = 64, 128, 256`) + `Q4_0` `fattn-vec.cuh` `HFMA2` _(Done)_
- **Target:** `llama.cpp/ggml/src/ggml-cuda/fattn-tile.cuh` and `llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh`.
- **Implemented:**
  - Added GP100-only `ggml_cuda_fattn_tile_get_config_nvidia_gp100(DKQ, DV, ncols)` guarded on host (`GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_PASCAL`) and device (`__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL && !defined(GGML_USE_MUSA)`) so Volta+ (`sm_70+`) and `sm_61` keep stock behavior.
  - Swept 453 `(nthreads, occupancy, nbatch_fa, nbatch_K)` candidates at boost-locked `1328 MHz` across `D ∈ {64, 128, 256}` and `ncols ∈ {2, 4, 8, 16, 32}` for both `F16` and direct-tile `Q8_0` KV, retaining 9 zero-spill (`STACK=0`), `<= 29,184 B` static-smem, zero-regression configs (`D=64 nc=8,16`; `D=128 nc=2,4,8,16,32`; `D=256 nc=4,8`; max audited smem across `386 tile + 116 vec` kernels is `32,256 B <= 48 KB`).
  - Generalized `0026`'s `sm_60`-only `gp100_q8_fp16` path in `fattn-vec.cuh` to `gp100_q_fp16` covering both `Q8_0` (`-128.0f`) and `Q4_0` (`-8.0f`, unsigned nibble unpack into subnormal `half2` `HFMA2`), and replaced `frexpf()`/`ldexpf()` with branchless IEEE-754 exponent bit-shifts + warp-parallel `j` loop (`12×` smaller prologue: `26.7 → 2.23 KB`, `0` `frexpf`/`ldexpf`).
- **Measured (`0031 → 0032`, `1328 MHz` boost-clock matched):**
  - Tile geomean (`kv=2k..32k`): `D=64 nc=8` F16 `-3.8%` (`-5.7%` at `32k`) / Q8_0 parity (`-2.4%` at `32k`); `D=128 nc=8` F16 `-11.5%` (`-16.6%` at `32k`); `D=128 nc=2/4` Q8_0 `-21.0%`/`-7.5%` (`-25.8%`/`-12.6%` at `32k`); `D=256 nc=4` Q8_0 `-10.8%` (`-13.4%` at `32k`); `D=256 nc=8` F16 `-4.0%` / Q8_0 `-3.1%`.
  - End-to-end `llama-bench gpt-oss-20b-MXFP4`: `f16` `tg128 @ d32k` `108.54 → 109.65 t/s` (`+1.02%`, `pp2048` parity); `q4_0` `tg128 @ d0/d4k/d16k/d32k` **`+2.90%` / `+3.72%` / `+6.31%` / `+7.66%`** (`62.14 → 66.90 t/s` at `32k`).
  - `test-backend-ops perf FLASH_ATTN_EXT`: `D=64 GQA=8 f16 kv=7680` `-3.5%`, `q4_0 kv=7680` `-8.0%` (`1.09×`); `D=128 GQA=4 f16 kv=4096` `-3.6%`; `D=256 GQA=16 q8_0 kv=2048/4096` `-18.9%`/`-8.5%`.
  - Standalone `Q4_0` `fattn-vec`: `D=64 GQA=8` `-7.7%` to `-12.4%`; `D=128 GQA=4 kv=16k` `-16.2%` (`1.19×`); `D=256 GQA=4 kv=16k` `-32.3%` (`1.48×`).
  - Correctness: `test-backend-ops FLASH_ATTN_EXT` **`2,936/2,936`** (`GGML_CUDA_FA_GEMM=1` and `=0`), cross-arch compile clean (`sm_61`, `sm_70`), `tools/verify-source.sh` passes (`b10660 + 32 patches`).

### `0033` — Broaden `0022`/`0024` MoE `MUL_MAT_ID` decode (`n = 1..8`) to all GP100 quants
- **Target:** `mmvq-gp100.cu` (`L1866` `if (ids) return false;`), `mmvq.cu` (`L287` `get_mmvq_mmid_max_batch`), and `ggml-cuda.cu` (`L4444` `MXFP4`-only gate on `gp100_moe_sum_add`).
- **Mechanism:**
  - Add `s16` half-block sums to `gp100_prep_act_2d` (for `Q6_K`).
  - Add a thin `blockIdx.y` expert-indexing preamble (`expert = ids[tok * stride_ids + slot]`) to `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `IQ4_NL`, and `Q3_K` while leaving their inner K-loops untouched.
  - Raise `get_mmvq_mmid_max_batch` from `4 → 8` for all GP100-supported types (also closing the `n=5..8` low-occupancy `Q8_0` `BN=32` gap from `0030`) and generalize `0024`'s post-`down_proj` `gp100_moe_sum_add` beyond `MXFP4`.
- **Expected impact:** Moves all non-MXFP4 MoE models (`Qwen3-30B-A3B`, `Qwen3-Coder-Next`, `Qwen3.5-MoE`, `Mixtral`, `DeepSeek`, `GLM-4.5-Air`, `Llama-4`) off emulated-`dp4a` `mul_mat_vec_q` for batch `1..8`.

### `0034` — Extend `mmq-gp100.cu` A-tile loaders to K-quants (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`)
- **Target:** `mmq-gp100.cu` (building directly on `0030`'s pluggable `gp100_mmq_a_loader` trait).
- **Mechanism:** Add `QK_K = 256` A-tile loader specializations folding super-block scale and min (`d * sc * q - dmin * m`) directly into FP16 `A_sh` during `BK=32` tile staging so the `B_sh` gather, `BN=128`/`64`/`32` MMA loop, and fused GLU/bias epilogue remain completely unchanged.
- **Expected impact:** Brings `0023`/`0028`/`0030`'s `2.5–4.4×` MoE prefill speedup to `Q4_K_M`/`Q5_K_M`/`Q6_K`/`IQ4_XS` quantized MoE models.

### `0035` — `fattn-gemm` CUDA 12.6–12.9 `PREC=16` re-test
- **`fattn-gemm.cu`:**
  - Re-test `GGML_CUDA_FA_GEMM_PREC=16` on CUDA 12.6/12.8/12.9 now that `0025` fixed the `red[0]` WAR race in `fattn_gemm_softmax` (could remove the `-17%` to `-27%` `PREC=32` penalty from `0015` on non-12.4 toolchains).

---

## 4. Phase 3 — Additional Dense Quants, Bugs, Multi-GPU & Maintenance

- **Dense quant & epilogue gaps (`mmvq-gp100.cu`):**
  - Add `Q4_0` (18-byte `QK=32` blocks, no LUT) and `Q2_K` to `gp100_mmvq`.
  - Extend templated `HAS_EPILOGUE` (bias/residual from `0024`) and `GEGLU` (Gemma 2/3) to dense K-quants.
- **Open Issue #7 (`qwen3next` illegal memory access on 2× P100):**
  - Audit `0009`/`0011`/`0018` in `gated_delta_net.cu` (`ggml_cuda_gdn_state_gather`) and `ggml-cuda.cu` (`ggml_cuda_gp100_gdn_gather`), verifying tensor device/buffer residency under multi-GPU `--fit` splits and `CPW = 4` bounds.
- **Multi-GPU AllReduce (`allreduce.cu`):**
  - Copy-engine transfers remain ~9.3% of 2-GPU prefill; sweep `copy_threshold`, chunk size, and native `fp16` vs software `bf16` wire format on Pascal.
- **Further split `mmvq-gp100.cu` (`2,661` lines after `0030` extracted `mmq-gp100.cu`):**
  - Split remaining MMVQ kernels into `mmvq-gp100-common.cuh`, `mmvq-gp100-kquants.cu`, `mmvq-gp100-b32.cu`, and `mmvq-gp100-mxfp4.cu` if `0033` MMVQ `MUL_MAT_ID` instantiations grow compile time.
- **Build & Test Tooling:**
  - Warn in `build.sh` when CUDA 12.x != 12.4 (noting `0015`'s `PREC=32` fallback), and add optional `ccache` / `GGML_CUDA_FA_ALL_QUANTS` toggles.
  - Add a one-command regression script in `tools/` running `test-backend-ops` over all GP100-touched ops (`MUL_MAT`, `MUL_MAT_ID`, `MUL_MAT_VEC_FUSION`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `SSM_CONV`, `RMS_NORM`) plus `tools/verify-source.sh`.
- **Rebase `b10660` → newer `llama.cpp`:**
  - Perform after the patch series stabilizes, gated on `tools/verify-source.sh` and the full `test-backend-ops` + perplexity suite.
