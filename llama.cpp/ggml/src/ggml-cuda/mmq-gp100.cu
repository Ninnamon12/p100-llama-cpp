// GP100 (sm_60) fp16 HFMA2 tiled GEMM for MoE MUL_MAT_ID prefill (replaces dp4a-emulated MMQ).
// Uses ggml_cuda_launch_mm_ids_helper on GPU (zero host sync), gathers compacted activations to
// power-of-2 row-normalized fp16 (B_f16 or per-tile transposed B_packed for BN=128), then runs a
// 128 x BN x 32 shared-memory tiled HFMA2 GEMM with a pluggable per-quant A-tile loader
// (MXFP4, Q8_0, Q4_0) and optional fused gate+up+bias+GLU / standalone ADD_ID bias epilogue.
//
// Device code is compiled for sm_60 only, so every other architecture's SASS is unchanged.

#include "mmq-gp100.cuh"
#include "mmid.cuh"
#include "unary.cuh"

#include <cstdlib>

static __device__ __forceinline__ uint32_t gp100_mmq_lop3_or_and(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    // a | (b & c): ta=0xF0, tb=0xCC, tc=0xAA -> 0xF0 | (0xCC & 0xAA) = 0xF8
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Gather compacted activations to row-normalized FP16 (max |B_f16| in [0.125, 0.25)) + exact power-of-2 B_scale[row].
// Keeping |B_f16| <= 0.25 guarantees HFMA2 accumulation cannot overflow FP16 across K (even for K=32768)
// and prevents FP16 underflow for small activations, with zero precision loss from power-of-2 scaling.
static __global__ void __launch_bounds__(256) gp100_mmq_gather_f16(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1,
        half * __restrict__ B_f16, float * __restrict__ B_scale,
        const int K, const int ne_get_rows, const int64_t s11) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int row = blockIdx.x;
    if (row >= ne_get_rows) {
        return;
    }
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int src_row = ids_src1[row];
    const float * src_ptr = src1 + (int64_t) src_row * s11;
    half * dst_ptr = B_f16 + (int64_t) row * K;
    const int k4_end = K >> 2;

    // Fast path: K <= 4096 (<= 4 float4s/thread) keeps all values in registers (single global read)
    float4 regs[4];
    float amax = 0.0f;
    if (k4_end <= 1024) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = tid + i * 256;
            if (idx < k4_end) {
                const float4 v = __ldg((const float4 *) src_ptr + idx);
                regs[i] = v;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    } else {
        for (int idx = tid; idx < k4_end; idx += 256) {
            const float4 v = __ldg((const float4 *) src_ptr + idx);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    __shared__ float s_amax[8];
    if (lane == 0) {
        s_amax[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_amax[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, o));
        }
        if (lane == 0) {
            float sc = 0.0f, inv_sc = 0.0f;
            if (m > 0.0f) {
                int e = 0;
                frexpf(m, &e);
                sc     = ldexpf(1.0f, -e - 2); // max |v * sc| in [0.125, 0.25)
                inv_sc = ldexpf(1.0f,  e + 2);
            }
            s_amax[0]    = sc;
            B_scale[row] = inv_sc;
        }
    }
    __syncthreads();
    const float sc = s_amax[0];

    if (k4_end <= 1024) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = tid + i * 256;
            if (idx < k4_end) {
                const float4 v = regs[i];
                half2 h[2];
                h[0] = __floats2half2_rn(v.x * sc, v.y * sc);
                h[1] = __floats2half2_rn(v.z * sc, v.w * sc);
                *((uint2 *) dst_ptr + idx) = *(const uint2 *) h;
            }
        }
    } else {
        for (int idx = tid; idx < k4_end; idx += 256) {
            const float4 v = __ldg((const float4 *) src_ptr + idx);
            half2 h[2];
            h[0] = __floats2half2_rn(v.x * sc, v.y * sc);
            h[1] = __floats2half2_rn(v.z * sc, v.w * sc);
            *((uint2 *) dst_ptr + idx) = *(const uint2 *) h;
        }
    }
#else
    GGML_UNUSED_VARS(src1, ids_src1, B_f16, B_scale, K, ne_get_rows, s11);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int GLU_OP>
static __device__ __forceinline__ float gp100_mmq_apply_glu(
        const float up, const float gate, const float glu_alpha, const float glu_limit) {
    if constexpr (GLU_OP == GGML_GLU_OP_SWIGLU) {
        return up * ggml_cuda_op_silu_single(gate);
    } else if constexpr (GLU_OP == GGML_GLU_OP_GEGLU) {
        return up * ggml_cuda_op_gelu_single(gate);
    } else if constexpr (GLU_OP == GGML_GLU_OP_SWIGLU_OAI) {
        return ggml_cuda_op_swiglu_oai_single(gate, up, glu_alpha, glu_limit);
    } else {
        return up * gate;
    }
}

struct gp100_b128_tile_desc {
    int32_t expert;
    int32_t n0;
    int32_t tile_idx;
    int32_t col_off; // 0 or 64 within the 128-col B_packed tile
};

// Build compact B_packed tile worklists on GPU (zero host sync) for large-batch MoE prefill.
// Partitioning each expert's col_diff into 128-col B_packed tiles:
//   rem > rem_split -> work128 (BN=128, 256t)
//   64 < rem <= rem_split -> work64 (col_off=0) + work32 (col_off=64)
//   32 < rem <= 64  -> work64  (col_off=0)
//   1 <= rem <= 32  -> work32  (col_off=0)
static __global__ void __launch_bounds__(32) gp100_mmq_build_b128_tiles(
        const int32_t * __restrict__ expert_bounds,
        gp100_b128_tile_desc * __restrict__ all_tiles,
        gp100_b128_tile_desc * __restrict__ work128,
        gp100_b128_tile_desc * __restrict__ work64,
        gp100_b128_tile_desc * __restrict__ work32,
        int32_t * __restrict__ counts,
        const int n_experts, const int rem_split) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    if (threadIdx.x != 0) {
        return;
    }
    int32_t c128 = 0, c64 = 0, c32 = 0, tot = 0;
    for (int e = 0; e < n_experts; e++) {
        const int col_diff = expert_bounds[e + 1] - expert_bounds[e];
        for (int n0 = 0; n0 < col_diff; n0 += 128) {
            const int rem = col_diff - n0;
            const gp100_b128_tile_desc desc = { e, n0, tot, 0 };
            all_tiles[tot] = desc;
            if (rem > rem_split) {
                work128[c128++] = desc;
            } else if (rem > 64) {
                work64[c64++] = { e, n0,      tot, 0  };
                work32[c32++] = { e, n0 + 64, tot, 64 };
            } else if (rem > 32) {
                work64[c64++] = desc;
            } else {
                work32[c32++] = desc;
            }
            tot++;
        }
    }
    counts[0] = c128;
    counts[1] = c64;
    counts[2] = c32;
    counts[3] = tot;
#else
    GGML_UNUSED_VARS(expert_bounds, all_tiles, work128, work64, work32, counts, n_experts, rem_split);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Fused gather + per-column power-of-2 amax normalization + transpose into contiguous per-tile
// B_packed[tile_idx][K][128] (each 128-col tile is zero-padded past col_diff and fits in L2 across M-tiles).
// Grid: (4, max_total_tiles, 1), Block: 256 threads (each block handles 32 consecutive columns).
static __global__ void __launch_bounds__(256) gp100_mmq_gather_pack128(
        const float * __restrict__ src1, const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ expert_bounds,
        const gp100_b128_tile_desc * __restrict__ all_tiles,
        const int32_t * __restrict__ counts,
        half * __restrict__ B_packed, float * __restrict__ B_scale,
        const int K, const int64_t s11) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int tile_pos = blockIdx.y;
    if (tile_pos >= counts[3]) {
        return;
    }
    const gp100_b128_tile_desc desc = all_tiles[tile_pos];
    const int expert   = desc.expert;
    const int n0       = desc.n0;
    const int col_low  = expert_bounds[expert];
    const int col_diff = expert_bounds[expert + 1] - col_low;
    const int rem      = col_diff - n0;
    const int sub32    = blockIdx.x; // 0..3 -> cols sub32*32 .. sub32*32+31
    // Skip padding sub-tiles that neither BN=32 (rem<=32), BN=64 (rem<=64), nor 64+32 split (rem<=96) will read
    if ((sub32 == 1 && rem <= 32) || (sub32 >= 2 && rem <= 64) || (sub32 == 3 && rem <= 96)) {
        return;
    }

    const int tid    = threadIdx.x; // 0..255
    const int lane   = tid & 31;
    const int warp   = tid >> 5;    // 0..7
    const int k4_end = K >> 2;

    __shared__ float s_sc[32];
    __shared__ const float * s_src[32];

    // Pass 1: 8 warps x 4 columns/warp -> find per-column amax, write exact power-of-2 B_scale
    for (int c = 0; c < 4; c++) {
        const int lc = warp * 4 + c;
        const int gn = n0 + sub32 * 32 + lc;
        if (gn < col_diff) {
            const int col_idx = col_low + gn;
            const float * sp  = src1 + (int64_t) ids_src1[col_idx] * s11;
            if (lane == 0) {
                s_src[lc] = sp;
            }
            float amax = 0.0f;
            for (int idx = lane; idx < k4_end; idx += 32) {
                const float4 v = __ldg((const float4 *) sp + idx);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
            }
            if (lane == 0) {
                float sc = 0.0f, inv_sc = 0.0f;
                if (amax > 0.0f) {
                    int e = 0;
                    frexpf(amax, &e);
                    sc     = ldexpf(1.0f, -e - 2);
                    inv_sc = ldexpf(1.0f,  e + 2);
                }
                s_sc[lc]         = sc;
                B_scale[col_idx] = inv_sc;
            }
        } else if (lane == 0) {
            s_src[lc] = nullptr;
            s_sc[lc]  = 0.0f;
        }
    }
    __syncthreads();

    // Pass 2: convert & transpose in 32x32 shared-memory tiles -> 64B coalesced uint2 writes per K-row
    __shared__ half smem[32][33]; // +1 pad eliminates shared-memory bank conflicts
    const int c_in       = tid >> 3;        // 0..31 (column)
    const int k4_i       = tid & 7;         // 0..7  (float4 within 32 K)
    const float * my_src = s_src[c_in];
    const float   my_sc  = s_sc[c_in];

    const int k_out      = tid >> 3;        // 0..31 (K row)
    const int c_out      = (tid & 7) * 4;   // 0, 4, ..., 28 (4 halfs = uint2)
    half * dst_tile      = B_packed + (int64_t) desc.tile_idx * (int64_t) K * 128 + sub32 * 32;

    for (int k0 = 0; k0 < K; k0 += 32) {
        half h0 = __float2half(0.0f), h1 = h0, h2 = h0, h3 = h0;
        const int k4 = (k0 >> 2) + k4_i;
        if (my_src && k4 < k4_end) {
            const float4 v = __ldg((const float4 *) my_src + k4);
            const half2 p0 = __floats2half2_rn(v.x * my_sc, v.y * my_sc);
            const half2 p1 = __floats2half2_rn(v.z * my_sc, v.w * my_sc);
            h0 = __low2half(p0); h1 = __high2half(p0);
            h2 = __low2half(p1); h3 = __high2half(p1);
        }
        smem[k4_i * 4 + 0][c_in] = h0;
        smem[k4_i * 4 + 1][c_in] = h1;
        smem[k4_i * 4 + 2][c_in] = h2;
        smem[k4_i * 4 + 3][c_in] = h3;
        __syncthreads();
        if (k0 + k_out < K) {
            half out4[4] = {
                smem[k_out][c_out + 0], smem[k_out][c_out + 1],
                smem[k_out][c_out + 2], smem[k_out][c_out + 3]
            };
            *(uint2 *) (dst_tile + (int64_t) (k0 + k_out) * 128 + c_out) = *(const uint2 *) out4;
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(src1, ids_src1, expert_bounds, all_tiles, counts, B_packed, B_scale, K, s11);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// ----------------------------------------------------------------------------------------------------
// Pluggable A-tile loader traits for QK=32 block quants (MXFP4, Q8_0, Q4_0).
// B128_SPLIT == true:  256 threads (a_half in {0, 1}), each thread loads/unpacks W = 2 uint32s (8 weights/stage).
// B128_SPLIT == false: 128 threads (a_half == 0),      each thread loads/unpacks W = 4 uint32s (16 weights/stage).
// ----------------------------------------------------------------------------------------------------

template <int W>
static __device__ __forceinline__ void gp100_mmq_load_u32_unaligned(const uint8_t * ptr, uint32_t out[W]) {
    const uintptr_t qa  = (uintptr_t) ptr;
    const uint32_t * qp = (const uint32_t *) (qa & ~(uintptr_t) 3);
    const uint32_t  sh  = (uint32_t) ((qa & 3) * 8);
    uint32_t w[W + 1];
#pragma unroll
    for (int i = 0; i < W; i++) {
        w[i] = __ldg(qp + i);
    }
    w[W] = sh ? __ldg(qp + W) : 0u;
#pragma unroll
    for (int i = 0; i < W; i++) {
        out[i] = __funnelshift_r(w[i], w[i + 1], sh);
    }
}

template <int W, int A_STRIDE>
static __device__ __forceinline__ void gp100_mmq_store_a_sh_pairs(
        half (&A_sh)[2][16][A_STRIDE], const int st, const int k_base,
        const int row_pair, const int odd,
        const uint32_t (&p0)[W], const uint32_t (&p1)[W]) {
#pragma unroll
    for (int wi = 0; wi < W; wi++) {
        const uint32_t peer0 = __shfl_xor_sync(0xFFFFFFFF, p0[wi], 1);
        const uint32_t peer1 = __shfl_xor_sync(0xFFFFFFFF, p1[wi], 1);
        const uint32_t out0  = odd ? __byte_perm(peer0, p0[wi], 0x7632) : __byte_perm(p0[wi], peer0, 0x5410);
        const uint32_t out1  = odd ? __byte_perm(peer1, p1[wi], 0x7632) : __byte_perm(p1[wi], peer1, 0x5410);
        *(uint32_t *) &A_sh[st][k_base + wi * 4 + 0 + odd][row_pair] = out0;
        *(uint32_t *) &A_sh[st][k_base + wi * 4 + 2 + odd][row_pair] = out1;
    }
}

template <ggml_type type, bool B128_SPLIT>
struct gp100_mmq_a_loader;

// MXFP4: 17-byte blocks (E8M0 scale + 16 packed E2M1 nibble bytes).
// Keeps the exact 0028 IEEE-754 E2M1 -> FP16 bit-shift unpack (2x LOP3.0xF8, exact FP16 scale for e in [99, 128]).
template <bool B128_SPLIT>
struct gp100_mmq_a_loader<GGML_TYPE_MXFP4, B128_SPLIT> {
    static constexpr int BS = sizeof(block_mxfp4); // 17
    static constexpr int W  = B128_SPLIT ? 2 : 4;

    struct State {
        uint8_t  e;
        uint32_t q[W];
    };

    static __device__ __forceinline__ void prefetch_block(
            const char * a_row_base, const bool a_valid, const int kb, const int a_half, State & out) {
        if (a_valid) {
            const uint8_t * bb = (const uint8_t *) (a_row_base + (int64_t) kb * BS);
            out.e = __ldg(bb);
            gp100_mmq_load_u32_unaligned<W>(bb + 1 + (B128_SPLIT ? a_half * 8 : 0), out.q);
        } else {
            out.e = 0;
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                out.q[wi] = 0u;
            }
        }
    }

    // Stage 1 (high nibbles) is already in cur; overlap next block (kb + 1) load with mma_stage(0),
    // matching 0028's exact MXFP4 schedule (REG:80, STACK:0 on b128).
    static __device__ __forceinline__ void prefetch_stage1(
            const char * a_row_base, const bool a_valid, const int kb, const int nb, const int a_half,
            State & /*cur*/, State & nxt) {
        if (kb + 1 < nb) {
            prefetch_block(a_row_base, a_valid, kb + 1, a_half, nxt);
        }
    }

    static __device__ __forceinline__ void prefetch_next_stage0(
            const char * /*a_row_base*/, const bool /*a_valid*/, const int /*kb_next*/, const int /*a_half*/,
            State & /*nxt*/) {}

    template <int HI, int A_STRIDE>
    static __device__ __forceinline__ void store_stage(
            half (&A_sh)[2][16][A_STRIDE], const int st, const bool a_valid,
            const int a_row_local, const int a_half, const int lane, const State & cur) {
        const uint32_t c_80 = 0x80808080u;
        const uint32_t c_0e = 0x0E0E0E0Eu;
        uint32_t hb[W];
#pragma unroll
        for (int wi = 0; wi < W; wi++) {
            const uint32_t q = cur.q[wi];
            if constexpr (HI) {
                hb[wi] = gp100_mmq_lop3_or_and((q >> 3) & c_0e, q,      c_80);
            } else {
                hb[wi] = gp100_mmq_lop3_or_and((q << 1) & c_0e, q << 4, c_80);
            }
        }
        uint32_t p0[W];
        uint32_t p1[W];
#pragma unroll
        for (int wi = 0; wi < W; wi++) {
            p0[wi] = 0u;
            p1[wi] = 0u;
        }
        if (a_valid) {
            const uint8_t e = cur.e;
            if (e >= 99 && e <= 128) {
                const uint16_t d16 = (uint16_t) ((e - 98) << 10);
                const uint32_t d32 = (uint32_t) d16 | ((uint32_t) d16 << 16);
                const half2 d_h2   = *(const half2 *) &d32;
#pragma unroll
                for (int wi = 0; wi < W; wi++) {
                    const uint32_t h01 = __byte_perm(hb[wi], 0u, 0x1404);
                    const uint32_t h23 = __byte_perm(hb[wi], 0u, 0x3424);
                    const half2 r01    = __hmul2(d_h2, *(const half2 *) &h01);
                    const half2 r23    = __hmul2(d_h2, *(const half2 *) &h23);
                    p0[wi] = *(const uint32_t *) &r01;
                    p1[wi] = *(const uint32_t *) &r23;
                }
            } else {
                const float d_f32 = ggml_cuda_e8m0_to_fp32(e) * 16384.0f;
#pragma unroll
                for (int wi = 0; wi < W; wi++) {
                    const uint32_t h01 = __byte_perm(hb[wi], 0u, 0x1404);
                    const uint32_t h23 = __byte_perm(hb[wi], 0u, 0x3424);
                    const float2 f01   = __half22float2(*(const half2 *) &h01);
                    const float2 f23   = __half22float2(*(const half2 *) &h23);
                    const half2 r01    = __floats2half2_rn(d_f32 * f01.x, d_f32 * f01.y);
                    const half2 r23    = __floats2half2_rn(d_f32 * f23.x, d_f32 * f23.y);
                    p0[wi] = *(const uint32_t *) &r01;
                    p1[wi] = *(const uint32_t *) &r23;
                }
            }
        }
        gp100_mmq_store_a_sh_pairs<W>(A_sh, st, B128_SPLIT ? a_half * 8 : 0, a_row_local & ~1, lane & 1, p0, p1);
    }
};

// Q8_0: 34-byte blocks (half d + 32 x int8_t qs).
// Stage 0 loads d + qs[0..15] (or 8-byte half for B128); stage 1 streams qs[16..31] in-place into cur.q
// while reusing cur.d, keeping peak register pressure to W+1 regs and overlapping every half-block load with MMA.
// Unpacks int8 via exact 0x6400 FP16 bias trick: (1024 + (q ^ 0x80) - 1152) * d == q * d.
template <bool B128_SPLIT>
struct gp100_mmq_a_loader<GGML_TYPE_Q8_0, B128_SPLIT> {
    static constexpr int BS = sizeof(block_q8_0); // 34
    static constexpr int W  = B128_SPLIT ? 2 : 4;

    struct State {
        half     d;
        uint32_t q[W];
    };

    static __device__ __forceinline__ void prefetch_block(
            const char * a_row_base, const bool a_valid, const int kb, const int a_half, State & out) {
        if (a_valid) {
            const uint8_t * bb = (const uint8_t *) (a_row_base + (int64_t) kb * BS);
            out.d = __ldg((const half *) bb);
            gp100_mmq_load_u32_unaligned<W>(bb + 2 + (B128_SPLIT ? a_half * 8 : 0), out.q);
        } else {
            out.d = __float2half(0.0f);
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                out.q[wi] = 0u;
            }
        }
    }

    // cur.q (qs[0..15]) was already stored to A_sh[0]; overwrite cur.q in-place with qs[16..31] while keeping cur.d.
    static __device__ __forceinline__ void prefetch_stage1(
            const char * a_row_base, const bool a_valid, const int kb, const int /*nb*/, const int a_half,
            State & cur, State & /*nxt*/) {
        if (a_valid) {
            const uint8_t * bb = (const uint8_t *) (a_row_base + (int64_t) kb * BS);
            gp100_mmq_load_u32_unaligned<W>(bb + 18 + (B128_SPLIT ? a_half * 8 : 0), cur.q);
        } else {
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                cur.q[wi] = 0u;
            }
        }
    }

    // Overlap next block's d + qs[0..15] load with mma_stage(1).
    static __device__ __forceinline__ void prefetch_next_stage0(
            const char * a_row_base, const bool a_valid, const int kb_next, const int a_half, State & nxt) {
        prefetch_block(a_row_base, a_valid, kb_next, a_half, nxt);
    }

    template <int HI, int A_STRIDE>
    static __device__ __forceinline__ void store_stage(
            half (&A_sh)[2][16][A_STRIDE], const int st, const bool a_valid,
            const int a_row_local, const int a_half, const int lane, const State & cur) {
        uint32_t p0[W];
        uint32_t p1[W];
        if (a_valid) {
            const half2    dh      = __half2half2(cur.d);
            const uint32_t k1152_u = 0x64806480u; // half2(1152.0f, 1152.0f)
            const half2    k1152   = *(const half2 *) &k1152_u;
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                const uint32_t qx  = cur.q[wi] ^ 0x80808080u;
                const uint32_t h01 = __byte_perm(qx, 0x6400u, 0x5150);
                const uint32_t h23 = __byte_perm(qx, 0x6400u, 0x5352);
                const half2 r01    = __hmul2(__hsub2(*(const half2 *) &h01, k1152), dh);
                const half2 r23    = __hmul2(__hsub2(*(const half2 *) &h23, k1152), dh);
                p0[wi] = *(const uint32_t *) &r01;
                p1[wi] = *(const uint32_t *) &r23;
            }
        } else {
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                p0[wi] = 0u;
                p1[wi] = 0u;
            }
        }
        gp100_mmq_store_a_sh_pairs<W>(A_sh, st, B128_SPLIT ? a_half * 8 : 0, a_row_local & ~1, lane & 1, p0, p1);
    }
};

// Q4_0: 18-byte blocks (half d + 16 packed nibble bytes, low = k 0..15, high = k 16..31, value = (n - 8) * d).
// Unpacks nibbles via exact 0x6400 FP16 bias trick: (1024 + n - 1032) * d == (n - 8) * d.
template <bool B128_SPLIT>
struct gp100_mmq_a_loader<GGML_TYPE_Q4_0, B128_SPLIT> {
    static constexpr int BS = sizeof(block_q4_0); // 18
    static constexpr int W  = B128_SPLIT ? 2 : 4;

    struct State {
        half     d;
        uint32_t q[W];
    };

    static __device__ __forceinline__ void prefetch_block(
            const char * a_row_base, const bool a_valid, const int kb, const int a_half, State & out) {
        if (a_valid) {
            const uint8_t * bb = (const uint8_t *) (a_row_base + (int64_t) kb * BS);
            out.d = __ldg((const half *) bb);
            gp100_mmq_load_u32_unaligned<W>(bb + 2 + (B128_SPLIT ? a_half * 8 : 0), out.q);
        } else {
            out.d = __float2half(0.0f);
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                out.q[wi] = 0u;
            }
        }
    }

    // Stage 1 (high nibbles) is already in cur; defer kb + 1 prefetch to prefetch_next_stage0
    // (overlapped with mma_stage(1) after cur is dead) so cur and nxt are never simultaneously live.
    static __device__ __forceinline__ void prefetch_stage1(
            const char * /*a_row_base*/, const bool /*a_valid*/, const int /*kb*/, const int /*nb*/, const int /*a_half*/,
            State & /*cur*/, State & /*nxt*/) {}

    static __device__ __forceinline__ void prefetch_next_stage0(
            const char * a_row_base, const bool a_valid, const int kb_next, const int a_half, State & nxt) {
        prefetch_block(a_row_base, a_valid, kb_next, a_half, nxt);
    }

    template <int HI, int A_STRIDE>
    static __device__ __forceinline__ void store_stage(
            half (&A_sh)[2][16][A_STRIDE], const int st, const bool a_valid,
            const int a_row_local, const int a_half, const int lane, const State & cur) {
        uint32_t p0[W];
        uint32_t p1[W];
        if (a_valid) {
            const half2    dh      = __half2half2(cur.d);
            const uint32_t k1032_u = 0x64086408u; // half2(1032.0f, 1032.0f)
            const half2    k1032   = *(const half2 *) &k1032_u;
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                const uint32_t nb  = HI ? ((cur.q[wi] >> 4) & 0x0F0F0F0Fu) : (cur.q[wi] & 0x0F0F0F0Fu);
                const uint32_t h01 = __byte_perm(nb, 0x6400u, 0x5150);
                const uint32_t h23 = __byte_perm(nb, 0x6400u, 0x5352);
                const half2 r01    = __hmul2(__hsub2(*(const half2 *) &h01, k1032), dh);
                const half2 r23    = __hmul2(__hsub2(*(const half2 *) &h23, k1032), dh);
                p0[wi] = *(const uint32_t *) &r01;
                p1[wi] = *(const uint32_t *) &r23;
            }
        } else {
#pragma unroll
            for (int wi = 0; wi < W; wi++) {
                p0[wi] = 0u;
                p1[wi] = 0u;
            }
        }
        gp100_mmq_store_a_sh_pairs<W>(A_sh, st, B128_SPLIT ? a_half * 8 : 0, a_row_local & ~1, lane & 1, p0, p1);
    }
};

// Large-batch (BN=128, 256 threads = 8 warps, 3 blocks/SM) GP100 HFMA2 GEMM reading contiguous B_packed.
// Warps 0..3 load/decode the first 8 weights per stage (k=0..7, 16..23) and warps 4..7 load/decode the
// second 8 weights per stage (k=8..15, 24..31), halving per-thread A loads/registers with zero STS.32
// bank conflicts and true stage-0/stage-1 double-buffering.
template <ggml_type type, int GLU_OP>
static __global__ void __launch_bounds__(256, 3) gp100_mmq_b128(
        const char * __restrict__ vW, const char * __restrict__ vG,
        const half * __restrict__ B_packed, const float * __restrict__ B_scale,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const gp100_b128_tile_desc * __restrict__ work128, const int32_t * __restrict__ counts,
        const float * __restrict__ x_bias_base, const float * __restrict__ gate_bias_base,
        float * __restrict__ dst,
        const int nrows, const int K, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int n_expert_used, const int64_t stride_exp_dst, const int64_t stride_tok_dst,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp,
        const float glu_alpha, const float glu_limit) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    using Loader = gp100_mmq_a_loader<type, true>;
    constexpr bool GLU      = (GLU_OP >= 0);
    constexpr int  BM       = 128;
    constexpr int  BN       = 128;
    constexpr int  BK       = 32;
    constexpr int  BK_SH    = 16;
    constexpr int  TM       = 8;
    constexpr int  TN       = 8;
    constexpr int  A_STRIDE = 160; // 10,240 B (zero STS.32 bank conflicts)
    constexpr int  B_STRIDE = 128; //  8,192 B -> 18,432 B total (<= 21,845 B -> 3 blocks/SM)

    const int work_idx = blockIdx.y;
    if (work_idx >= counts[0]) {
        return;
    }
    const gp100_b128_tile_desc desc = work128[work_idx];
    const int expert   = desc.expert;
    const int n0       = desc.n0;
    const int col_low  = expert_bounds[expert];
    const int col_diff = expert_bounds[expert + 1] - col_low;

    __shared__ half A_sh[2][BK_SH][A_STRIDE];
    __shared__ half B_sh[2][BK_SH][B_STRIDE];

    const int tid         = threadIdx.x; // 0..255
    const int lane        = tid & 31;
    const int tx          = tid & 15;    // 0..15 along M (when GLU: 0..7 = up, 8..15 = gate)
    const int ty          = tid >> 4;    // 0..15 along N (16 * 8 = 128 cols)
    const int a_row_local = tid & 127;   // 0..127
    const int a_half      = tid >> 7;    // 0 (k 0..7 / 16..23) or 1 (k 8..15 / 24..31)
    const int m0          = blockIdx.x * (GLU ? 64 : BM);
    const int gm_a        = GLU ? (m0 + (a_row_local & 63)) : (m0 + a_row_local);
    const bool a_valid    = gm_a < nrows;
    const char * mat_base   = (GLU && (a_row_local >= 64)) ? vG : vW;
    const char * expert_mat = mat_base + (int64_t) expert * stride_exp_bytes;
    const char * a_row_base = a_valid ? (expert_mat + (int64_t) gm_a * stride_row_bytes) : nullptr;
    const int nb = K / BK;

    const int bk_r = tid >> 4;       // 0..15
    const int bc_8 = (tid & 15) * 8; // 0, 8, ..., 120
    const half * b_base = B_packed + ((int64_t) desc.tile_idx * K + bk_r) * BN + bc_8;

    half2 acc[4][8];
#pragma unroll
    for (int im = 0; im < 4; im++) {
#pragma unroll
        for (int in = 0; in < 8; in++) {
            acc[im][in] = __float2half2_rn(0.0f);
        }
    }

    auto mma_stage = [&](const int st) {
#pragma unroll
        for (int k = 0; k < BK_SH; k++) {
            const uint4 a_u4 = *(const uint4 *) &A_sh[st][k][tx * TM];
            const half2 * a2 = (const half2 *) &a_u4;
            const uint4 b_u4 = *(const uint4 *) &B_sh[st][k][ty * 8];
            const half * b1  = (const half *) &b_u4;
            const half2 b2[8] = {
                __half2half2(b1[0]), __half2half2(b1[1]),
                __half2half2(b1[2]), __half2half2(b1[3]),
                __half2half2(b1[4]), __half2half2(b1[5]),
                __half2half2(b1[6]), __half2half2(b1[7])
            };
#pragma unroll
            for (int im = 0; im < 4; im++) {
#pragma unroll
                for (int in = 0; in < 8; in++) {
                    acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                }
            }
        }
    };

    typename Loader::State a_cur;
    Loader::prefetch_block(a_row_base, a_valid, 0, a_half, a_cur);
    uint4 b_pref = __ldg((const uint4 *) b_base);
    Loader::template store_stage<0>(A_sh, 0, a_valid, a_row_local, a_half, lane, a_cur);
    *(uint4 *) &B_sh[0][bk_r][bc_8] = b_pref;
    __syncthreads();

    for (int kb = 0; kb < nb; kb++) {
        b_pref = __ldg((const uint4 *) (b_base + (int64_t) (kb * BK + BK_SH) * BN));
        typename Loader::State a_nxt{};
        Loader::prefetch_stage1(a_row_base, a_valid, kb, nb, a_half, a_cur, a_nxt);

        mma_stage(0);

        Loader::template store_stage<1>(A_sh, 1, a_valid, a_row_local, a_half, lane, a_cur);
        *(uint4 *) &B_sh[1][bk_r][bc_8] = b_pref;
        __syncthreads();

        if (kb + 1 < nb) {
            b_pref = __ldg((const uint4 *) (b_base + (int64_t) ((kb + 1) * BK) * BN));
            Loader::prefetch_next_stage0(a_row_base, a_valid, kb + 1, a_half, a_nxt);
        }

        mma_stage(1);

        if (kb + 1 < nb) {
            a_cur = a_nxt;
            Loader::template store_stage<0>(A_sh, 0, a_valid, a_row_local, a_half, lane, a_cur);
            *(uint4 *) &B_sh[0][bk_r][bc_8] = b_pref;
            __syncthreads();
        }
    }

    const float * xb_exp = x_bias_base ? (x_bias_base + (int64_t) expert * stride_bias_exp) : nullptr;
    const float * gb_exp = (GLU && gate_bias_base) ? (gate_bias_base + (int64_t) expert * stride_gbias_exp) : nullptr;

#pragma unroll
    for (int in = 0; in < TN; in++) {
        const int cn      = n0 + ty * TN + in;
        const bool c_ok   = cn < col_diff;
        const int col_idx = col_low + cn;
        const float inv_s = c_ok ? B_scale[col_idx] : 0.0f;
        float * dst_col   = nullptr;
        if (c_ok) {
            const int id_d     = ids_dst[col_idx];
            const int tok      = id_d / n_expert_used;
            const int exp_slot = id_d % n_expert_used;
            dst_col = dst + (int64_t) tok * stride_tok_dst + (int64_t) exp_slot * stride_exp_dst;
        }
#pragma unroll
        for (int im = 0; im < 4; im++) {
            const float2 f2 = __half22float2(acc[im][in]);
            float v0 = f2.x * inv_s;
            float v1 = f2.y * inv_s;
            if constexpr (GLU) {
                const float g0 = __shfl_xor_sync(0xFFFFFFFF, v0, 8);
                const float g1 = __shfl_xor_sync(0xFFFFFFFF, v1, 8);
                if (c_ok && tx < 8) {
                    const int gm0 = m0 + tx * TM + 2 * im;
                    if (gm0 < nrows) {
                        const float up0 = xb_exp ? (v0 + __ldg(xb_exp + gm0)) : v0;
                        const float gt0 = gb_exp ? (g0 + __ldg(gb_exp + gm0)) : g0;
                        dst_col[gm0] = gp100_mmq_apply_glu<GLU_OP>(up0, gt0, glu_alpha, glu_limit);
                    }
                    if (gm0 + 1 < nrows) {
                        const float up1 = xb_exp ? (v1 + __ldg(xb_exp + gm0 + 1)) : v1;
                        const float gt1 = gb_exp ? (g1 + __ldg(gb_exp + gm0 + 1)) : g1;
                        dst_col[gm0 + 1] = gp100_mmq_apply_glu<GLU_OP>(up1, gt1, glu_alpha, glu_limit);
                    }
                }
            } else if (c_ok) {
                const int gm0 = m0 + tx * TM + 2 * im;
                if (gm0 < nrows) {
                    dst_col[gm0] = xb_exp ? (v0 + __ldg(xb_exp + gm0)) : v0;
                }
                if (gm0 + 1 < nrows) {
                    dst_col[gm0 + 1] = xb_exp ? (v1 + __ldg(xb_exp + gm0 + 1)) : v1;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, B_packed, B_scale, ids_dst, expert_bounds, work128, counts, x_bias_base, gate_bias_base, dst, nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Tail kernel (BN=64 for 33..64 cols, BN=32 for 1..32 cols) reading directly from B_packed (stride 128).
template <ggml_type type, int BN, int GLU_OP>
static __global__ void __launch_bounds__(128, (BN == 32 || GLU_OP < 0) ? 5 : 4) gp100_mmq_b128_tail(
        const char * __restrict__ vW, const char * __restrict__ vG,
        const half * __restrict__ B_packed, const float * __restrict__ B_scale,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const gp100_b128_tile_desc * __restrict__ work_tail, const int32_t * __restrict__ counts,
        const float * __restrict__ x_bias_base, const float * __restrict__ gate_bias_base,
        float * __restrict__ dst,
        const int nrows, const int K, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int n_expert_used, const int64_t stride_exp_dst, const int64_t stride_tok_dst,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp,
        const float glu_alpha, const float glu_limit) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    using Loader = gp100_mmq_a_loader<type, false>;
    constexpr bool GLU       = (GLU_OP >= 0);
    constexpr int  COUNT_IDX = (BN == 64) ? 1 : 2;
    constexpr int  BM        = 128;
    constexpr int  BK        = 32;
    constexpr int  BK_SH     = 16;
    constexpr int  TM        = 8;
    constexpr int  TN        = BN / 8; // 8 for BN=64, 4 for BN=32
    constexpr int  A_STRIDE  = (BN == 64 && !GLU) ? 136 : 160;
    constexpr int  B_STRIDE  = BN;     // 64 or 32 (coalesced STS.128, zero padding needed)

    const int work_idx = blockIdx.y;
    if (work_idx >= counts[COUNT_IDX]) {
        return;
    }
    const gp100_b128_tile_desc desc = work_tail[work_idx];
    const int expert   = desc.expert;
    const int n0       = desc.n0;
    const int col_low  = expert_bounds[expert];
    const int col_diff = expert_bounds[expert + 1] - col_low;

    __shared__ half A_sh[2][BK_SH][A_STRIDE];
    __shared__ half B_sh[2][BK_SH][B_STRIDE];

    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int m0       = blockIdx.x * (GLU ? 64 : BM);
    const int gm_a     = GLU ? (m0 + (tid & 63)) : (m0 + tid);
    const bool a_valid = gm_a < nrows;
    const char * mat_base   = (GLU && (tid >= 64)) ? vG : vW;
    const char * expert_mat = mat_base + (int64_t) expert * stride_exp_bytes;
    const char * a_row_base = a_valid ? (expert_mat + (int64_t) gm_a * stride_row_bytes) : nullptr;
    const int nb = K / BK;

    const bool b_active = (BN == 64) ? true : (tid < 64);
    const int  bk_r     = (BN == 64) ? (tid >> 3)        : (tid >> 2);      // 0..15
    const int  bc_8     = (BN == 64) ? ((tid & 7) * 8)   : ((tid & 3) * 8); // 0..56 or 0..24
    const half * b_base = b_active ? (B_packed + ((int64_t) desc.tile_idx * K + bk_r) * 128 + desc.col_off + bc_8) : nullptr;

    half2 acc[TM / 2][TN];
#pragma unroll
    for (int im = 0; im < TM / 2; im++) {
#pragma unroll
        for (int in = 0; in < TN; in++) {
            acc[im][in] = __float2half2_rn(0.0f);
        }
    }

    auto mma_stage = [&](const int st) {
#pragma unroll
        for (int k = 0; k < BK_SH; k++) {
            const uint4 a_u4 = *(const uint4 *) &A_sh[st][k][tx * TM];
            const half2 * a2 = (const half2 *) &a_u4;
            if constexpr (TN == 8) {
                const uint4 b_u4 = *(const uint4 *) &B_sh[st][k][ty * 8];
                const half * b1  = (const half *) &b_u4;
                const half2 b2[8] = {
                    __half2half2(b1[0]), __half2half2(b1[1]),
                    __half2half2(b1[2]), __half2half2(b1[3]),
                    __half2half2(b1[4]), __half2half2(b1[5]),
                    __half2half2(b1[6]), __half2half2(b1[7])
                };
#pragma unroll
                for (int im = 0; im < 4; im++) {
#pragma unroll
                    for (int in = 0; in < 8; in++) {
                        acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                    }
                }
            } else {
                const uint2 b_u2 = *(const uint2 *) &B_sh[st][k][ty * 4];
                const half * b1  = (const half *) &b_u2;
                const half2 b2[4] = {
                    __half2half2(b1[0]), __half2half2(b1[1]),
                    __half2half2(b1[2]), __half2half2(b1[3])
                };
#pragma unroll
                for (int im = 0; im < 4; im++) {
#pragma unroll
                    for (int in = 0; in < 4; in++) {
                        acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                    }
                }
            }
        }
    };

    typename Loader::State a_cur;
    Loader::prefetch_block(a_row_base, a_valid, 0, 0, a_cur);
    uint4 b_pref = b_active ? __ldg((const uint4 *) b_base) : make_uint4(0, 0, 0, 0);
    Loader::template store_stage<0>(A_sh, 0, a_valid, tid, 0, lane, a_cur);
    if (b_active) {
        *(uint4 *) &B_sh[0][bk_r][bc_8] = b_pref;
    }
    __syncthreads();

    for (int kb = 0; kb < nb; kb++) {
        b_pref = b_active ? __ldg((const uint4 *) (b_base + (int64_t) (kb * BK + BK_SH) * 128)) : make_uint4(0, 0, 0, 0);
        typename Loader::State a_nxt{};
        Loader::prefetch_stage1(a_row_base, a_valid, kb, nb, 0, a_cur, a_nxt);

        mma_stage(0);

        Loader::template store_stage<1>(A_sh, 1, a_valid, tid, 0, lane, a_cur);
        if (b_active) {
            *(uint4 *) &B_sh[1][bk_r][bc_8] = b_pref;
        }
        __syncthreads();

        if (kb + 1 < nb) {
            b_pref = b_active ? __ldg((const uint4 *) (b_base + (int64_t) ((kb + 1) * BK) * 128)) : make_uint4(0, 0, 0, 0);
            Loader::prefetch_next_stage0(a_row_base, a_valid, kb + 1, 0, a_nxt);
        }

        mma_stage(1);

        if (kb + 1 < nb) {
            a_cur = a_nxt;
            Loader::template store_stage<0>(A_sh, 0, a_valid, tid, 0, lane, a_cur);
            if (b_active) {
                *(uint4 *) &B_sh[0][bk_r][bc_8] = b_pref;
            }
            __syncthreads();
        }
    }

    const float * xb_exp = x_bias_base ? (x_bias_base + (int64_t) expert * stride_bias_exp) : nullptr;
    const float * gb_exp = (GLU && gate_bias_base) ? (gate_bias_base + (int64_t) expert * stride_gbias_exp) : nullptr;

#pragma unroll
    for (int in = 0; in < TN; in++) {
        const int cn      = n0 + ty * TN + in;
        const bool c_ok   = cn < col_diff;
        const int col_idx = col_low + cn;
        const float inv_s = c_ok ? B_scale[col_idx] : 0.0f;
        float * dst_col   = nullptr;
        if (c_ok) {
            const int id_d     = ids_dst[col_idx];
            const int tok      = id_d / n_expert_used;
            const int exp_slot = id_d % n_expert_used;
            dst_col = dst + (int64_t) tok * stride_tok_dst + (int64_t) exp_slot * stride_exp_dst;
        }
#pragma unroll
        for (int im = 0; im < TM / 2; im++) {
            const float2 f2 = __half22float2(acc[im][in]);
            float v0 = f2.x * inv_s;
            float v1 = f2.y * inv_s;
            if constexpr (GLU) {
                const float g0 = __shfl_xor_sync(0xFFFFFFFF, v0, 8);
                const float g1 = __shfl_xor_sync(0xFFFFFFFF, v1, 8);
                if (c_ok && tx < 8) {
                    const int gm0 = m0 + tx * TM + 2 * im;
                    if (gm0 < nrows) {
                        const float up0 = xb_exp ? (v0 + __ldg(xb_exp + gm0)) : v0;
                        const float gt0 = gb_exp ? (g0 + __ldg(gb_exp + gm0)) : g0;
                        dst_col[gm0] = gp100_mmq_apply_glu<GLU_OP>(up0, gt0, glu_alpha, glu_limit);
                    }
                    if (gm0 + 1 < nrows) {
                        const float up1 = xb_exp ? (v1 + __ldg(xb_exp + gm0 + 1)) : v1;
                        const float gt1 = gb_exp ? (g1 + __ldg(gb_exp + gm0 + 1)) : g1;
                        dst_col[gm0 + 1] = gp100_mmq_apply_glu<GLU_OP>(up1, gt1, glu_alpha, glu_limit);
                    }
                }
            } else if (c_ok) {
                const int gm0 = m0 + tx * TM + 2 * im;
                if (gm0 < nrows) {
                    dst_col[gm0] = xb_exp ? (v0 + __ldg(xb_exp + gm0)) : v0;
                }
                if (gm0 + 1 < nrows) {
                    dst_col[gm0 + 1] = xb_exp ? (v1 + __ldg(xb_exp + gm0 + 1)) : v1;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, B_packed, B_scale, ids_dst, expert_bounds, work_tail, counts, x_bias_base, gate_bias_base, dst, nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Small/medium-batch (avg_toks_exp <= 64) GP100 HFMA2 GEMM reading row-major B_f16 (zero pack overhead),
// with pluggable A-tile loader, specialized GLU_OP epilogue, and 5 blk/SM non-GLU BN=64.
template <ggml_type type, int BN, bool TAIL_ONLY = false, int GLU_OP = -1>
static __global__ void __launch_bounds__(128, (BN == 64 && GLU_OP < 0) ? 5 : 4) gp100_mmq_id(
        const char * __restrict__ vW, const char * __restrict__ vG,
        const half * __restrict__ B_f16, const float * __restrict__ B_scale,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds,
        const float * __restrict__ x_bias_base, const float * __restrict__ gate_bias_base,
        float * __restrict__ dst,
        const int nrows, const int K, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int n_expert_used, const int64_t stride_exp_dst, const int64_t stride_tok_dst,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp,
        const float glu_alpha, const float glu_limit) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    using Loader = gp100_mmq_a_loader<type, false>;
    constexpr bool GLU      = (GLU_OP >= 0);
    constexpr int  BM       = 128;
    constexpr int  BK       = 32;
    constexpr int  BK_SH    = 16;
    constexpr int  TM       = 8;
    constexpr int  TN       = BN / 8;  // 8 for BN=64, 4 for BN=32
    constexpr bool FIT_5BLK = (BN == 64 && !GLU);
    constexpr int  A_STRIDE = FIT_5BLK ? 136 : (BM + 32); // 12.8 KB (5 blk/SM) vs 16.0 KB (4 blk/SM)
    constexpr int  B_STRIDE = FIT_5BLK ? 64  : (BN + 32);

    const int expert   = blockIdx.z;
    const int col_low  = expert_bounds[expert];
    const int col_high = expert_bounds[expert + 1];
    const int col_diff = col_high - col_low;
    int n0;
    if constexpr (TAIL_ONLY) {
        // Handle only the 1..32-token tail after the last full 64-token chunk
        n0 = col_diff & ~63;
        const int rem = col_diff - n0;
        if (rem <= 0 || rem > 32) {
            return;
        }
    } else {
        n0 = blockIdx.y * BN;
        if constexpr (BN == 64) {
            // Defer 1..32-token tail chunks to the faster BN=32 tail kernel
            if (col_diff - n0 <= 32) {
                return;
            }
        } else {
            if (n0 >= col_diff) {
                return;
            }
        }
    }

    __shared__ half A_sh[2][BK_SH][A_STRIDE];
    __shared__ half B_sh[2][BK_SH][B_STRIDE];

    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int tx   = tid & 15; // 0..15 along M (when GLU: 0..7 = up, 8..15 = gate)
    const int ty   = tid >> 4; // 0..7  along N
    const int m0       = blockIdx.x * (GLU ? 64 : BM);
    const int gm_a     = GLU ? (m0 + (tid & 63)) : (m0 + tid);
    const bool a_valid = gm_a < nrows;
    const char * mat_base   = (GLU && (tid >= 64)) ? vG : vW;
    const char * expert_mat = mat_base + (int64_t) expert * stride_exp_bytes;
    const char * a_row_base = a_valid ? (expert_mat + (int64_t) gm_a * stride_row_bytes) : nullptr;
    const int nb = K / BK;

    const int b_col_local = (BN == 64) ? ((tid & 31) + ((tid >> 6) * 32)) : (tid & 31);
    const int b_k_off     = (BN == 64) ? (((tid >> 5) & 1) * 8)           : ((tid >> 5) * 8);
    const bool b_active   = (BN == 64) ? true : (tid < 64);
    const bool b_valid    = b_active && ((n0 + b_col_local) < col_diff);
    const half * b_row_ptr = b_valid ? (B_f16 + (int64_t) (col_low + n0 + b_col_local) * K + b_k_off) : nullptr;

    half2 acc[TM / 2][TN];
#pragma unroll
    for (int im = 0; im < TM / 2; im++) {
#pragma unroll
        for (int in = 0; in < TN; in++) {
            acc[im][in] = __float2half2_rn(0.0f);
        }
    }

    auto store_b_half = [&](const int st, const uint4 v) {
        if (b_active) {
            const int col_pair = b_col_local & ~1;
            const int odd      = lane & 1;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t u    = words[j];
                const uint32_t peer = __shfl_xor_sync(0xFFFFFFFF, u, 1);
                const uint32_t out  = odd ? __byte_perm(peer, u, 0x7632) : __byte_perm(u, peer, 0x5410);
                *(uint32_t *) &B_sh[st][b_k_off + j * 2 + odd][col_pair] = out;
            }
        }
    };

    auto mma_stage = [&](const int st) {
#pragma unroll
        for (int k = 0; k < BK_SH; k++) {
            const uint4 a_u4 = *(const uint4 *) &A_sh[st][k][tx * TM];
            const half2 * a2 = (const half2 *) &a_u4;
            if constexpr (TN == 8) {
                const uint4 b_u4 = *(const uint4 *) &B_sh[st][k][ty * 8];
                const half * b1  = (const half *) &b_u4;
                const half2 b2[8] = {
                    __half2half2(b1[0]), __half2half2(b1[1]),
                    __half2half2(b1[2]), __half2half2(b1[3]),
                    __half2half2(b1[4]), __half2half2(b1[5]),
                    __half2half2(b1[6]), __half2half2(b1[7])
                };
#pragma unroll
                for (int im = 0; im < 4; im++) {
#pragma unroll
                    for (int in = 0; in < 8; in++) {
                        acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                    }
                }
            } else {
                const uint2 b_u2 = *(const uint2 *) &B_sh[st][k][ty * 4];
                const half * b1  = (const half *) &b_u2;
                const half2 b2[4] = {
                    __half2half2(b1[0]), __half2half2(b1[1]),
                    __half2half2(b1[2]), __half2half2(b1[3])
                };
#pragma unroll
                for (int im = 0; im < 4; im++) {
#pragma unroll
                    for (int in = 0; in < 4; in++) {
                        acc[im][in] = __hfma2(a2[im], b2[in], acc[im][in]);
                    }
                }
            }
        }
    };

    typename Loader::State a_cur;
    Loader::prefetch_block(a_row_base, a_valid, 0, 0, a_cur);
    uint4 b_pref = b_valid ? __ldg((const uint4 *) b_row_ptr) : make_uint4(0, 0, 0, 0);
    Loader::template store_stage<0>(A_sh, 0, a_valid, tid, 0, lane, a_cur);
    store_b_half(0, b_pref);
    __syncthreads();

    for (int kb = 0; kb < nb; kb++) {
        b_pref = b_valid ? __ldg((const uint4 *) (b_row_ptr + kb * BK + BK_SH)) : make_uint4(0, 0, 0, 0);
        typename Loader::State a_nxt{};
        Loader::prefetch_stage1(a_row_base, a_valid, kb, nb, 0, a_cur, a_nxt);

        mma_stage(0);

        Loader::template store_stage<1>(A_sh, 1, a_valid, tid, 0, lane, a_cur);
        store_b_half(1, b_pref);
        __syncthreads();

        if (kb + 1 < nb) {
            b_pref = b_valid ? __ldg((const uint4 *) (b_row_ptr + (kb + 1) * BK)) : make_uint4(0, 0, 0, 0);
            Loader::prefetch_next_stage0(a_row_base, a_valid, kb + 1, 0, a_nxt);
        }

        mma_stage(1);

        if (kb + 1 < nb) {
            a_cur = a_nxt;
            Loader::template store_stage<0>(A_sh, 0, a_valid, tid, 0, lane, a_cur);
            store_b_half(0, b_pref);
            __syncthreads();
        }
    }

    const float * xb_exp = x_bias_base ? (x_bias_base + (int64_t) expert * stride_bias_exp) : nullptr;
    const float * gb_exp = (GLU && gate_bias_base) ? (gate_bias_base + (int64_t) expert * stride_gbias_exp) : nullptr;

#pragma unroll
    for (int in = 0; in < TN; in++) {
        const int cn      = n0 + ty * TN + in;
        const bool c_ok   = cn < col_diff;
        const int col_idx = col_low + cn;
        const float inv_s = c_ok ? B_scale[col_idx] : 0.0f;
        float * dst_col   = nullptr;
        if (c_ok) {
            const int id_d     = ids_dst[col_idx];
            const int tok      = id_d / n_expert_used;
            const int exp_slot = id_d % n_expert_used;
            dst_col = dst + (int64_t) tok * stride_tok_dst + (int64_t) exp_slot * stride_exp_dst;
        }
#pragma unroll
        for (int im = 0; im < TM / 2; im++) {
            const float2 f2 = __half22float2(acc[im][in]);
            float v0 = f2.x * inv_s;
            float v1 = f2.y * inv_s;
            if constexpr (GLU) {
                const float g0 = __shfl_xor_sync(0xFFFFFFFF, v0, 8);
                const float g1 = __shfl_xor_sync(0xFFFFFFFF, v1, 8);
                if (c_ok && tx < 8) {
                    const int gm0 = m0 + tx * TM + 2 * im;
                    if (gm0 < nrows) {
                        const float up0 = xb_exp ? (v0 + __ldg(xb_exp + gm0)) : v0;
                        const float gt0 = gb_exp ? (g0 + __ldg(gb_exp + gm0)) : g0;
                        dst_col[gm0] = gp100_mmq_apply_glu<GLU_OP>(up0, gt0, glu_alpha, glu_limit);
                    }
                    if (gm0 + 1 < nrows) {
                        const float up1 = xb_exp ? (v1 + __ldg(xb_exp + gm0 + 1)) : v1;
                        const float gt1 = gb_exp ? (g1 + __ldg(gb_exp + gm0 + 1)) : g1;
                        dst_col[gm0 + 1] = gp100_mmq_apply_glu<GLU_OP>(up1, gt1, glu_alpha, glu_limit);
                    }
                }
            } else if (c_ok) {
                const int gm0 = m0 + tx * TM + 2 * im;
                if (gm0 < nrows) {
                    dst_col[gm0] = xb_exp ? (v0 + __ldg(xb_exp + gm0)) : v0;
                }
                if (gm0 + 1 < nrows) {
                    dst_col[gm0 + 1] = xb_exp ? (v1 + __ldg(xb_exp + gm0 + 1)) : v1;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, B_f16, B_scale, ids_dst, expert_bounds, x_bias_base, gate_bias_base, dst, nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

static bool gp100_mmq_type_supported(const ggml_type type) {
    return type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0;
}

bool ggml_cuda_gp100_mmq_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1,
                                   const ggml_tensor * ids, const ggml_tensor * dst,
                                   const ggml_cuda_mm_fusion_args_host * fusion) {
    if (cc != GGML_CUDA_CC_PASCAL || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc)) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_GP100_MMQ_DISABLE") != nullptr ||
                                 getenv("GGML_CUDA_GP100_MMVQ_DISABLE") != nullptr;
    if (disabled || !ids || !gp100_mmq_type_supported(src0->type)) {
        return false;
    }
    const bool need_h16_align = (src0->type != GGML_TYPE_MXFP4);
    if (need_h16_align &&
        ((uintptr_t) src0->data % 2 != 0 || src0->nb[1] % 2 != 0 || src0->nb[2] % 2 != 0)) {
        return false;
    }
    if (fusion != nullptr) {
        if (fusion->x_scale || fusion->gate_scale) {
            return false;
        }
        if (fusion->gate) {
            if (fusion->gate->type != src0->type ||
                fusion->gate->ne[0] != src0->ne[0] || fusion->gate->ne[1] != src0->ne[1] ||
                fusion->gate->ne[2] != src0->ne[2] ||
                fusion->gate->nb[1] != src0->nb[1] || fusion->gate->nb[2] != src0->nb[2] ||
                (need_h16_align && (uintptr_t) fusion->gate->data % 2 != 0) ||
                (fusion->glu_op != GGML_GLU_OP_SWIGLU && fusion->glu_op != GGML_GLU_OP_GEGLU &&
                 fusion->glu_op != GGML_GLU_OP_SWIGLU_OAI)) {
                return false;
            }
        }
        if (fusion->x_bias && (fusion->x_bias->type != GGML_TYPE_F32 || fusion->x_bias->nb[0] != sizeof(float))) {
            return false;
        }
        if (fusion->gate_bias && (fusion->gate_bias->type != GGML_TYPE_F32 || fusion->gate_bias->nb[0] != sizeof(float))) {
            return false;
        }
    }
    static_assert(QK_MXFP4 == 32 && QK8_0 == 32 && QK4_0 == 32, "GP100 MMQ expects QK == 32");
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           src0->ne[3] == 1 && src1->ne[3] == 1 &&
           src0->nb[0] == ggml_type_size(src0->type) &&
           src0->ne[0] % 32 == 0 &&
           src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
           src1->nb[2] % src1->nb[1] == 0 && dst->nb[2] % dst->nb[1] == 0 &&
           (uintptr_t) src1->data % 16 == 0 && (src1->nb[1] % 16 == 0);
}

template <ggml_type type>
static void ggml_cuda_gp100_mmq_launch_b128(
        const char * src0_d, const char * gate_d, const half * B_packed, const float * B_scale,
        const int32_t * ids_dst, const int32_t * expert_bounds,
        const gp100_b128_tile_desc * work128, const gp100_b128_tile_desc * work64,
        const gp100_b128_tile_desc * work32, const int32_t * counts,
        const float * x_bias_d, const float * gate_bias_d, float * dst_d,
        const int nrows, const int K, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int n_experts, const int n_expert_used, const int64_t stride_exp_dst, const int64_t stride_tok_dst,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp,
        const int glu_op, const float glu_alpha, const float glu_limit,
        const int n_m_tiles, const int max_total_tiles, cudaStream_t stream) {
#define LAUNCH_MMQ_B128(GLU_OP_)                                                                                      \
    do {                                                                                                              \
        const dim3 grid128(n_m_tiles, max_total_tiles, 1);                                                            \
        gp100_mmq_b128<type, GLU_OP_><<<grid128, 256, 0, stream>>>(                                                   \
            src0_d, gate_d, B_packed, B_scale, ids_dst, expert_bounds,                                                \
            work128, counts, x_bias_d, gate_bias_d, dst_d,                                                            \
            nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst,              \
            stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);                                                 \
        const dim3 grid_tail(n_m_tiles, n_experts, 1);                                                                \
        gp100_mmq_b128_tail<type, 64, GLU_OP_><<<grid_tail, 128, 0, stream>>>(                                        \
            src0_d, gate_d, B_packed, B_scale, ids_dst, expert_bounds,                                                \
            work64, counts, x_bias_d, gate_bias_d, dst_d,                                                             \
            nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst,              \
            stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);                                                 \
        gp100_mmq_b128_tail<type, 32, GLU_OP_><<<grid_tail, 128, 0, stream>>>(                                        \
            src0_d, gate_d, B_packed, B_scale, ids_dst, expert_bounds,                                                \
            work32, counts, x_bias_d, gate_bias_d, dst_d,                                                             \
            nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst,              \
            stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);                                                 \
    } while (0)

    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:     LAUNCH_MMQ_B128(GGML_GLU_OP_SWIGLU);     break;
        case GGML_GLU_OP_GEGLU:      LAUNCH_MMQ_B128(GGML_GLU_OP_GEGLU);      break;
        case GGML_GLU_OP_SWIGLU_OAI: LAUNCH_MMQ_B128(GGML_GLU_OP_SWIGLU_OAI); break;
        default:                     LAUNCH_MMQ_B128(-1);                     break;
    }
#undef LAUNCH_MMQ_B128
}

template <ggml_type type>
static void ggml_cuda_gp100_mmq_launch_id(
        const char * src0_d, const char * gate_d, const half * B_f16, const float * B_scale,
        const int32_t * ids_dst, const int32_t * expert_bounds,
        const float * x_bias_d, const float * gate_bias_d, float * dst_d,
        const int nrows, const int K, const int64_t stride_row_bytes, const int64_t stride_exp_bytes,
        const int n_experts, const int n_tokens, const int n_expert_used,
        const int64_t stride_exp_dst, const int64_t stride_tok_dst,
        const int64_t stride_bias_exp, const int64_t stride_gbias_exp,
        const int glu_op, const float glu_alpha, const float glu_limit,
        const int n_m_tiles, const int64_t avg_toks_exp, cudaStream_t stream) {
#define LAUNCH_MMQ_ID(GLU_OP_)                                                                                        \
    do {                                                                                                              \
        if (avg_toks_exp > 32) {                                                                                      \
            const int max_n_tiles = (n_tokens + 63) / 64;                                                             \
            const dim3 grid64(n_m_tiles, max_n_tiles, n_experts);                                                     \
            gp100_mmq_id<type, 64, false, GLU_OP_><<<grid64, 128, 0, stream>>>(                                       \
                src0_d, gate_d, B_f16, B_scale, ids_dst, expert_bounds,                                               \
                x_bias_d, gate_bias_d, dst_d,                                                                         \
                nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst,          \
                stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);                                             \
            const dim3 grid32_tail(n_m_tiles, 1, n_experts);                                                          \
            gp100_mmq_id<type, 32, true, GLU_OP_><<<grid32_tail, 128, 0, stream>>>(                                   \
                src0_d, gate_d, B_f16, B_scale, ids_dst, expert_bounds,                                               \
                x_bias_d, gate_bias_d, dst_d,                                                                         \
                nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst,          \
                stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);                                             \
        } else {                                                                                                      \
            const int max_n_tiles = (n_tokens + 31) / 32;                                                             \
            const dim3 grid(n_m_tiles, max_n_tiles, n_experts);                                                       \
            gp100_mmq_id<type, 32, false, GLU_OP_><<<grid, 128, 0, stream>>>(                                         \
                src0_d, gate_d, B_f16, B_scale, ids_dst, expert_bounds,                                               \
                x_bias_d, gate_bias_d, dst_d,                                                                         \
                nrows, K, stride_row_bytes, stride_exp_bytes, n_expert_used, stride_exp_dst, stride_tok_dst,          \
                stride_bias_exp, stride_gbias_exp, glu_alpha, glu_limit);                                             \
        }                                                                                                             \
    } while (0)

    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:     LAUNCH_MMQ_ID(GGML_GLU_OP_SWIGLU);     break;
        case GGML_GLU_OP_GEGLU:      LAUNCH_MMQ_ID(GGML_GLU_OP_GEGLU);      break;
        case GGML_GLU_OP_SWIGLU_OAI: LAUNCH_MMQ_ID(GGML_GLU_OP_SWIGLU_OAI); break;
        default:                     LAUNCH_MMQ_ID(-1);                     break;
    }
#undef LAUNCH_MMQ_ID
}

void ggml_cuda_gp100_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                         const ggml_tensor * ids, ggml_tensor * dst,
                         const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const int64_t K             = src0->ne[0];
    const int64_t nrows         = src0->ne[1];
    const int64_t n_experts     = src0->ne[2];
    const int64_t n_tokens      = src1->ne[2];
    const int64_t nchannels_y   = src1->ne[1];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = n_tokens * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), n_experts + 1);

    const int si1  = ids->nb[1] / sizeof(int32_t);
    const int sis1 = src1->nb[2] / src1->nb[1];
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
        (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) nchannels_y, si1, sis1, /*write_inverse =*/ false, stream);

    ggml_cuda_pool_alloc<float> B_scale(ctx.pool(), ne_get_rows);
    const int64_t s11 = src1->nb[1] / sizeof(float);

    const char  * src0_d           = (const char *) src0->data;
    const char  * gate_d           = (fusion && fusion->gate) ? (const char *) fusion->gate->data : nullptr;
    const float * x_bias_d         = (fusion && fusion->x_bias) ? (const float *) fusion->x_bias->data : nullptr;
    const float * gate_bias_d      = (fusion && fusion->gate_bias) ? (const float *) fusion->gate_bias->data : nullptr;
    float       * dst_d            = (float *) dst->data;
    const int64_t stride_bias_exp  = x_bias_d ? (fusion->x_bias->nb[1] / sizeof(float)) : 0;
    const int64_t stride_gbias_exp = gate_bias_d ? (fusion->gate_bias->nb[1] / sizeof(float)) : 0;
    const int     glu_op           = (gate_d && fusion) ? (int) fusion->glu_op : -1;
    const float   glu_alpha        = (gate_d && glu_op == GGML_GLU_OP_SWIGLU_OAI) ? ggml_get_op_params_f32(dst, 2) : 1.702f;
    const float   glu_limit        = (gate_d && glu_op == GGML_GLU_OP_SWIGLU_OAI) ? ggml_get_op_params_f32(dst, 3) : 7.0f;
    const bool    has_glu          = gate_d != nullptr;

    const int64_t stride_exp_dst  = dst->nb[1] / sizeof(float);
    const int64_t stride_tok_dst  = dst->nb[2] / sizeof(float);
    const int     n_m_tiles       = (int) ((nrows + (has_glu ? 63 : 127)) / (has_glu ? 64 : 128));
    const int64_t avg_toks_exp    = (ne_get_rows + n_experts - 1) / n_experts;
    const int64_t max_total_tiles = (ne_get_rows / 128) + n_experts;
    const bool    use_b128        = (avg_toks_exp > 64) && (max_total_tiles <= 65535) && (n_experts <= 65535);

    if (use_b128) {
        const size_t meta_ints = 4 + (size_t) (2 * max_total_tiles + 2 * n_experts) * 4;
        ggml_cuda_pool_alloc<int32_t> meta_buf(ctx.pool(), meta_ints);
        int32_t * counts               = meta_buf.get();
        gp100_b128_tile_desc * all_t   = (gp100_b128_tile_desc *) (counts + 4);
        gp100_b128_tile_desc * work128 = all_t + max_total_tiles;
        gp100_b128_tile_desc * work64  = work128 + max_total_tiles;
        gp100_b128_tile_desc * work32  = work64 + n_experts;

        gp100_mmq_build_b128_tiles<<<1, 32, 0, stream>>>(
            expert_bounds.get(), all_t, work128, work64, work32, counts, (int) n_experts, /*rem_split =*/ 96);

        ggml_cuda_pool_alloc<half> B_packed(ctx.pool(), (size_t) max_total_tiles * (size_t) K * 128);
        const dim3 gPack(4, (int) max_total_tiles, 1);
        gp100_mmq_gather_pack128<<<gPack, 256, 0, stream>>>(
            (const float *) src1->data, ids_src1.get(), expert_bounds.get(), all_t, counts,
            B_packed.get(), B_scale.get(), (int) K, s11);

        switch (src0->type) {
            case GGML_TYPE_MXFP4:
                ggml_cuda_gp100_mmq_launch_b128<GGML_TYPE_MXFP4>(
                    src0_d, gate_d, B_packed.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),
                    work128, work64, work32, counts, x_bias_d, gate_bias_d, dst_d,
                    (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_experts, (int) n_expert_used,
                    stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp,
                    glu_op, glu_alpha, glu_limit, n_m_tiles, (int) max_total_tiles, stream);
                break;
            case GGML_TYPE_Q8_0:
                ggml_cuda_gp100_mmq_launch_b128<GGML_TYPE_Q8_0>(
                    src0_d, gate_d, B_packed.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),
                    work128, work64, work32, counts, x_bias_d, gate_bias_d, dst_d,
                    (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_experts, (int) n_expert_used,
                    stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp,
                    glu_op, glu_alpha, glu_limit, n_m_tiles, (int) max_total_tiles, stream);
                break;
            case GGML_TYPE_Q4_0:
                ggml_cuda_gp100_mmq_launch_b128<GGML_TYPE_Q4_0>(
                    src0_d, gate_d, B_packed.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),
                    work128, work64, work32, counts, x_bias_d, gate_bias_d, dst_d,
                    (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_experts, (int) n_expert_used,
                    stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp,
                    glu_op, glu_alpha, glu_limit, n_m_tiles, (int) max_total_tiles, stream);
                break;
            default:
                GGML_ABORT("unsupported type for ggml_cuda_gp100_mmq");
        }
        return;
    }

    ggml_cuda_pool_alloc<half> B_f16(ctx.pool(), ne_get_rows * K);
    gp100_mmq_gather_f16<<<(int) ne_get_rows, 256, 0, stream>>>(
        (const float *) src1->data, ids_src1.get(), B_f16.get(), B_scale.get(), (int) K, (int) ne_get_rows, s11);

    switch (src0->type) {
        case GGML_TYPE_MXFP4:
            ggml_cuda_gp100_mmq_launch_id<GGML_TYPE_MXFP4>(
                src0_d, gate_d, B_f16.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),
                x_bias_d, gate_bias_d, dst_d,
                (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_experts, (int) n_tokens, (int) n_expert_used,
                stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp,
                glu_op, glu_alpha, glu_limit, n_m_tiles, avg_toks_exp, stream);
            break;
        case GGML_TYPE_Q8_0:
            ggml_cuda_gp100_mmq_launch_id<GGML_TYPE_Q8_0>(
                src0_d, gate_d, B_f16.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),
                x_bias_d, gate_bias_d, dst_d,
                (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_experts, (int) n_tokens, (int) n_expert_used,
                stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp,
                glu_op, glu_alpha, glu_limit, n_m_tiles, avg_toks_exp, stream);
            break;
        case GGML_TYPE_Q4_0:
            ggml_cuda_gp100_mmq_launch_id<GGML_TYPE_Q4_0>(
                src0_d, gate_d, B_f16.get(), B_scale.get(), ids_dst.get(), expert_bounds.get(),
                x_bias_d, gate_bias_d, dst_d,
                (int) nrows, (int) K, src0->nb[1], src0->nb[2], (int) n_experts, (int) n_tokens, (int) n_expert_used,
                stride_exp_dst, stride_tok_dst, stride_bias_exp, stride_gbias_exp,
                glu_op, glu_alpha, glu_limit, n_m_tiles, avg_toks_exp, stream);
            break;
        default:
            GGML_ABORT("unsupported type for ggml_cuda_gp100_mmq");
    }
}
