// Warp-partitioned-N non-atomic split-K narrow decode (cherry-picked from upstream 9cc0b6e15, t4/t5/t6).
// Includes DecW3Global weight slice loader from upstream fitq_dec_rot.cuh (required dependency).
#pragma once

namespace tf_fitq {

// Warp-Partitioned-N global weight slice (4 warps x 32 rows, 0 SMEM staging, 0 __syncthreads in K-loop).
template <class Dec> struct DecW3Global;

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct DecW3Global<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    using Dec = FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>;
    static constexpr int NF = (F_BITS == 2) ? 4 : (F_BITS == 3) ? 6 : 8;
    uint32_t wc[5];
    uint32_t wf[NF];

    FQ_DEV void load(const uint4* __restrict__ p, int wr) {
        static_assert(KS_C == 8, "DecW3Global requires KS_C == 8");
        const uint4 c = ldg_b16(p + wr * 32);
        const uint32_t pw = __ldg(reinterpret_cast<const uint32_t*>(p + ((wr + 3) & 3) * 32) + 3);
        wc[0] = pw; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        constexpr int C_CH = Dec::W_C / 4;
        if constexpr (F_BITS == 4) {
            const uint4 f0 = ldg_stream16(p + (C_CH + 2 * wr) * 32);
            const uint4 f1 = ldg_stream16(p + (C_CH + 2 * wr + 1) * 32);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
            wf[4] = f1.x; wf[5] = f1.y; wf[6] = f1.z; wf[7] = f1.w;
        } else if constexpr (F_BITS == 3) {
            const int bch = C_CH + ((3 * wr) >> 1);
            const uint4 f0 = ldg_b16(p + bch * 32);
            const uint4 f1 = ldg_b16(p + (bch + 1) * 32);
            if ((wr & 1) == 0) {
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w; wf[4] = f1.x; wf[5] = f1.y;
            } else {
                wf[0] = f0.z; wf[1] = f0.w; wf[2] = f1.x; wf[3] = f1.y; wf[4] = f1.z; wf[5] = f1.w;
            }
        } else {
            const uint4 f0 = ldg_stream16(p + (C_CH + wr) * 32);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
        }
    }

    FQ_DEV void decode(int dj, int f, uint32_t (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(dj, f, i);
            const int k_off = (tl + 1) >> 2;
            const int r8 = (tl + 1) & 3;
            uint32_t x = (r8 == 0) ? wc[k_off] : __byte_perm(wc[k_off + 1], wc[k_off], r8 == 1 ? 0x6543 : r8 == 2 ? 0x5432 : 0x4321);
            if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
            const uint32_t A = x * fq10_k0(tl & 3);
            uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) c += (x * fq10_k1(tl & 3)) & 0x0F0F0F0Fu;
            uint32_t fv;
            if constexpr (F_BITS == 2) {
                const uint32_t wfv = wf[tl >> 2];
                const int sh = tl & 3;
                fv = (sh == 0) ? (wfv & 0x03030303u) : ((wfv >> (2 * sh)) & 0x03030303u);
            } else if constexpr (F_BITS == 3) {
                const int gg = tl >> 3, sh = tl & 7;
                const uint32_t u0 = wf[3 * gg], u1 = wf[3 * gg + 1], u2 = wf[3 * gg + 2];
                if (sh == 0) fv = u0 & 0x07070707u;
                else if (sh == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (sh == 2) fv = u1 & 0x07070707u;
                else if (sh == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (sh == 4) fv = u2 & 0x07070707u;
                else if (sh == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (sh == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wfv = wf[tl >> 1];
                fv = (tl & 1) ? ((wfv >> 4) & 0x0F0F0F0Fu) : (wfv & 0x0F0F0F0Fu);
            }
            if constexpr (SC == 1) a[i] = c + DELTA * fv;
            else a[i] = SC * c + DELTA * fv;
        }
    }
};


// Warp-Partitioned-N non-atomic st_cg4 split-K decode for t5/t6 (128t, MB=4, <=128 regs, 4/8 KiB SMEM, 0 spills).
template <class Dec, int NT>
FQ_DEV void narrow_wn_fq10_body(const SegTab& segs, int nseg, int rows) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + 8 * NT * RSTR);
    const int tid = int(threadIdx.x), wr = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nt = rows < 8 * NT ? rows : 8 * NT;
    constexpr int WCH = Dec::WORDS / 4;
    const int total = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    for (int u = int(blockIdx.x); u < total; u += int(gridDim.x)) {
        int si = 0;
        while (si + 1 < nseg && u >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int lu = u - seg.unit0, nks = seg.nks, blk = lu / nks, ks = lu - blk * nks;
        const int kt0 = (ks * seg.kt) / nks, kt1 = ((ks + 1) * seg.kt) / nks;
        const int8_t* xp[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int slot = 8 * n + g;
            xp[n] = slot < nt ? seg.xq + size_t(seg.tok_in ? seg.tok_in[slot] : slot) * seg.ldx + 16 * t : fq_zero_x + 16 * t;
        }
        int acc[2][NT][4];
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < NT; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * WCH * 32 + lane;
        DecW3Global<Dec> ws[2];
        uint4 bq[2][NT];
        auto load_t = [&](int kt, DecW3Global<Dec>& dst, uint4 (&bx)[NT]) {
            dst.load(wp + size_t(kt) * WCH * 32, wr);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int sl = 8 * n + g;
                bx[n] = (sl < nt) ? ldg_b16(xp[n] + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto comp_t = [&](const DecW3Global<Dec>& src, const uint4 (&bx)[NT]) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                uint32_t a0[4], a1[4];
                src.decode(0, f, a0);
                src.decode(1, f, a1);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    mma_u8(acc[0][n], a0, f ? bx[n].z : bx[n].x, f ? bx[n].w : bx[n].y);
                    mma_u8(acc[1][n], a1, f ? bx[n].z : bx[n].x, f ? bx[n].w : bx[n].y);
                }
            }
        };
        if (kt0 < kt1) {
            load_t(kt0, ws[0], bq[0]);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += 2) {
                if (kt + 1 < kt1) load_t(kt + 1, ws[1], bq[1]);
                comp_t(ws[0], bq[0]);
                if (kt + 1 < kt1) {
                    if (kt + 2 < kt1) load_t(kt + 2, ws[0], bq[0]);
                    comp_t(ws[1], bq[1]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = 8 * n + 2 * t + c;
                if (col < nt) {
                    *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * wr) ^ rsw(col))) =
                        make_int4(acc[0][n][c], acc[0][n][2 + c], acc[1][n][c], acc[1][n][2 + c]);
                }
            }
        __syncthreads();
        const int row0 = blk * 128 + 4 * lane;
        const size_t slot = size_t(TOKPAD) * seg.n128;
        if (nks == 1) {
            EpiIn ei;
            epi_in<4>(ei, seg, row0, wr, nt, lane, 0);
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int n = wr + i * 4;
                if (n >= nt) break;
                const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
                epi_a8_rows_sb(seg, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int n = wr + i * 4;
                if (n >= nt) break;
                const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
                st_cg4(seg.acc + ks * slot + size_t(n) * seg.n128 + row0, v);
            }
            __syncthreads();
            if (tid == 0) *flag = (arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1)) ? 1u : 0u;
            __syncthreads();
            if (*flag) {
                EpiIn ei;
                epi_in<4>(ei, seg, row0, wr, nt, lane, 0);
#pragma unroll
                for (int i = 0; i < 2 * NT; ++i) {
                    const int n = wr + i * 4;
                    if (n >= nt) break;
                    int* p0 = seg.acc + size_t(n) * seg.n128 + row0;
                    int4 v = ld_cg4(p0);
                    for (int k = 1; k < nks; ++k) {
                        const int4 r = ld_cg4(p0 + k * slot);
                        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
                    }
                    epi_a8_rows_sb(seg, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
                }
                if (tid == 0) seg.cnt[blk] = 0;
            }
        }
        if (u + int(gridDim.x) < total) __syncthreads();
    }
}


} // namespace tf_fitq
