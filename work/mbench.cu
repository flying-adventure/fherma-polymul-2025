// Microbenchmarks for design decisions (E1, E6 of docs/ideas.md).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
typedef uint32_t u32;
typedef uint64_t u64;

__device__ __forceinline__ u32 csub(u32 x, u32 m) { return min(x, x - m); }
// v1: mul.wide based Montgomery
__device__ __forceinline__ u32 mont_v1(u32 a, u32 w, u32 p, u32 pinv) {
    const u64 t = (u64)a * w;
    const u32 lo = (u32)t, hi = (u32)(t >> 32);
    return hi - __umulhi(lo * pinv, p) + p;
}
// Seiler: w' = w * pinv mod 2^32 precomputed
__device__ __forceinline__ u32 mont_s(u32 a, u32 w, u32 wp, u32 p) {
    return __umulhi(a, w) - __umulhi(a * wp, p) + p;
}
// Shoup: ws = floor(w 2^32 / p)
__device__ __forceinline__ u32 shoup(u32 a, u32 w, u32 ws, u32 p) {
    return a * w - __umulhi(a, ws) * p;
}

template <int V>
__device__ __forceinline__ void bf(u32& U, u32& Vv, u32 w, u32 w2, u32 p, u32 pinv) {
    const u32 u = csub(U, 2 * p);
    u32 v;
    if (V == 0) v = mont_v1(Vv, w, p, pinv);
    else if (V == 1) v = mont_s(Vv, w, w2, p);
    else v = shoup(Vv, w, w2, p);
    U = u + v;
    Vv = u - v + 2 * p;
}

template <int V>
__global__ void k_bf(u32* out, u32 p, u32 pinv, int iters, int mask) {
    u32 x[16];
    for (int i = 0; i < 16; ++i) x[i] = threadIdx.x * 16 + i + blockIdx.x;
    u32 w = 12345 + threadIdx.x, w2 = 777 * threadIdx.x;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int h = 8; h >= 1; h >>= 1)
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (!(i & h)) bf<V>(x[i], x[i + h], w + h, w2 + h, p, pinv);
    }
    u32 s = 0;
    for (int i = 0; i < 16; ++i) s ^= x[i];
    if (s == 0x12345678u) out[0] = s;
}

__device__ __forceinline__ void mma_u8(int (&c)[4], const u32 (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// warps < nT do mma, others butterflies (v1 variant 1)
__global__ void k_mix(u32* out, int nT, int it_mma, int it_bf, u32 p, u32 pinv) {
    const int warp = threadIdx.x >> 5;
    if (warp < nT) {
        u32 a[4];
        uint2 b = make_uint2(threadIdx.x, threadIdx.x ^ 0x55u);
        int c[8][4] = {};
        for (int i = 0; i < 4; ++i) a[i] = threadIdx.x * 0x01010101u + i;
        for (int it = 0; it < it_mma; ++it)
#pragma unroll
            for (int j = 0; j < 8; ++j) mma_u8(c[j], a, b);
        int s = 0;
        for (int j = 0; j < 8; ++j) for (int i = 0; i < 4; ++i) s += c[j][i];
        if (s == 0x12345678) out[0] = s;
    } else {
        u32 x[16];
        for (int i = 0; i < 16; ++i) x[i] = threadIdx.x * 16 + i;
        u32 w = 12345 + threadIdx.x, w2 = 777 * threadIdx.x;
        for (int it = 0; it < it_bf; ++it)
#pragma unroll
            for (int h = 8; h >= 1; h >>= 1)
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (!(i & h)) bf<1>(x[i], x[i + h], w + h, w2 + h, p, pinv);
        u32 s = 0;
        for (int i = 0; i < 16; ++i) s ^= x[i];
        if (s == 0x12345678u) out[0] = s;
    }
}

template <class F>
float timed(F f) {
    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    f();
    cudaEventRecord(s); f(); cudaEventRecord(e); cudaEventSynchronize(e);
    float ms; cudaEventElapsedTime(&ms, s, e); return ms;
}

int main() {
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    const int sms = prop.multiProcessorCount;
    printf("SMs %d L2 %d MB\n", sms, prop.l2CacheSize >> 20);
    u32* out; cudaMalloc(&out, 64);
    const u32 p = 1073479681u, pinv = 12345u;
    const int it = 2000, blk = sms * 4, thr = 256;
    const double nbf = double(blk) * thr * it * 32;
    float t0 = timed([&] { k_bf<0><<<blk, thr>>>(out, p, pinv, it, 0); });
    float t1 = timed([&] { k_bf<1><<<blk, thr>>>(out, p, pinv, it, 0); });
    float t2 = timed([&] { k_bf<2><<<blk, thr>>>(out, p, pinv, it, 0); });
    printf("bf/clk/SM  v1 %.2f  seiler %.2f  shoup %.2f\n", nbf / (t0 * 1e-3) / sms / 2.43e9,
           nbf / (t1 * 1e-3) / sms / 2.43e9, nbf / (t2 * 1e-3) / sms / 2.43e9);
    // E1: block of 16 warps, nT mma warps
    const int imma = 2000, ibf = 400;
    for (int nT : {0, 2, 4, 8, 16}) {
        float t = timed([&] { k_mix<<<sms, 512>>>(out, nT, imma, ibf, p, pinv); });
        double mma_ops = double(sms) * nT * imma * 8 * 8192;
        double bfs = double(sms) * (16 - nT) * 32 * ibf * 32;
        printf("nT=%2d  %.3f ms  mma %.0f TOPS-equiv/SM-scaled  bf/clk/SM %.2f\n", nT, t,
               mma_ops / (t * 1e-3) * 1e-12 * 188.0 / sms, bfs / (t * 1e-3) / sms / 2.43e9);
    }
    return 0;
}
