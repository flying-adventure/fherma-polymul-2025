# solve.cu 의 호스트 코드(소수 선택, CRT 상수, bcrt, k_crt unit 표, k_crt8 표 검사)를 그대로 떼어
# CUDA 없이 도는 C++ 시험 프로그램을 만든다. 결과(q, 소수, bcrt, nmask, hcnt, hcode)를 dump 파일로 쓴다.
# 사용: mk_host.py <solve.cu> <out.cpp>
import sys
s = open(sys.argv[1]).read()
def between(a, b):
    assert s.count(a) == 1, (a, s.count(a))
    i = s.index(a); j = s.index(b, i)
    return s[i:j]
consts = between("constexpr int N = 1 << 16;", "__constant__ u32 c_p[KPM];")
crt = between("// k_crt K order (smem row r <- Y slot s = 4P + d", "// ── modular arithmetic")
c8 = between("#define C8_ROW(a, b, c, d)", "static_assert(C8_TILE == RCW")
num = between("u64 powmod(u64 b, u64 e, u64 m) {", "struct State {")
primes = between("    const Big q(pt.q.data.begin(), pt.q.data.end());", "    // M' / p mod q, M' mod q, and per-prime constants")
body = between("    // CRT constants: E[d][P] = (M'/p_P) Y^d mod q, F[d] = -M' Y^d mod q", "    // the quotient estimate and R = S - k q")
head = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
typedef uint32_t u32; typedef uint64_t u64;
#define __host__
#define __device__
#define CV_QUAD 1
#define CV_CPA 0
#define CV_FILL0 1
struct uint2 { u32 x, y; };
static inline uint2 make_uint2(u32 x, u32 y) { return uint2{x, y}; }
'''
mid = r'''
struct State { int KP = 0, crt_load = 0, crt8 = 0; };
struct Pt { struct { std::vector<u32> data; } q; };
int main(int argc, char** argv) {
    Pt pt;
    // q = 2^1747 - 9699327
    pt.q.data.assign(55, 0xffffffffu);
    pt.q.data[54] = (1u << 19) - 1;
    pt.q.data[0] = 0xffffffffu - 9699327u + 1u;
    State st, *s = &st;
'''
tail = r'''
    // dump
    FILE* f = fopen(argv[1], "wb");
    auto w32 = [&](u32 v) { fwrite(&v, 4, 1, f); };
    w32((u32)q.size()); for (u32 x : q) w32(x);
    w32((u32)KP); for (u32 x : primes) w32(x);
    w32((u32)bcrt.size()); for (const uint2& b : bcrt) { w32(b.x); w32(b.y); }
    for (int nt = 0; nt < CRT_NT; ++nt) w32(nmask[nt]);
    for (int w = 0; w < CRT_WARPS; ++w) { w32((u32)hcnt[w][0]); w32((u32)hcnt[w][1]); w32((u32)hcode[w]); }
    w32((u32)s->crt_load); w32((u32)s->crt8);
    // 실제 선택한 warp 표도 덤프해 모형이 다른 표를 검사하는 일을 막는다.
    for (int w = 0; w < 8; ++w)
        for (int n = 0; n < 4; ++n) w32((u32)c8_nt(w, n));
    fclose(f);
    int pairs = 0, tight = 1;
    for (int w = 0; w < 8; ++w)
        for (int n = 0; n < 4; ++n) {
            const int nt = c8_nt(w, n);
            if (nt >= 0) { pairs += __builtin_popcount(c8_km(w, n)); tight = tight && nmask[nt] == c8_km(w, n); }
        }
    printf("KP %d crt8 %d (init check passed) tight %d pairs %d crt_load %d\n", KP, s->crt8, tight, pairs, s->crt_load);
    return 0;
}
'''
open(sys.argv[2], "w").write(head + consts + crt + c8.replace("__host__ __device__ constexpr unsigned c8_km", "constexpr unsigned c8_km") + num + mid + primes + body + tail)
