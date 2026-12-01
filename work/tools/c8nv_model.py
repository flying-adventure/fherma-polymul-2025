# k_crt8 / k_crt 장치 의미 모형 (wf-f-crt8-c8-narrowv 검증용, 독립 작성).
# 입력: mk_host.py 로 만든 호스트 시험 프로그램의 dump (실제 solve.cu 호스트 코드가 만든 q, 소수, bcrt, nmask, k_crt 표).
# 하는 일:
#   1) q, 소수, E, G, F, Cfix 를 파이썬 큰 정수로 따로 계산하고, dump 의 bcrt 를 mma B fragment 배치로 풀어
#      기대하는 B[k][n] (새 배치 / 기준 배치) 와 바이트 단위로 비교
#   2) n-tile 별 k-step 마스크 = c8_ntm, 표가 n-tile 을 한 번씩 덮는지, warp 별 쌍 수 / k-step load 수
#   3) 열 합, S, k delta 의 최악값 (정확한 상한)
#   4) lane 단위 모의 실행: cp.async 로 채운 y 버퍼(안 쓰는 바이트는 쓰레기 값, 이전 tile 의 값이 남아 있음)
#      -> vsum (fp32 FMA 를 유리수로 정확히 흉내, 16비트 / 8비트 저장을 바이트 단위로) -> warp 별 GEMM
#      (A fragment 는 smem 에서, B fragment 는 dump 에서, mma m16n8k32 의 행렬 배치대로) -> epilogue 의 lane 교환
#      -> word 합 -> reduce (장치 코드를 그대로 옮김) -> 직접 계산한 sum_d C_d Y^d mod q 와 비교
#   5) v 저장 명령의 bank 분포
# 사용: c8nv_model.py <dump.bin> new|base [tiles] [mut]
#   mut (모형이 실수를 잡는지 보는 변이, new 에서만): nocopy = v_3 사본 저장을 뺌, noone = 상수 1 을 안 씀,
#   u8only = byte 0 만 씀 (byte 1 은 남아 있던 값), plainv = 보수 대신 v 를 씀. 변이는 반드시 실패해야 한다
import sys, struct, random
from fractions import Fraction

dump_path, MODE = sys.argv[1], sys.argv[2]
NTILES = int(sys.argv[3]) if len(sys.argv) > 3 else 40
MUT = sys.argv[4] if len(sys.argv) > 4 else ""
NEW = MODE == "new"
N = 1 << 16; ND = 4; YB = 437; W = 1747; DELTA = 9699327; L = 55; SW = 56
CRT_NT = 28; CRT_KSTEP = 16; CRT_ROWS = 128; CRT_WS = 58
q = (1 << W) - DELTA
QB = W % 32
assert W // 32 == L - 1 and QB == 19

# ── dump ──
raw = open(dump_path, "rb").read()
u = struct.unpack("<%dI" % (len(raw) // 4), raw)
it = iter(u)
def take(n): return [next(it) for _ in range(n)]
qs = take(next(it)); q_dump = sum(w << (32 * i) for i, w in enumerate(qs))
KP = next(it); primes_dump = take(KP)
nb = next(it); bc = take(2 * nb); bcrt = [(bc[2 * i], bc[2 * i + 1]) for i in range(nb)]
nmask_dump = take(CRT_NT)
hc = take(48); hcnt = [(hc[3 * w] - (1 << 32) if hc[3 * w] >> 31 else hc[3 * w], hc[3 * w + 1] - (1 << 32) if hc[3 * w + 1] >> 31 else hc[3 * w + 1]) for w in range(16)]
hcode = [hc[3 * w + 2] - (1 << 32) if hc[3 * w + 2] >> 31 else hc[3 * w + 2] for w in range(16)]
crt_load, crt8_on = next(it), next(it)
actual_table = list(it)
assert len(actual_table) == 32, "실제 소스의 warp 표가 덤프에 없다"
assert q_dump == q and nb == CRT_NT * CRT_KSTEP * 32

# ── 독립 계산: 소수, 상수 ──
def is_prime(n):
    if n < 2: return False
    for sp in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % sp == 0: return n == sp
    d = n - 1; s = 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else: return False
    return True
primes = []
c = ((1 << 30) - 1) // (2 * N) * (2 * N) + 1
while len(primes) < KP:
    if is_prime(c): primes.append(c)
    c -= 2 * N
assert primes == primes_dump and KP == 31, "소수 목록이 호스트 코드와 다르다"
M = 1
for p in primes: M *= p
Y = [pow(2, YB * d, q) for d in range(ND)]
E = [[(M // primes[P]) * Y[d] % q for P in range(KP)] for d in range(ND)]
G = [M * Y[d] % q for d in range(ND)]
F = [(q - g) % q for g in G]
VC = 127
Cfix = (VC * sum(F)) % q
TQ = (VC * sum(G) + Cfix) // q
assert (VC * sum(G) + Cfix) % q == 0
print(f"M' bits {M.bit_length()}  G bits {[g.bit_length() for g in G]}  F bits {[f.bit_length() for f in F]}  Cfix bits {Cfix.bit_length()}")
print(f"127 sum G + Cfix = {TQ} q")

def crt_row(s): return (s >> 2) + (0, 96, 32, 64)[s & 3]
def crt_vrow(d): return crt_row(4 * 31 + d)
assert [crt_vrow(d) for d in range(4)] == [31, 127, 63, 95]
slot_of = [None] * CRT_ROWS
for s in range(CRT_ROWS): slot_of[crt_row(s)] = s
assert None not in slot_of
def byte_of(x, b): return 0 if b < 0 else (x >> (8 * b)) & 255

# 기대하는 B[k][n]: k = 4 r + jb (smem 행 r 의 byte jb), n = 출력 바이트 열
def B_expect(k, n):
    r, jb = divmod(k, 4); P, d = divmod(slot_of[r], ND); nt = n // 8
    if NEW:
        if P == 31:
            mid = 8 <= nt < 20
            if jb == 0: return 0 if (d == 3 and mid) else byte_of(G[d], n)
            if jb == 1: return byte_of(Cfix, n) if d == (0 if nt < 15 else 1 if nt < 22 else 2) else 0
            if jb == 2: return byte_of(G[3], n) if (d == 1 and mid) else 0
            return 0
    else:
        if r == crt_vrow(2): return byte_of(F[jb], n)
    return byte_of(E[d][P], n - jb) if P < KP else 0
Bx = [[B_expect(k, n) for n in range(224)] for k in range(512)]

# dump 의 bcrt 를 mma B fragment 배치로 푼다: lane (g = lane >> 2, t = lane & 3) 의 b.x byte i = B[4t + i][g],
# b.y byte i = B[16 + 4t + i][g] (k-step ks 의 k = 32 ks + .., n-tile nt 의 n = 8 nt + g)
Bd = [[0] * 224 for _ in range(512)]
for nt in range(CRT_NT):
    for ks in range(CRT_KSTEP):
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            bx, by = bcrt[(nt * CRT_KSTEP + ks) * 32 + lane]
            for i in range(4):
                Bd[32 * ks + 4 * t + i][8 * nt + g] = (bx >> (8 * i)) & 255
                Bd[32 * ks + 16 + 4 * t + i][8 * nt + g] = (by >> (8 * i)) & 255
assert Bd == Bx, "호스트 코드의 bcrt 가 기대하는 배치와 다르다"
print("bcrt (호스트 코드) == 기대 배치: 114688 바이트 일치")

# 마스크와 표
def nmask_of(Bm):
    return [sum(1 << ks for ks in range(16) if any(Bm[k][n] for k in range(32 * ks, 32 * ks + 32) for n in range(8 * nt, 8 * nt + 8)))
            for nt in range(CRT_NT)]
def c8_ntm(nt):
    if NEW: return 0x0fff if nt < 2 else 0x0f0f if nt < 6 else 0xff0f if nt < 8 else 0xf00f if nt < 13 else 0xf0ff if nt < 15 else 0xf0f0 if nt < 20 else 0xfff0 if nt < 22 else 0x0ff0
    return 0x0fff if nt < 2 else 0x0f8f if nt < 6 else 0xff8f if nt < 8 else 0xf08f if nt < 13 else 0xf0ff if nt < 15 else 0xf0f0 if nt < 20 else 0xfff0 if nt < 22 else 0x0ff0
C8_NT = ([[4, 8, 24, 16], [9, 10, 11, 12], [0, 13, 2, 15], [1, 14, 3, 19], [6, 20, 5, 22], [7, 21, 23, 25], [17, 26], [18, 27]] if NEW else
         [[4, 5, 8, 27], [9, 10, 11, 12], [6, 0, 13], [7, 1, 14], [20, 2, 15, 22], [21, 3, 16, 23], [17, 18, 24], [19, 25, 26]])
# 표는 실제 C++ 소스가 만든 덤프에서 읽고, 마스크와 계산은 별도로 검증한다.
C8_NT = [[nt for nt in actual_table[4*w:4*w+4] if nt != 0xffffffff] for w in range(8)]
nm = nmask_of(Bd)
assert nm == nmask_dump == [c8_ntm(nt) for nt in range(CRT_NT)], "마스크가 c8_ntm 과 다르다"
assert sorted(sum(C8_NT, [])) == list(range(CRT_NT))
pc = lambda x: bin(x).count("1")
pairs = [sum(pc(nm[nt]) for nt in r) for r in C8_NT]
union = [0] * 8
for w, r in enumerate(C8_NT):
    for nt in r: union[w] |= nm[nt]
print(f"쌍 수 warp 별 {pairs} 합 {sum(pairs)} | k-step load 수 {[pc(x) for x in union]} 합 {sum(pc(x) for x in union)} | "
      f"가장 긴 n-tile 사슬 {[max(pc(nm[nt]) for nt in r) for r in C8_NT]} | (w, w+4) 합 {[pairs[w] + pairs[w + 4] for w in range(4)]}")
if NEW:
    # 빈 행의 B 를 다시 모으면 G_d, Cfix 가 되고 나머지 바이트의 B 는 0
    rowval = lambda r, jb: sum(int(Bd[4 * r + jb][n]) << (8 * n) for n in range(224))
    assert [rowval(crt_vrow(d), 0) for d in range(3)] == G[:3]
    assert rowval(crt_vrow(3), 0) + rowval(crt_vrow(1), 2) == G[3]
    assert sum(rowval(crt_vrow(d), 1) for d in range(ND)) == Cfix
    for n in range(224):   # Cfix 의 각 바이트는 정확히 한 자릿수의 빈 행에만
        assert sum(1 for d in range(ND) if Bd[4 * crt_vrow(d) + 1][n]) <= 1
        assert not (Bd[4 * crt_vrow(3)][n] and Bd[4 * crt_vrow(1) + 2][n])
    assert all(rowval(crt_vrow(d), jb) == 0 for d in range(ND) for jb in (2, 3) if (d, jb) != (1, 2))
    print("빈 행: B 를 다시 모으면 G_0..G_3, Cfix. 안 쓰는 바이트의 B 는 0")

# ── 최악값 ──
# A 바이트의 상한: y 바이트 255, CRT_VC - v 는 127 이하 (v >= 0), 상수 1. B 가 0 인 바이트는 아무 값(255)이어도 0
amax = [255] * 512
if NEW:
    for d in range(ND):
        amax[4 * crt_vrow(d)] = VC; amax[4 * crt_vrow(d) + 1] = 1
    amax[4 * crt_vrow(1) + 2] = VC
else:
    for jb in range(4): amax[4 * crt_vrow(2) + jb] = 4 * KP
colmax = max(sum(amax[k] * Bd[k][n] for k in range(512)) for n in range(224))
assert colmax < 1 << 25
Smax = sum((4 * primes[P] - 1) * E[d][P] for d in range(ND) for P in range(KP)) + (VC * sum(G) + Cfix if NEW else 4 * KP * sum(F))
assert Smax < 1 << 1787 and (Smax // q) * DELTA < 1 << 64 and Smax < (124 * (1 << 32) + 509) * q
print(f"열 합 최댓값 {colmax} (< 2^25 = {1 << 25}), S 상한 {Smax.bit_length()} 비트, k 상한 {(Smax // q).bit_length()} 비트, k delta 상한 {((Smax // q) * DELTA).bit_length()} 비트")

# ── fp32 흉내 ──
def rn32(x):  # 유리수 x >= 0 을 가장 가까운 float32 로 (짝수로 반올림). 범위가 좁아 넘침 / 비정규는 없다
    x = Fraction(x)
    if x == 0: return x
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** e > x: e -= 1
    assert Fraction(2) ** e <= x < Fraction(2) ** (e + 1)
    ulp = Fraction(2) ** (e - 23)
    m = x / ulp; fl = m.numerator // m.denominator; rem = m - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (fl & 1)): fl += 1
    return fl * ulp
def rint(x):  # 짝수로 반올림
    fl = x.numerator // x.denominator; rem = x - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (fl & 1)): fl += 1
    return fl
invp = [Fraction(struct.unpack("f", struct.pack("f", 1.0 / p))[0]) for p in primes]   # (float)(1.0 / (double)p)
def v_fp32(ys):  # ys[P]: 한 자리의 y 값들. 장치 코드의 f0 / f1 두 사슬
    f0 = Fraction(0); f1 = Fraction(0)
    for P in range(0, 31, 2):
        if P < KP: f0 = rn32(rn32(ys[P]) * invp[P] + f0)
        if P + 1 < KP: f1 = rn32(rn32(ys[P + 1]) * invp[P + 1] + f1)
    return rint(rn32(f0 + f1))

# ── smem 버퍼와 저장 ──
class Buf:
    def __init__(self, ys, rng):
        self.ys = ys
        self.b = bytearray(rng.getrandbits(8) for _ in range(CRT_ROWS * ys * 4))
    def fill(self, y):  # cp.async: 슬롯 4P + d 의 행 crt_row(4P + d), 위치 pos. y[d][P][pos]
        for d in range(ND):
            for P in range(KP):
                r = crt_row(4 * P + d)
                for pos in range(len(y[d][P])):
                    self.b[4 * (r * self.ys + pos):4 * (r * self.ys + pos) + 4] = struct.pack("<I", y[d][P][pos])
    def word(self, r, pos): return struct.unpack_from("<I", self.b, 4 * (r * self.ys + pos))[0]
    def bytes4(self, r, pos): return self.b[4 * (r * self.ys + pos):4 * (r * self.ys + pos) + 4]

class StoreLog:  # 한 저장 명령: lane 마다 (행, 위치, 바이트 오프셋, 값들). 같은 바이트를 두 lane 이 쓰면 안 된다
    def __init__(self): self.ins = []; self.call = set()
    def begin(self): self.call = set()   # vsum 한 번 (한 tile): 그 안의 모든 저장 명령이 쓰는 바이트는 서로 겹치지 않아야 한다
    def run(self, buf, name, writes):
        seen = set()
        keys = {(r, pos, off + j) for lane, r, pos, off, vals in writes for j in range(len(vals))}
        assert not (keys & self.call), f"{name}: 다른 저장 명령과 같은 바이트를 쓴다"
        self.call |= keys
        for lane, r, pos, off, vals in writes:
            for j, v in enumerate(vals):
                key = (r, pos, off + j)
                assert key not in seen, f"{name}: 두 lane 이 같은 바이트를 쓴다 {key}"
                seen.add(key)
                buf.b[4 * (r * buf.ys + pos) + off + j] = v
        banks = [(r * buf.ys + pos) % 32 for lane, r, pos, off, vals in writes]
        self.ins.append((name, len(set(banks)), max(banks.count(b) for b in set(banks)), sorted(set(r for _, r, _, _, _ in writes))))

def new_stores(vv, d, pos, row_copy, w16, w8, lane):  # 새 배치의 저장 (변이 포함)
    vc = VC - vv; assert 0 <= vc <= 255
    if MUT == "plainv": vc = vv
    if MUT == "u8only": w8.append((lane, crt_vrow(d), pos, 0, [vc]))
    elif MUT == "noone": w16.append((lane, crt_vrow(d), pos, 0, [vc, 0]))
    else: w16.append((lane, crt_vrow(d), pos, 0, [(vc + 256) & 255, (vc + 256) >> 8]))
    if row_copy is not None and MUT != "nocopy": w8.append((lane, row_copy, pos, 2, [vc]))
def vsum_crt8(buf, y, log):  # warp 0, 1. 돌려주는 값: v[d][pos]
    log.begin()
    v = [[None] * 16 for _ in range(ND)]
    for Wp in (0, 1):
        w16, w8 = [], []
        for lane in range(32):
            d, pos = 2 * (lane >> 4) + Wp, lane & 15
            ys = [buf.word(crt_row(d) + P, pos) for P in range(KP)]   # yr[P * C8_YS]: 행 crt_row(d) + P
            assert ys == [y[d][P][pos] for P in range(KP)]
            vv = v_fp32(ys); v[d][pos] = vv
            assert 0 <= vv <= 4 * KP
            if NEW:   # W == 1: 행 crt_vrow(d ^ 2) 의 byte 2 에도 (d = 3 -> d1 빈 행, d = 1 -> d3 빈 행)
                new_stores(vv, d, pos, crt_vrow(d ^ 2) if Wp == 1 else None, w16, w8, lane)
            else:
                w8.append((lane, crt_vrow(2), pos, d, [vv]))
        if w16: log.run(buf, f"k_crt8 warp {Wp} STS.U16", w16)
        if w8: log.run(buf, f"k_crt8 warp {Wp} STS.U8", w8)
    return v

def vsum_crt(buf, y, log):  # 예비 커널: warp d, lane = 위치 (32개)
    log.begin()
    v = [[None] * 32 for _ in range(ND)]
    for d in range(ND):
        w16, w8 = [], []
        for lane in range(32):
            ys = [buf.word(crt_row(d) + P, lane) for P in range(KP)]
            assert ys == [y[d][P][lane] for P in range(KP)]
            vv = v_fp32(ys); v[d][lane] = vv
            if NEW:
                new_stores(vv, d, lane, crt_vrow(1) if d == 3 else None, w16, w8, lane)
            else:
                w8.append((lane, crt_vrow(2), lane, d, [vv]))
        if w16: log.run(buf, f"k_crt warp {d} STS.U16", w16)
        if w8: log.run(buf, f"k_crt warp {d} STS.U8", w8)
    return v

# ── GEMM: mma.sync m16n8k32 u8 x u8 -> s32 ──
# A fragment: a0 = (행 g, k 4t..4t+3), a1 = (행 g + 8, k 4t..), a2 = (행 g, k 16 + 4t..), a3 = (행 g + 8, k 16 + 4t..)
# 누산기: c0, c1 = (행 g, 열 2t, 2t + 1), c2, c3 = (행 g + 8, 열 2t, 2t + 1)
def a_matrix(buf, ks, pos0):  # 장치 코드: lo = (행 8ks + t, 위치 pos0 + 2g, +1), hi = (행 8ks + 4 + t, 같은 위치)
    A = [[0] * 32 for _ in range(16)]
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        lo = (buf.bytes4(8 * ks + t, pos0 + 2 * g), buf.bytes4(8 * ks + t, pos0 + 2 * g + 1))
        hi = (buf.bytes4(8 * ks + 4 + t, pos0 + 2 * g), buf.bytes4(8 * ks + 4 + t, pos0 + 2 * g + 1))
        A[g][4 * t:4 * t + 4] = lo[0]; A[g + 8][4 * t:4 * t + 4] = lo[1]
        A[g][16 + 4 * t:16 + 4 * t + 4] = hi[0]; A[g + 8][16 + 4 * t:16 + 4 * t + 4] = hi[1]
    return A
def b_matrix(nt, ks):  # 열 n' 마다 0 이 아닌 (k, 바이트) 목록
    Bm = [[0] * 8 for _ in range(32)]
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        bx, by = bcrt[(nt * CRT_KSTEP + ks) * 32 + lane]
        for i in range(4):
            Bm[4 * t + i][g] = (bx >> (8 * i)) & 255
            Bm[16 + 4 * t + i][g] = (by >> (8 * i)) & 255
    return [[(k, Bm[k][n]) for k in range(32) if Bm[k][n]] for n in range(8)]
BM = {}
def b_cached(nt, ks):
    if (nt, ks) not in BM: BM[(nt, ks)] = b_matrix(nt, ks)
    return BM[(nt, ks)]
def mma(D, A, Bs):  # D += A B (s32 누산기)
    for m in range(16):
        Am = A[m]; Dm = D[m]
        for n in range(8):
            Dm[n] += sum(Am[k] * b for k, b in Bs[n])
stats = {"imma": 0, "accmax": 0}
def epilogue(D, nt, row0, sW):  # lane t, t ^ 1 이 한 행의 쌍을 바꾼다. 짝수 lane 은 행 g, 홀수 lane 은 행 g + 8 의 word t >> 1
    dmax = max(max(r) for r in D)
    assert dmax < 1 << 31 and min(min(r) for r in D) >= 0
    stats["accmax"] = max(stats["accmax"], dmax)
    acc = [[D[g][2 * t], D[g][2 * t + 1], D[g + 8][2 * t], D[g + 8][2 * t + 1]] for g in range(8) for t in range(4)]
    for lane in range(32):
        g, t = lane >> 2, lane & 3; od = t & 1
        a0, a1, a2, a3 = acc[lane]; o = acc[lane ^ 1]; oo = (lane ^ 1) & 1
        rx = o[0] if oo else o[2]; ry = o[1] if oo else o[3]
        b0, b1, b2, b3 = (rx, ry, a2, a3) if od else (a0, a1, rx, ry)
        p = b3 * (1 << 24) + (b2 * (1 << 16) + (b1 * 256 + b0))
        assert p < 1 << 64
        key = (row0 + g + 8 * od, 2 * nt + (t >> 1))
        assert key not in sW, f"word 합을 두 번 쓴다 {key}"
        sW[key] = p

def gemm_crt8(buf):  # 16 계수 tile. 돌려주는 값: sW[(행, word)]
    sW = {}
    for w, nts in enumerate(C8_NT):
        km = [c8_ntm(nt) for nt in nts]
        un = 0
        for m in km: un |= m
        D = [[[0] * 8 for _ in range(16)] for _ in nts]
        for ks in range(CRT_KSTEP):
            if not (un >> ks) & 1: continue
            A = a_matrix(buf, ks, 0)
            for n, nt in enumerate(nts):
                if (km[n] >> ks) & 1:
                    mma(D[n], A, b_cached(nt, ks)); stats["imma"] += 1
        for n, nt in enumerate(nts): epilogue(D[n], nt, 0, sW)
    return sW

def crt_kon(bm, ks): return ks == 7 or ((bm >> (ks >> 2)) & 1) == 1
def gemm_crt(buf):  # 예비 커널: 32 계수 tile, warp 표는 호스트의 hcnt / hcode
    sW = {}
    seen = []
    for w in range(16):
        code = hcode[w]
        if code < 0: continue
        NN, bmk = (code >> 4) + 1, code & 15
        nts = [hcnt[w][n] for n in range(NN)]
        assert all(nt >= 0 for nt in nts)
        seen += nts
        for mt in range(2):
            D = [[[0] * 8 for _ in range(16)] for _ in nts]
            for ks in range(CRT_KSTEP):
                if not crt_kon(bmk, ks): continue
                A = a_matrix(buf, ks, 16 * mt)
                for n, nt in enumerate(nts):
                    mma(D[n], A, b_cached(nt, ks)); stats["imma"] += 1
            for n, nt in enumerate(nts): epilogue(D[n], nt, 16 * mt, sW)
    assert sorted(seen) == list(range(CRT_NT)), "k_crt 표가 n-tile 을 한 번씩 덮지 않는다"
    return sW

# ── reduce (장치 코드를 그대로) ──
M32 = (1 << 32) - 1; M64 = (1 << 64) - 1
def funnel_r(lo, hi, s): return (((hi << 32) | lo) >> s) & M32
red_stats = {"amb": 0, "serial": 0, "fix": 0}
def reduce_row(ws):  # ws[0..55]: u64 word 합. 돌려주는 값: 출력 55 word 의 정수
    assert len(ws) == SW and all(0 <= x <= M64 for x in ws)
    t01x, t01y, t23x, t23y = ws[52], ws[53], ws[54], ws[55]
    a = (t01x >> 32) + (t01y & M32); x0 = t01x & M32; x1 = a & M32
    a = (a >> 32) + (t01y >> 32) + (t23x & M32); x2 = a & M32
    a = (a >> 32) + (t23x >> 32) + (t23y & M32); x3 = a & M32
    x4 = ((a >> 32) + (t23y >> 32)) & M32
    assert (a >> 32) + (t23y >> 32) <= M32
    k = (funnel_r(x3, x4, QB) << 32) | funnel_r(x2, x3, QB)
    fr = (funnel_r(x1, x2, QB) << 32) | funnel_r(x0, x1, QB)
    amb = fr > M64 - 256
    o = [[0] * 14 for _ in range(4)]; cout = [0] * 4
    for sg in range(4):
        wv = [ws[14 * sg + j] for j in range(14)]
        if sg == 0:
            dlo = (k & M32) * DELTA
            dhi = (k >> 32) * DELTA + (dlo >> 32)
            assert dhi <= M64
            wv[0] += dlo & M32; wv[1] += dhi & M32; wv[2] += dhi >> 32
        c = 0
        for j in range(14):
            assert wv[j] <= M64
            c += wv[j]; assert c <= M64
            o[sg][j] = c & M32; c >>= 32
        assert c <= M32
        cout[sg] = c
    all1 = [all(x == M32 for x in o[sg][1:]) for sg in range(4)]
    cin = [0] + cout[:3]
    if any(o[sg][0] + cin[sg] > M32 and all1[sg] for sg in range(4)):
        red_stats["serial"] += 1
        run = 0
        for s in range(4):
            nx = (cout[s] + (1 if (o[s][0] + run > M32 and all1[s]) else 0)) & M32
            cin[s] = run
            run = nx
    for sg in range(4):
        a = o[sg][0] + cin[sg]; o[sg][0] = a & M32
        if a >> 32:
            cy = 1
            for j in range(1, 14):
                o[sg][j] = (o[sg][j] + cy) & M32
                cy &= 1 if o[sg][j] == 0 else 0
    t54, t55 = o[3][12], o[3][13]
    qmask = (1 << QB) - 1
    o[3][12] &= qmask
    sr = [o[sg][j] for sg in range(4) for j in range(14)]
    if amb:
        red_stats["amb"] += 1
        d = ((((t55 << 32) | t54) >> QB) - k) & M64
        cc = DELTA
        for w in range(L - 1): cc = (cc + sr[w]) >> 32
        if d != 0 or ((cc + sr[L - 1]) >> QB) != 0:
            red_stats["fix"] += 1
            cc = DELTA
            for w in range(L):
                cc += sr[w]; sr[w] = cc & M32; cc >>= 32
            sr[L - 1] &= qmask
    return sum(sr[w] << (32 * w) for w in range(L))

# ── 시험 입력 ──
inv = [pow(M // p, -1, p) for p in primes]
lim = M >> 5
def y_of_C(C, mult):  # 한 계수: C[d] 의 잉여 표현 + mult p, [0, 4p)
    return [[(C[d] * inv[P]) % primes[P] + mult(d, P) * primes[P] for P in range(KP)] for d in range(ND)]
def expect_valid(C): return sum(C[d] << (YB * d) for d in range(ND)) % q
def expect_any(yc, v):  # 임의의 y, v: sum_d Y^d (sum_P y (M'/p) - v_d M') mod q
    return sum(Y[d] * (sum(yc[d][P] * (M // primes[P]) for P in range(KP)) - v[d] * M) for d in range(ND)) % q

rng = random.Random(20261121)
def coeff_case(i):  # (y[d][P], C 또는 None)
    kind = i % 10
    if kind < 5:
        C = [rng.randrange(-lim + 1, lim) for _ in range(ND)]
        return y_of_C(C, lambda d, P: rng.randrange(4)), C
    if kind == 5:
        C = rng.choice([[lim - 1] * 4, [-(lim - 1)] * 4, [0] * 4, [1, -1, 1, -1], [lim - 1, -(lim - 1), lim - 1, -(lim - 1)],
                        [-(lim - 1), lim - 1, -(lim - 1), lim - 1], [-1, 0, 0, 0], [0, 0, 0, 1]])
        m = rng.choice([0, 3, 1, 2])
        return y_of_C(C, lambda d, P: m), C
    if kind == 6: return [[4 * primes[P] - 1 for P in range(KP)] for d in range(ND)], None            # 모든 y 최대
    if kind == 7:                                                                                    # y = m p (C = 0): S 가 q 의 배수
        return [[rng.randrange(4) * primes[P] for P in range(KP)] for d in range(ND)], [0] * 4
    if kind == 8: return [[0] * KP for d in range(ND)], [0] * 4
    return [[rng.randrange(4 * primes[P]) for P in range(KP)] for d in range(ND)], None                # 임의의 y (유효 범위 밖 포함)

def run_kernel(name, tile, ys, vsum, gemm, ntiles):
    log = StoreLog()
    bufs = [Buf(ys, rng) for _ in range(3)]   # 고리 버퍼 3개: 이전 tile 의 값과 쓰레기 값이 남는다
    done = 0; case_i = 0; svals = []
    for ti in range(ntiles):
        buf = bufs[ti % 3]
        cases = [coeff_case(case_i + c) for c in range(tile)]; case_i += tile
        # 계수 c 는 위치 2 (c & 7) + ((c >> 3) & 1) + 16 (c >> 4) 에 있다 (k_i1 의 저장 순서)
        pos_of = [2 * (c & 7) + ((c >> 3) & 1) + 16 * (c >> 4) for c in range(tile)]
        y = [[[0] * tile for P in range(KP)] for d in range(ND)]
        for c in range(tile):
            for d in range(ND):
                for P in range(KP): y[d][P][pos_of[c]] = cases[c][0][d][P]
        buf.fill(y)
        v = vsum(buf, y, log)
        sW = gemm(buf)
        assert len(sW) == tile * SW
        for c in range(tile):   # word 합의 행 r = 계수 c (mma 행 g / g + 8 <-> 위치 2g / 2g + 1)
            ws = [sW[(c, j)] for j in range(SW)]
            S = sum(x << (32 * j) for j, x in enumerate(ws))
            vc = [v[d][pos_of[c]] for d in range(ND)]
            yc, C = cases[c]
            Sy = sum(yc[d][P] * E[d][P] for d in range(ND) for P in range(KP))
            S_formula = Sy + (sum((VC - vc[d]) * G[d] for d in range(ND)) + Cfix if NEW else sum(vc[d] * F[d] for d in range(ND)))
            assert S == S_formula, "S 가 식과 다르다"
            assert S == Sy + sum(vc[d] * F[d] for d in range(ND)) + ((TQ - sum(vc)) * q if NEW else 0)
            assert 0 <= S <= Smax
            out = reduce_row(ws)
            want = expect_any(yc, vc)
            assert out == S % q == want, f"{name}: 결과가 다르다 (tile {ti}, 계수 {c})"
            if C is not None:
                assert want == expect_valid(C), "v 가 반올림 값이 아니다"
                assert all(sum(yc[d][P] * (M // primes[P]) for P in range(KP)) - vc[d] * M == C[d] for d in range(ND))
            svals.append(S); done += 1
    return done, log, svals

for name, tile, ys, vsum, gemm, nt in (("k_crt8", 16, 16, vsum_crt8, gemm_crt8, NTILES), ("k_crt", 32, 40, vsum_crt, gemm_crt, max(2, NTILES // 8))):
    stats["imma"] = 0; red0 = dict(red_stats)
    done, log, svals = run_kernel(name, tile, ys, vsum, gemm, nt)
    print(f"{name}: 계수 {done} 개 일치 (tile {nt} 개, IMMA {stats['imma'] // nt} / tile, 누산기 최댓값 {stats['accmax']}, S 최대 {max(svals).bit_length()} 비트, "
          f"amb 경로 {red_stats['amb'] - red0['amb']} 번 (그중 delta 보정 {red_stats['fix'] - red0['fix']}), 직렬 carry {red_stats['serial'] - red0['serial']})")
    shown = set()
    for nm_, nb_, mx, rows in log.ins:
        if nm_ not in shown:
            shown.add(nm_); print(f"   {nm_}: 서로 다른 bank {nb_} 개, bank 당 최대 {mx} lane, 행 {rows}")
print("OK")
