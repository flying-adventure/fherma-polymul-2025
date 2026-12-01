"""Math prototype of the RNS-NTT pipeline, checked against the oracle.

Mirrors the GPU design: byte GEMM conversion with REDC, merged-twiddle
negacyclic CT NTT split 8+8 stages with the second-half twiddles factored as
R_s(i1) * G_s(g), Montgomery lazy arithmetic, inverse GS, CRT byte GEMM with a
v slot, final reduction mod q.
"""
import random
import sys
import time

import gmpy2
import numpy as np

N = 1 << 16
W = 1747
L = (W + 31) // 32
LOG = 16
P_BITS = 30


def find_q(n, w):
    step = 2 * n
    c = ((1 << w) - 1) // step * step + 1
    while c >= (1 << w):
        c -= step
    while not gmpy2.is_prime(c, 40):
        c -= step
    return c


def find_primes(n, need_bits):
    step = 2 * n
    c = ((1 << P_BITS) - 1) // step * step + 1
    out, bits = [], 0.0
    while bits < need_bits:
        if gmpy2.is_prime(c, 40):
            out.append(c)
            bits += float(gmpy2.log2(c))
        c -= step
    return out


def root_2n(p, n):
    e = (p - 1) // (2 * n)
    g = 2
    while True:
        if pow(g, (p - 1) // 2, p) == p - 1:
            psi = pow(g, e, p)
            if pow(psi, n, p) == p - 1:
                return psi
        g += 1


def brv(x, bits):
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


M32 = (1 << 32) - 1


class Prime:
    def __init__(self, p, n):
        self.p = p
        self.pinv = pow(p, -1, 1 << 32)                 # p^-1 mod 2^32 (subtract-form REDC)
        self.R = (1 << 32) % p
        self.psi = root_2n(p, n)
        self.psiinv = pow(self.psi, -1, p)
        pw = [1] * (2 * n)
        for e in range(1, 2 * n):
            pw[e] = pw[e - 1] * self.psi % p
        rv = [brv(k, 16) for k in range(n)] if not hasattr(Prime, "_rv") else Prime._rv
        Prime._rv = rv
        self.fwd = np.array([pw[e] * self.R % p for e in rv], dtype=np.uint64)
        self.inv = np.array([pw[(2 * n - e) % (2 * n)] * self.R % p for e in rv], dtype=np.uint64)

    def mont_form(self, x):
        return x * self.R % self.p


def mont(a, w, pr):
    """Unsigned Montgomery a*w*2^-32 for a < 2^32, w < p: result in (0, 2p)."""
    a = a.astype(np.uint64)
    t = a * np.uint64(w) if np.isscalar(w) else a * w.astype(np.uint64)
    lo = t & np.uint64(M32)
    hi = t >> np.uint64(32)
    m = (lo * np.uint64(pr.pinv)) & np.uint64(M32)
    mh = (m * np.uint64(pr.p)) >> np.uint64(32)
    r = hi - mh + np.uint64(pr.p)
    assert np.all(r < 2 * pr.p)
    return r


def csub(x, v):
    return np.where(x >= v, x - v, x)


# ── forward NTT, merged CT, 16 stages: stage s, half distance t = 2^(15-s) ──────
def twiddle_fwd(pr, s, i):
    """psi_rev[2^s + (i >> (16-s))] in Montgomery form, for global index i."""
    j = i >> (16 - s)
    e = brv((1 << s) + j, 16)
    return pr.mont_form(pow(pr.psi, e, pr.p))


def factored_fwd(pr, s, i1, g, inv=False):
    """Stage s >= 8: R_s(i1) * G_s(g) using the factorisation."""
    base = pr.psiinv if inv else pr.psi
    er = (1 << (15 - s)) + (brv(i1, 8) << (16 - s))
    eg = brv(g, s - 8) << (24 - s) if s > 8 else 0
    return pow(base, er + eg, pr.p)


def ntt_forward(x, pr):
    """x: uint64 array length N, values < 4p. CT, natural in, bit-reversed out."""
    p = pr.p
    a = x.copy()
    idx = np.arange(N)
    for s in range(16):
        t = 1 << (15 - s)
        lowmask = (idx & t) == 0
        lo_idx = idx[lowmask]
        hi_idx = lo_idx + t
        j = lo_idx >> (16 - s)
        # twiddles in Montgomery form; for s >= 8 check the factorisation
        tw = pr.fwd[(1 << s):(2 << s)]
        if s >= 8:
            for jj in [0, 1, (1 << s) - 1, (1 << s) // 3]:
                i1 = jj >> (s - 8)
                g = jj & ((1 << (s - 8)) - 1)
                assert pow(pr.psi, brv((1 << s) + jj, 16), p) == factored_fwd(pr, s, i1, g)
        U = csub(a[lo_idx], 2 * p)
        V = mont(a[hi_idx], tw[j], pr)
        a[lo_idx] = U + V
        a[hi_idx] = U - V + 2 * p
        assert np.all(a < 4 * p)
    return a


def ntt_inverse(x, pr):
    """GS, bit-reversed in, natural out (no N^-1). Values kept in [0, 2p)."""
    p = pr.p
    a = x.copy()
    idx = np.arange(N)
    for s in range(15, -1, -1):
        t = 1 << (15 - s)
        lowmask = (idx & t) == 0
        lo_idx = idx[lowmask]
        hi_idx = lo_idx + t
        j = lo_idx >> (16 - s)
        tw = pr.inv[(1 << s):(2 << s)]
        if s >= 8:
            for jj in [0, 1, (1 << s) - 1]:
                i1 = jj >> (s - 8)
                g = jj & ((1 << (s - 8)) - 1)
                assert pow(pr.psiinv, brv((1 << s) + jj, 16), p) == factored_fwd(pr, s, i1, g, inv=True)
        U = a[lo_idx]
        V = a[hi_idx]
        a[lo_idx] = csub(U + V, 2 * p)
        a[hi_idx] = mont(U - V + 2 * p, tw[j], pr)
        assert np.all(a < 2 * p)
    return a


def main():
    t0 = time.time()
    q = find_q(N, W)
    need = 1 + LOG + 2 * W + 2          # 2 N q^2 plus two bits of margin
    primes = find_primes(N, need)
    K = len(primes)
    M = 1
    for p in primes:
        M *= p
    print(f"q bits {q.bit_length()}  primes {K}  M bits {M.bit_length()}  need {need}  t={time.time()-t0:.1f}s")
    assert K <= 120

    rng = random.Random(1)
    a = [rng.randrange(q) for _ in range(N)]
    b = [rng.randrange(q) for _ in range(N)]

    # oracle: negacyclic NTT mod q (gmpy2)
    sys.path.insert(0, "work/bundle")
    import importlib.util
    spec = importlib.util.spec_from_file_location("oracle_mod", "work/bundle/oracle_src.py")
    om = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(om)
    ring = om._ring(gmpy2.mpz(q), N)
    t1 = time.time()
    expect = om._product([gmpy2.mpz(v) for v in a], [gmpy2.mpz(v) for v in b], gmpy2.mpz(q), ring)
    print(f"oracle done {time.time()-t1:.1f}s")

    # ── forward conversion: bytes x constants, REDC ──
    def to_bytes_matrix(vals):
        raw = b"".join(int(v).to_bytes(4 * L, "little") for v in vals)
        m = np.frombuffer(raw, dtype=np.uint8).reshape(N, 4 * L).astype(np.int64)
        return np.concatenate([m, np.zeros((N, 224 - 4 * L), dtype=np.int64)], axis=1)

    A8 = to_bytes_matrix(a)
    B8 = to_bytes_matrix(b)
    Kpad = 224
    prs = [Prime(p, N) for p in primes]
    # constants Tc[k][4i+j] = byte j of (2^(8k+32) mod p_i), k < 4L else 0
    Tc = np.zeros((Kpad, 4 * K), dtype=np.int64)
    for i, p in enumerate(primes):
        for k in range(4 * L):
            v = pow(2, 8 * k + 32, p)
            for j in range(4):
                Tc[k, 4 * i + j] = (v >> (8 * j)) & 255

    def convert(X8):
        S = X8 @ Tc                            # (N, 4K), each < 2^25
        assert S.max() < (1 << 24)
        res = np.zeros((K, N), dtype=np.uint64)
        for i, pr in enumerate(prs):
            v = (S[:, 4 * i].astype(np.uint64) + (S[:, 4 * i + 1].astype(np.uint64) << np.uint64(8))
                 + (S[:, 4 * i + 2].astype(np.uint64) << np.uint64(16))
                 + (S[:, 4 * i + 3].astype(np.uint64) << np.uint64(24)))
            lo = v & np.uint64(M32)
            hi = v >> np.uint64(32)
            m = (lo * np.uint64(pr.pinv)) & np.uint64(M32)
            r = hi - ((m * np.uint64(pr.p)) >> np.uint64(32)) + np.uint64(pr.p)
            assert np.all(r < 2 * pr.p)
            res[i] = r
        return res

    t2 = time.time()
    ra = convert(A8)
    rb = convert(B8)
    for i in [0, K - 1]:
        for c_ in [0, 1, N - 1]:
            assert int(ra[i, c_]) % primes[i] == a[c_] % primes[i]
    print(f"conversion ok {time.time()-t2:.1f}s")

    # ── per prime NTT product ──
    rc = np.zeros((K, N), dtype=np.uint64)
    t3 = time.time()
    for i, pr in enumerate(prs):
        fa = ntt_forward(ra[i], pr)
        fb = ntt_forward(rb[i], pr)
        pa = csub(fa, 2 * pr.p)
        pb = csub(fb, 2 * pr.p)
        pc = mont(pa, pb, pr)                  # a*b*2^-32
        rc[i] = ntt_inverse(pc, pr)
        if i == 0:
            print(f"  prime 0 ntt {time.time()-t3:.1f}s")
    print(f"ntt done {time.time()-t3:.1f}s")

    # ── CRT: y_i = mont(r, Kc_i) canonical, Kc_i = (M/p_i)^-1 N^-1 R^2 ──
    Y = np.zeros((N, 120), dtype=np.uint64)
    for i, pr in enumerate(prs):
        p = pr.p
        Mi = M // p
        kc = pow(Mi, -1, p) * pow(N, -1, p) * pow(2, 64, p) % p
        y = csub(mont(rc[i], kc, pr), p)
        assert np.all(y < p)
        Y[:, i] = y
    fsum = np.zeros(N, dtype=np.float32)
    for i, p in enumerate(primes):
        fsum = (fsum + Y[:, i].astype(np.float32) * np.float32(1.0 / p)).astype(np.float32)
    fsum = fsum.astype(np.float64)
    v = np.rint(fsum).astype(np.uint64)
    frac = np.abs(fsum - np.rint(fsum))
    print(f"max |frac| {frac.max():.3e}")
    Y[:, 118 if K <= 118 else K] = v
    D = M % q
    # B constants: rows 4i+j -> bytes of (C_i << 8j), C_i = (M/p_i) mod q ; row 4*slot -> q - D
    Cb = np.zeros((480, 224), dtype=np.int64)
    for i, p in enumerate(primes):
        Ci = (M // p) % q
        for j in range(4):
            bb = (Ci << (8 * j)).to_bytes(224, "little")
            Cb[4 * i + j] = np.frombuffer(bb, dtype=np.uint8)
    slot = 118 if K <= 118 else K
    Cb[4 * slot] = np.frombuffer((q - D).to_bytes(224, "little"), dtype=np.uint8)
    Y8 = Y.astype(np.uint32).view(np.uint8).reshape(N, 480).astype(np.int64)
    T = Y8 @ Cb
    assert T.max() < (1 << 25)
    bad = 0
    rq = float(gmpy2.mpfr(2) ** 1696 / gmpy2.mpfr(q))   # 2^1696 / q as double
    kerr = 0
    for c_ in range(N):
        S = 0
        row = T[c_]
        for m_ in range(223, -1, -1):
            S = (S << 8) + int(row[m_])
        assert S < (1 << 1792)
        w = [(S >> (32 * i)) & M32 for i in range(56)]
        x = (float(w[55]) * 4294967296.0 + float(w[54])) * 4294967296.0 + float(w[53])
        kd = x * rq - 1.0 / 1024
        k = int(kd) if kd > 0 else 0
        R = S - k * q
        if not (0 <= R < 2 * q):
            kerr += 1
        if R >= q:
            R -= q
        if R != expect[c_]:
            bad += 1
            if bad < 5:
                print("mismatch", c_)
    print(f"CRT check: {bad} bad of {N}, k-range errors {kerr}  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
