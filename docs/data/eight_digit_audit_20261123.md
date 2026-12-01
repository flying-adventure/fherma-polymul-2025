## Verdict

**The weighted algebra and 16-prime all-input CRT margin check out. The no-HI restoration also works for the specific 16-prime basis matching your stated ratio.**

Two important qualifications:

1. The three flag columns fit **byte-start logical windows**, not necessarily physically aligned source windows.
2. Shifted/reduced CRT constants are sparse-positioned quantities, not uniformly small-magnitude 480-bit integers. Rank signs, \(C_{\rm fix}\), wrapping and actual MMA tiles must be counted.

No GPU-speed or novelty claim follows.

---

## 1. Carry-free digits and weighted convolution

The widths are

\[
w=[219,218,219,218,218,219,218,218].
\]

Writing \(a=\sum r_i2^{e_i}\), your definition gives

\[
\sum d_i2^{e_i}
=a+\delta s_7-s_7\,2^{1747}
=a-q s_7.
\]

All internal carry terms cancel. Thus the representation is exact modulo \(q\).

The bounds

\[
D_0=2^{218}+\delta,\qquad D_i=2^{w_i-1}\quad(i>0)
\]

are safe. Adding the previous flag can reach the positive half-radix endpoint; it does not exceed it.

For \(k=(i+j)\bmod8\), define

\[
\epsilon_{ij}=e_i+e_j-e_k-1747\lfloor(i+j)/8\rfloor.
\]

Exact enumeration confirms **every \(\epsilon_{ij}\) is 0 or 1**. Hence

\[
C_k=\sum_{i+j\bmod8=k}
2^{\epsilon_{ij}}\delta^{\mathrm{wrap}}
(d_i\star_-d_j)
\]

is the correct folded coefficient, and

\[
H_k=N\sum_{i+j\bmod8=k}
2^{\epsilon_{ij}}\delta^{\mathrm{wrap}}D_iD_j
\]

is an all-input bound. There are \(N\), not \(2N\), terms in each negacyclic convolution coefficient.

I independently obtain:

```text
log2 Hk:
477.66888486256846
476.7944157671889
476.79441584155984
475.7944159159307
475.7944160150918
475.20945396059585
473.2094552992704
454.32192809488737
```

So your maximum is confirmed.

---

## 2. Exact prime basis and deterministic HPS margin

Your ratio matches the following largest 16 friendly primes:

```text
1073479681 1071513601 1070727169 1068236801
1065484289 1064697857 1062862849 1062469633
1060765697 1056440321 1056178177 1055260673
1054212097 1053818881 1052508161 1051721729
```

For this list,

\[
\log_2M=479.72989006546413,\qquad
H_{\max}/M\approx0.23964899535814.
\]

This is **not** the first 16 primes of the earlier \(\gamma\)-splitting basis. Fix the actual prime list as part of the design.

Suppose the CRT preconditioning gives

\[
y_\ell\equiv C_k(M/p_\ell)^{-1}\pmod{p_\ell},
\qquad 0\le y_\ell<4p_\ell.
\]

Then, with

\[
S=\sum y_\ell(M/p_\ell),\qquad
z=S/M=\sum y_\ell/p_\ell,
\]

we have

\[
S=C_k+rM,\qquad z=r+C_k/M.
\]

Thus nearest-integer selection recovers \(r\) whenever

\[
|\widehat z-z|+H_{\max}/M<1/2.
\]

Your floating envelope evaluates to

\[
64[(1+u)^{20}-1]
\approx0.00007629398852.
\]

Consequently,

\[
|\widehat z-r|
<0.23972528935<1/2,
\]

leaving approximately **0.26027471065** of margin.

This is an **all-input argument**, not an empirical HPS assumption.

### Assumptions behind the floating envelope

The 20-factor allowance is sufficient for an unsigned integer-to-FP32 conversion, a reciprocal with relative error at most \(2u\), rounded multiplication, and at most 16 summation roundings. Contributions are nonnegative and \(z<64\); there is no dangerous underflow/overflow.

It must apply to the actual reciprocal and accumulation implementation. In particular:

- Convert \(y_\ell\) as **unsigned**, since it may exceed \(2^{31}-1\).
- The \(y_\ell\) used in \(z\) must be the same preconditioned values used in \(S\).
- Regenerate \(M\), CRT coefficients, normalization and preconditioners for this basis.

The old 17-prime byte-window result concerns another representation and does not invalidate this bound.

---

## 3. Flags and byte windows: conditional, not automatically aligned

For source windows starting at byte \(\lfloor e_i/8\rfloor\), the required lengths are

```text
28 28 28 28 28 28 29 28 bytes.
```

Therefore three flag columns fit in each **logical 32-byte tile**.

The weights

\[
2^{8j-\mathrm{bitoffset}}\pmod p
\]

are correct, including negative exponents because \(p\) is odd. But first/last boundary bytes must be masked: inverse powers of two do not remove neighboring-digit bits.

The flag columns must implement the complete correction:

- current flag: \(-2^{w_i}s_i\);
- previous flag: \(+s_{i-1}\);
- digit-zero top correction: \(+\delta s_7\).

Unused columns must actually be overwritten or have zero weights.

### Alignment caveat

If the source starts are instead rounded down to **four-byte alignment**, the spans become

```text
28 31 30 30 29 28 32 31 bytes.
```

Digit 6 then has **no spare columns**. A 32-byte-aligned source start is more restrictive still.

So “three spare columns” is valid for compact byte-start extraction into aligned logical tiles. It is not established for aligned raw source loads. Any gather, masking or repacking needed to achieve that layout belongs in the cost. Safe end-of-coefficient loads also need checking.

---

## 4. Common radix and output restoration

Let \(R=2^{219}\) and

\[
t_i=219i-e_i=[0,0,1,1,2,3,3,4].
\]

Precondition input digit \(i\) by \(2^{-t_i}\pmod p\). Since

\[
R^8=2^{1752}\equiv32\delta\pmod q,
\]

use the quotient \(Y^8-32\delta\).

Restoring output \(k\) by \(2^{t_k}\) gives coefficient weight

\[
2^{t_k-t_i-t_j+5\,\mathrm{wrap}}\delta^{\mathrm{wrap}}
=
2^{\epsilon_{ij}}\delta^{\mathrm{wrap}},
\]

exactly matching the unequal-width construction.

**All flag corrections must be preconditioned too**, not merely the raw-byte weights.

Restore the residues before applying the existing HPS rank formula, unless both the CRT weights **and** fractional calculation are redesigned consistently. Folding the scale into \(E\) alone is not sufficient.

### No-HI restoration proof

Set \(Q=2^{30}\). For \(a\in[0,4p)\), \(0\le t\le4\),

\[
k=\left\lfloor a2^t/Q\right\rfloor=a\gg(30-t).
\]

Write \(a2^t=kQ+\ell\), \(0\le\ell<Q\). Then

\[
r=a2^t-kp=\ell+k(Q-p)\ge0.
\]

Also \(k\le63\), so

\[
r\le Q-1+63(Q-p).
\]

A sufficient uniform condition for \(r<4p\) is

\[
67p>64Q-1.
\]

It holds for the smallest selected prime \(p=1051721729\), with positive margin

\[
67p-64Q+1=1{,}745{,}879{,}108.
\]

Therefore it holds for all 16 primes. In particular,

\[
r<4p<2^{32},\qquad r\equiv a2^t\pmod p.
\]

Thus unsigned-32 arithmetic can implement

```cpp
uint32_t k = a >> (30 - t);
uint32_t r = (a << t) - k * p;
```

using the low product only. Intermediate wraparound is harmless because the true final \(r\) is within unsigned-32 range. For \(t=0\), simply return `a`.

**This is basis-specific.** It fails for some smaller friendly primes, including members of the earlier splitting basis.

---

## 5. CRT weights, rank rows and missing range costs

The exact reconstruction identity is

\[
\sum_k2^{e_k}C_k
=
\sum_{k,\ell} y_{k,\ell}(M/p_\ell)2^{e_k}
-
M\sum_k r_k2^{e_k}.
\]

The rank term cannot be omitted.

Here \(M/p_\ell\) is about **450 bits** before shifting. Multiplication by a 32-bit \(y\), accumulation and \(q\)-wrapping add width/carry requirements.

Moreover,

\[
(M/p_\ell)2^{e_k}\bmod q
\]

can have numerical bit length near 1747 even when its nonzero regions are narrow. For large \(e_k\), wrapping produces separated high and low regions through \(2^{1747}\equiv\delta\).

Therefore:

- Count actual sparse byte regions and occupied MMA tiles.
- Do not equate sparsity with a 480-bit numerical magnitude.
- A negative rank coefficient represented as \(q-M2^{e_k}\) may become dense.
- Biased positive rank bytes require the exact matching \(C_{\rm fix}\), which may itself be dense.

Since \(z\in[0,64)\), the recovered CRT rank lies in \(0\ldots64\), so one unsigned byte per output suffices. Eight rank bytes plus \(C_{\rm fix}\) are real additional work.

### Pointwise accumulator bounds

Do not carry the output laziness backward into unchecked raw accumulation:

- Eight canonical products sum to \(<8p^2<2^{63}\).
- Eight products of \([0,4p)\) operands can exceed 64 bits.
- Multiplying raw products by \(\delta\), \(2\delta\), or \(32\delta\) can exceed 64 bits.

Canonicalization, preweighted operands, staged reductions, or a separately proved accumulator/REDC schedule are required. Their costs remain part of the design.

---

## Final status

The arithmetic supports:

- the carry-free unequal-width representation;
- the stated \(H_{\max}\);
- deterministic 16-prime nearest-rank reconstruction;
- the common-radix preconditioning;
- no-HI output restoration for the **specified prime list**.

The unresolved implementation gates are byte-window alignment, masks/flags, complete preconditioning, pointwise accumulator ranges, signed rank constants, sparse CRT placement and actual tiled work.

The stated counts remain:

- physical padded transforms: **128 versus 128**;
- true transform work: **128 versus 124**;
- raw pointwise products: **1024 versus 496**.

Consequently, neither the reduced conversion width nor smaller CRT basis establishes a speedup. No GPU measurement or submission is claimed.