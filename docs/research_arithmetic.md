> **검증 후 정정 (2026-11-20)** — 이 보고서는 조사 에이전트가 쓴 원문이고, 아래 두 항목은 실제 코드와 대조한 결과 그대로 성립하지 않는다. 자세한 수치는 `docs/experiment_log.md` 참고.
>
> 1. **4번 "넷째 출력 자릿수는 소수 30개로 충분" — 성립하지 않음.** 893비트는 모든 자릿수가 437비트라는 가정이다. 실제 코드의 자릿수 창(시프트 0, 3, 6, 1 포함)으로 계산하면 요구치가 2^903.04이고 소수 30개의 곱은 2^899.07이라 3.97비트 부족하다. 자릿수별로 소수 집합을 달리하면 보정 곱도 추가로 든다.
> 2. **2번 Winograd "변환 곱셈 12.5% 감소" — 곱셈 수는 맞지만 순이득이 아님.** 32비트 범위를 지키려면 묶음당 조건부 뺄셈 3번과 덧셈·뺄셈 2번이 더 든다. 8점 묶음 구현(`exp-winograd8`)은 k_f2 명령 수가 3,760에서 3,864로 늘었다.
>
> 5번(정방향·역방향 회전인자 대칭)은 `exp-mirror`로 구현해 측정했고 0.43 ms 손해였다.

# Arithmetic-saving literature report

**Bottom line:** I found two substantive leads beyond the excluded techniques:

1. **Winograd radix-16 kernels:** a verified reduction from **8 to 7 constant modular multiplications per point per negacyclic transform**, at the cost of **2.5 additional additions/subtractions per point**.
2. **Product-tree positional CRT:** potentially **420 versus 899 full 32×32-bit products per reconstructed coefficient**, compared with a flat cofactor sum. This trades multiplications for substantially more additions and is **not a demonstrated GPU speedup**.

There is also a small, independently derived mixed-basis optimization: the highest folded digit can use **30 rather than 31 reconstruction primes**, provided their product is sufficiently large.

I did **not** verify an applicable Plantard or 2023–2026 GPU butterfly using fewer than Shoup’s **1 high + 2 low 32-bit products** for a complete constant modular multiplication.

## Counting conventions

I distinguish:

- **H/L:** high/low half of a 32×32-bit multiplication.
- **MM:** one modular field multiplication, including multiplication by an arbitrary constant.
- **Full product:** a 32×32→64-bit integer product. On hardware exposing separate high/low instructions, this is not one instruction.
- **Derived:** my parameter-specific calculation, not a performance claim from a paper.

For your merged radix-2 transforms:

\[
\frac{N}{2}\log_2N=524288=8N
\]

twiddle-multiplication positions per transform. Thus, per polynomial product:

\[
31\cdot12\cdot8N=195035136
\]

twiddle positions, plus

\[
31\cdot16N=32505856
\]

schoolbook pointwise products.

The simplified comparison denominator is therefore

\[
31(96+16)N=3472N
\]

field multiplications. It excludes CRT, conversion, folding, normalization conventions and extra constant products in the digit convolution. Percentages below are **not end-to-end runtime predictions**.

---

## 1. Plantard constant multiplication

### Sources

- **Thomas Plantard.** “Efficient Word Size Modular Arithmetic.” *IEEE Transactions on Emerging Topics in Computing* **9**(3), 1506–1518, 2021. [DOI](https://doi.org/10.1109/TETC.2021.3073475), [author PDF](https://thomas-plantard.github.io/pdf/Plantard21.pdf). Algorithms 8 and 11; Remark 5.
- **Junhao Huang, Jipeng Zhang, Haosong Zhao, Zhe Liu, Ray C. C. Cheung, Çetin Kaya Koç, Donglong Chen.** “Improved Plantard Arithmetic for Lattice-based Cryptography.” *TCHES* **2022**(4), 614–636. [DOI](https://doi.org/10.46586/tches.v2022.i4.614-636), [corrected author PDF](https://junhaohuang.github.io/assets/paper/TCHES2022.pdf).
- **Junhao Huang, Haosong Zhao, Jipeng Zhang, Wangchen Dai, Lu Zhou, Ray C. C. Cheung, Çetin Kaya Koç, Donglong Chen.** “Yet Another Improvement of Plantard Arithmetic for Faster Kyber on Low-End 32-bit IoT Devices.” *IEEE TIFS* **19**, 3800–3813, 2024. [DOI](https://doi.org/10.1109/TIFS.2024.3371369), [PDF](https://cetinkayakoc.net/docs/j92.pdf).

### Formula and constant-operand specialization

Writing Plantard’s Algorithm 8 with \(\beta=2^n\):

\[
R=p^{-1}\bmod\beta^2,
\]

\[
C=
\left\lfloor
\frac{
\left(
\left\lfloor\frac{ABR\bmod\beta^2}{\beta}\right\rfloor+1
\right)p
}{\beta}
\right\rfloor.
\]

Its final correction is \(C=p\Rightarrow C=0\), and its result is

\[
C\equiv AB(-\beta^{-2})\pmod p,
\]

**not** ordinary \(AB\bmod p\). The original conditions are odd \(p\), \(0\le A,B\le p\), and

\[
p<\frac{\beta}{\phi},\qquad \phi=\frac{1+\sqrt5}{2}.
\]

These are the formula and bounds in Algorithm 8 and Theorem 1; Remark 5 precomputes the constant operand together with \(R\).

For an ordinary twiddle \(\zeta\), choose

\[
b=(-\beta^2\zeta)\bmod p,\qquad K=bp^{-1}\bmod\beta^2.
\]

Write \(K=K_0+\beta K_1\). The useful middle word is

\[
h=\operatorname{hi}(aK_0)+\operatorname{lo}(aK_1)\pmod\beta,
\]

followed by

\[
C=\left\lfloor\frac{(h+1)p}{\beta}\right\rfloor.
\]

**32-bit count, derived from this limb decomposition:**

- Plantard: **2H + 1L**.
- Shoup: **1H + 2L**.

Both require three half-products. Plantard replaces a low product with a generally more expensive high product.

### Word-size trap

The original paper’s machine word is **\(2n\) bits**:

- A single wrapping **32-bit** machine multiplication means \(n=16\), hence \(p<40503.48\).
- Taking \(n=32\) permits \(p<2654435769.50\), but requires the relevant portion of a **32-by-64-bit** multiplication. It is not two ordinary 32-bit multiplications.

### Improved signed version

The corrected signed algorithm uses a signed representative \(s\) of \(abp^{-1}\bmod\beta^2\), \(h=\lfloor s/\beta\rfloor\), and

\[
r=\left\lfloor\frac{(h+2^\alpha)p}{\beta}\right\rfloor,
\qquad
r\equiv ab(-\beta^{-2})\pmod p.
\]

Its conditions include

\[
\alpha>0,\qquad p<2^{l-\alpha-1},\qquad \beta=2^l.
\]

Thus \(l=32,\alpha=1\) permits your strictly 30-bit primes. The corrected output interval is

\[
-\frac{p+1}{2}\le r<\frac p2.
\]

The two-instruction Cortex-M4 implementation uses **\(l=16\)** and specialized halfword multiply instructions. It does not establish a two-instruction \(l=32\) GPU implementation. The 2024 improvement principally broadens the admissible product range:

\[
ab\in[p\beta-p\beta2^\alpha,\ \beta^2-p\beta2^\alpha).
\]

The newer range analysis improves lazy-range flexibility, not the number of required multiplication halves.

**Assessment:** mathematically applicable with careful signed/range handling, but **0% multiplication-count saving versus your Shoup baseline**. Do not transplant the halfword instruction count to 30-bit coefficients.

---

## 2. Radix-4, split-radix and genuinely multiplication-saving higher radix

### Ordinary radix-4: no saving against your baseline

**Xiangren Chen, Bohan Yang, Shouyi Yin, Shaojun Wei, Leibo Liu.** “CFNTT: Scalable Radix-2/4 NTT Multiplication Architecture with an Efficient Conflict-free Memory Mapping Scheme.” *TCHES* **2022**(1), 94–126. [DOI](https://doi.org/10.46586/tches.v2022.i1.94-126). Equations 11, 22 and 25; Algorithms 2 and 5.

With \(t=\psi^{2k+1}\), \(i=\psi^{N/2}\), the merged weighted radix-4 butterfly is

\[
\begin{pmatrix}
1&1&1&1\\
1&i&-1&-i\\
1&-1&1&-1\\
1&-i&-1&i
\end{pmatrix}
\begin{pmatrix}
F_0\\tF_1\\t^2F_2\\t^3F_3
\end{pmatrix}.
\]

Sharing \(i(tF_1-t^3F_3)\) gives:

- Three external twiddle multiplications.
- **One paid multiplication by \(i\)**.
- Four additions and four subtractions.

Consequently,

\[
4\frac N4\log_4N=8N
\]

MMs per transform: **exactly the merged radix-2 count**.

CFNTT’s body reports a local optimization from **five to four MMs**, not a reduction below efficient radix-2. Complex-FFT counts treating multiplication by \(i\) as free are inapplicable over arbitrary prime fields.

Likewise, ordinary split-radix does not establish a saving when the fourth-root products are charged. The corresponding weighted recurrence

\[
T(n)=T(n/2)+2T(n/4)+3n/4
\]

with \(T(1)=0,T(2)=1\) gives \(T(n)=n\log_2n/2\).

### Positive result: Winograd kernels

**Mateusz Raciborski, Aleksandr Cariow.** “On the Derivation of Winograd-Type DFT Algorithms for Input Sequences Whose Length Is a Power of Two.” *Electronics* **11**, 1342, 2022. [DOI](https://doi.org/10.3390/electronics11091342), [PDF](https://mdpi-res.com/d_attachment/electronics/electronics-11-01342/article_deploy/electronics-11-01342.pdf).

**Carol Danvers.** “NTT Mini: Exploring Winograd’s Heuristic for Faster NTT.” Ingonyama technical note, undated PDF, indexed as 2022. [PDF](https://cdn.prod.website-files.com/63970f25aa7b42e284492d52/68418fe101729c59fb8cb1aa_Winograd_fft.pdf), [implementation](https://github.com/ingonyama-zk/ntt_winograd). **The PDF itself does not verify its publication date.**

Raciborski–Cariow Equation 18 factors the 16-point DFT into permutations, sparse addition/subtraction maps and one diagonal:

\[
F_{16}=A_{\rm out}D_{18}A_{\rm in}.
\]

The diagonal has five unit entries, three entries \(-i\), and ten other nontrivial entries. Therefore the **finite-field** count is

\[
18-5=\boxed{13\text{ MMs}},
\]

including all three fourth-root multiplications, plus **74 additions/subtractions**.

Danvers explicitly reports 13 finite-field multiplications versus 17 for the conventional cyclic 16-point kernel. Raciborski–Cariow’s printed “10 multiplications” omits the three \(-i\) products, which must be restored here.

**Published typo:** the printed expression for \(\phi_{13}\) on page 12 conflicts with the preceding factorization. The consistent expression is

\[
-\frac{(b_{16}+h_{16})+(d_{16}+f_{16})}{2}.
\]

This comes from \(j_{22}\) on page 11, not the erroneous difference on page 12.

### Exact full-length counts, derived and checked

For a weighted radix-\(r\) layer, count \(r-1\) external factors plus the cyclic kernel cost \(\mu_r\).

- **Radix-8 Winograd:** \(\mu_8=4\).
  \[
  5\frac N8(7+4)+\frac N2
  =7.375N=483328.
  \]
  **7.8125% fewer transform MMs.**

- **Radix-16 Winograd:** \(\mu_{16}=13\).
  \[
  4\frac N{16}(15+13)
  =\boxed{7N=458752}.
  \]
  **12.5% fewer transform MMs.**

- **Radix-32 Winograd:** \(\mu_{32}=40\).
  \[
  3\frac N{32}(31+40)+\frac N2
  =7.15625N=468992.
  \]
  **10.546875% fewer transform MMs.**

The radix-16 addition count is

\[
4\frac N{16}\cdot74=18.5N,
\]

versus \(16N\) for radix-2: **15.625% more additions/subtractions**.

I checked the corrected finite-field kernel on all 16 basis vectors, then composed a full \(N=65536\) weighted transform and compared every output with radix-2.

For a normalized inverse, an explicit safe count is **\(7N+1\)**: cyclic inverse \(6N+1\), followed by \(N\) combined untwist/normalization products. The analogous radix-2 count is \(8N+1\).

**Application here:** all your primes support the required roots. Across 12 transforms and 31 primes, this saves approximately

\[
31\cdot12N=\boxed{24379392}
\]

MMs per product, or **3,120,562,176 across 128 products**.

Under the simplified transform-plus-pointwise denominator, the saving is approximately **10.71%**. Register pressure, extra reductions and additions still need implementation measurement.

---

## 3. Multipoint Kronecker substitution and evaluation tricks

### Sources

**David Harvey.** “Faster polynomial multiplication via multipoint Kronecker substitution.” *Journal of Symbolic Computation* **44**, 1502–1510, 2009. [DOI](https://doi.org/10.1016/j.jsc.2009.05.004), [full text](https://arxiv.org/html/0712.4046), Propositions 5, 6, 8 and 10.

**Joppe W. Bos, Joost Renes, Christine van Vredendaal.** “Post-Quantum Cryptography with Contemporary Co-Processors: Beyond Kronecker, Schönhage-Strassen & Nussbaumer.” *USENIX Security 2022*, 3683–3697. [Paper and publication record](https://www.usenix.org/conference/usenixsecurity22/presentation/bos).

### Harvey’s actual reduction

Let input coefficients have at most \(b\) bits, length \(L\), and

\[
z=2b+\lceil\log_2L\rceil.
\]

The reductions use:

- One integer product, spacing \(z\).
- Two integer products, spacing \(\lceil z/2\rceil\), using reciprocal or negated evaluations.
- Four integer products, spacing \(\lceil z/4\rceil\), at
  \[
  \pm2^s,\quad\pm2^{-s}.
  \]

Reciprocal evaluations are normalized by coefficient reversal. For negated evaluations,

\[
h_{\rm even}(x^2)=\frac{h(x)+h(-x)}2,
\]

\[
xh_{\rm odd}(x^2)=\frac{h(x)-h(-x)}2.
\]

The four-point method replaces \(M(B)\) by approximately \(4M(B/4)\), plus linear packing, carry-management and unpacking work. It does not replace four polynomial products by one word-sized modular product.

For your unsplit coefficients, \(b=1747,L=65536\):

\[
z=3510,\qquad s=3510,\ 1755,\ 878.
\]

The corresponding maximum positive operand lengths are approximately:

- **230,029,597 bits**, one product.
- **115,015,672 bits**, two products.
- **57,541,478 bits**, four products.

The last includes an overlap carry bit beyond the nominal length in Proposition 10.

### Why this does not directly reduce your NTT count

The recovery depends on **positional bits and carries**. After reduction to a 30-bit field, overlapping packed coefficients cannot be separated that way.

Applied at one spectral slot to four canonical 30-bit residues, ordinary KS needs roughly a **216-bit integer multiplication**; the two-/four-point versions need approximately **two 123-bit** or **four 78-bit** integer multiplications. These are not substitutes of equal cost for 30-bit field products.

Kronecker+ performs \(t\) products modulo

\[
2^{\ell n/t}+1,\qquad t\mid n,\quad t\mid\ell.
\]

Taking \(\ell=3512,t=4\) gives four modular products with **57,540,609-bit moduli**, plus the small transform’s large-integer additions, shifts and scaling. Its reported coprocessor speedups concern Saber, not this RNS pipeline. The published 2.8× and 1.7× comparisons are against ordinary KS and Harvey’s negated-evaluation method on that platform.

**Assessment:** useful when delegating enormous integer products to an existing optimized multiplier. **No verified transform-count or arithmetic saving versus your pipeline.** The newer coprocessor construction also overlaps the already excluded Schönhage–Strassen/Nussbaumer direction.

---

## 4. TFT, asymmetric forward RNS and unequal output bases

### Sources

- **Joris van der Hoeven.** “The truncated Fourier transform and applications.” *ISSAC 2004*, 290–296. [DOI](https://doi.org/10.1145/1005285.1005327).
- **David Harvey.** “A cache-friendly truncated FFT.” *Theoretical Computer Science* **410**, 2649–2658, 2009. [DOI](https://doi.org/10.1016/j.tcs.2009.03.014), [full text](https://arxiv.org/html/0810.3203v1).
- **Johannes Mono, Tim Güneysu.** “A New Perspective on Key Switching for BGV-like Schemes.” *TCHES* **2025**(4), 763–794. [DOI](https://doi.org/10.46586/tches.v2025.i4.763-794), pp. 769–770.

### TFT: coefficient width is not transform truncation

TFT exploits known zero **positions** and/or unneeded outputs. Your polynomials have all \(N\) positions potentially nonzero, and all \(N\) outputs are required.

Thus the TFT parameters are

\[
z=n=L=65536,
\]

which reduces to the full transform. Shorter coefficient bit lengths do not create the zero tail exploited by TFT.

**Saving here: 0%.**

### Fifteen forward primes cannot simply be extended slotwise

Fifteen sufficiently large 30-bit primes encode a 437-bit input coefficient. But an NTT evaluation is a residue of a root-weighted sum, not a bounded 437-bit integer.

CRT extension at a frequency slot reconstructs an integer representative of that slot’s old residues. It does **not** compute the evaluation at the new prime’s root.

Mono–Güneysu explicitly place fast base extension in the coefficient domain because it interacts between RNS primes.

If you retain the original coefficients:

- Old-prime forwards: \(8\cdot15=120\).
- New-prime forwards: \(8\cdot16=128\).
- Total: **248**, unchanged.

If the original coefficients are discarded, straightforward coefficient recovery adds old-prime inverse transforms.

This rules out ordinary slotwise base extension, **not every conceivable global algorithm using all spectral data**.

### Genuine small saving: unequal output CRT bases

This is a **parameter-specific derivation**, not a newly found literature claim.

Let

\[
B=2^{437},\qquad \kappa=2\delta=19398654,
\qquad B^4\equiv\kappa\pmod q.
\]

For canonical inputs, set

\[
D_0=D_1=D_2=B-1,\qquad D_3=2^{436}-1.
\]

A safe bound for folded output digit \(j\) is

\[
H_j=
N\!\!\sum_{\substack{0\le a,b<4\\a+b\equiv j\pmod4}}
D_aD_b\,\kappa^{[a+b\ge4]}.
\]

The bit lengths of \(2H_j\) are

\[
\boxed{917,\ 916,\ 914,\ 893}.
\]

The 30 largest admissible 30-bit primes have

\[
\log_2P_{30}=899.073778.
\]

Therefore the fourth output needs only 30 such primes, whereas the other three need 31:

- **248 forward + 123 inverse = 371 transforms**, instead of 372.
- **32,243,712** pointwise input-pair products, instead of 32,505,856.
- **0.2688% fewer transforms**.
- Approximately **0.3456% fewer field multiplications** in the simplified model.

All eight inputs are still needed at the last prime. Only one inverse and four pointwise products per slot are omitted.

**Constraint:** verify the actual 30-prime subset product. “Thirty 30-bit primes” alone does not guarantee the required range.

---

## 5. Forward/inverse twiddle reuse and symmetry

### Source

**Chen et al., CFNTT**, cited in item 2. Equation 25 and Algorithm 5 explicitly use

\[
\boxed{\psi^{-e}=-\psi^{N-e}},
\qquad \psi^N=-1.
\]

### What it saves

For \(1\le e<N\), the inverse twiddle is the negation of a forward-table entry. Handle \(e=0\) separately as 1.

For the usual bit-reversed stage table, reflecting the stage-local index \(k\mapsto m-1-k\) maps the exponent to \(N-e\). CFNTT uses this to reuse twiddles between forward and inverse transforms.

For a nonzero canonical Shoup constant \(w\), the corresponding precomputation obeys the derived identity

\[
\left\lfloor\frac{\beta(p-w)}p\right\rfloor
=
\beta-1-
\left\lfloor\frac{\beta w}p\right\rfloor.
\]

Alternatively, keep the original constant multiplication and absorb the sign through subtraction order.

**Assessment:**

- Up to **50% less combined forward-plus-inverse table storage** if otherwise maintaining two tables.
- **0% fewer butterfly multiplications.**
- It does **not** halve one forward table indexed by \(0,\ldots,N-1\).
- It can eliminate duplicate setup/generation work, but not the dynamic generation required by every arbitrary on-the-fly schedule.

This is a published identity and implementation technique, not a new arithmetic-count reduction.

---

## 6. RNS-to-positional reconstruction and the pseudo-Mersenne target

### 6.1 Why RNS Montgomery is not an inexpensive exit here

The standard identities are

\[
u=(-Tq^{-1})\bmod P,\qquad
z=\frac{T+uq}{P},
\]

so

\[
z\equiv TP^{-1}\pmod q.
\]

They avoid division by \(q\), but require suitable RNS ranges, generally another base or cross-channel work, and yield a Montgomery-scaled result.

Your 31-prime product is roughly **930 bits**, much smaller than the **1747-bit target modulus**. It is sufficient because each folded digit product is bounded, not because it represents arbitrary residues modulo \(q\).

#### Bajard–Imbert and Kawamura

- **Jean-Claude Bajard, Laurent Imbert.** “A Full RNS Implementation of RSA.” *IEEE Transactions on Computers* **53**(6), 769–774, 2004. [PDF](https://webusers.imj-prg.fr/~jean-claude.bajard/MesPublis/IEEEtc2004.pdf).
- **Shinichi Kawamura, Masanobu Koike, Fumihiko Sano, Atsushi Shimbo.** “Cox-Rower Architecture for Fast Parallel Montgomery Multiplication.” *EUROCRYPT 2000*, LNCS 1807, 523–538. [Author publication record](https://www.cpsec.aist.go.jp/institute/member/kawamura/index_en.html).

Bajard–Imbert Table 1 counts \(2k^2+8k\) small modular multiplications for its full RNS Montgomery multiply, versus \(2k^2+9k\) for the compared Kawamura construction.

At \(k=59\), these are **7,434 and 7,493**, respectively. These are complete RNS Montgomery multiplications, **not positional-exit counts**.

BI’s reusable range conditions include

\[
P>(k+2)^2q,\qquad P'>(k+2)q.
\]

Thus 59 primes is only a lower bound for 30-bit channels; the selected bases still require checking.

#### Shenoy–Kumaresan

**A. P. Shenoy, R. Kumaresan.** “Fast Base Extension Using a Redundant Modulus in RNS.” *IEEE Transactions on Computers* **38**(2), 292–297, 1989. [DOI](https://doi.org/10.1109/12.16508).

With

\[
P_i=P/p_i,\qquad t_i=[x_iP_i^{-1}]_{p_i},
\]

an independent redundant residue \(x_e\) determines rank through

\[
\alpha=
\left[
\left(\sum_i t_i(P_i\bmod e)-x_e\right)P^{-1}
\right]_e.
\]

This formula is verified in BI Algorithm 3; **I did not verify the original paywalled 1989 algorithm pages**.

For 31 channels, beyond normalization, charge **32 generic auxiliary-modulus products**, then **32 per small target channel**. A power-of-two redundant modulus makes these cheaper, not literally free. Direct centered reconstruction with nonnegative \(t_i\) requires rank range through 31, hence \(e\ge32\), plus coprimality.

**Problem:** \(x_e\) must be independently correct. Rank correction does not itself produce positional limbs.

#### A relevant 2014 refinement

**Jean-Claude Bajard, Nabil Merkiche.** “Double Level Montgomery Cox-Rower Architecture, New Bounds.” *CARDIS 2014*. [Author PDF](https://webusers.imj-prg.fr/~jean-claude.bajard/MesPublis/CARDIS2014.pdf).

It refines truncated rank estimation under explicit approximation-error and input-range conditions. It does **not** remove the positional cofactor computation. Replacing an already cheap HPS floating correction offers no established major saving here.

### 6.2 Single-base RNS: recent, but not a single-step exit

**Shinichi Kawamura, Yuichi Komano, Daisuke Fujimoto.** “Improvement of a Montgomery Multiplication Algorithm in Single-Base Residue Number System.” *IEICE Transactions on Fundamentals* **E109-A**(9), 1483–1498, 2026. [DOI](https://doi.org/10.1587/transfun.2025DMP0006), [PDF](https://www.jstage.jst.go.jp/article/transfun/E109.A/9/E109.A_2025DMP0006/_pdf/-char/en).

Its leading generic multiplication cost is approximately \(3k^2\), trading arithmetic for parallelism. Theorem 1 requires, among other conditions,

\[
9q<P,\qquad
\sum_i(2^r-p_i)<2^{r-1}.
\]

Its positional exit performs **\(k\) sequential extensions** to \(m_0=2^r\):

\[
Z_l=
\left[\sum_j A_jP_j-\gamma_AP\right]_{2^r},
\]

\[
A_i\leftarrow
\left[(A_i-Z_lP_i^{-1})2^{-r}\right]_{p_i}.
\]

Section 5.4 explicitly separates this repeated positional conversion from the single-base Montgomery arithmetic.

Instantiating just the exit with 31 channels gives **992 low-word products plus 1,860 small modular products**, excluding rank, normalization and repacking.

**Assessment:** no arithmetic-saving exit established for this problem.

### 6.3 Positive lead: reconstruct positionally with a product tree

Sources:

- **D. J. Bernstein.** “Fast multiplication and its applications.” *MSRI Publications* **44**, 325–384, 2008, §§13.2, 13.4–13.5. [PDF](https://library.slmath.org/books/Book44/files/10bern.pdf).
- **The FLINT team.** “Multimodular reduction and Chinese remaindering.” *FLINT 3.7.0-dev documentation*, 2026. [Algorithm 2 and Proposition 2](https://flintlib.org/doc/algorithms/integers/multimodular-reduction.html).
- **GMP manual**, “Karatsuba Multiplication.” [Difference-form implementation](https://gmplib.org/manual/Karatsuba-Multiplication).

Keep your usual normalized residues \(t_i\). Precompute subtree products and combine

\[
H=H_LP_R+H_RP_L.
\]

The invariant is

\[
\frac{H_U}{P_U}=\sum_{i\in U}\frac{t_i}{p_i}.
\]

Therefore the root is the exact integer

\[
S=\sum_i t_iP_i,
\]

not merely an RNS representation. Recover the centered coefficient by

\[
x=S-\operatorname{round}(S/P)P.
\]

FLINT documents this unreduced CRT tree, its small final quotient and its use of grouped word-sized leaves.

**Derived 32-bit counts for your 31 primes:**

A flat cofactor sum uses the padded budget

\[
31\left\lceil\frac{900}{32}\right\rceil
=\boxed{899}
\]

full 32×32-bit products.

Pad the tree to 32 leaves with \(0/1\). Use difference-form integer Karatsuba for each internal constant product. Level totals are

\[
32+48+72+108+162=422.
\]

Omitting the two dummy bottom products gives

\[
\boxed{420},
\]

or **53.3% fewer full products in this reconstruction substep**.

This is **integer multiplication inside CRT**, not the excluded Karatsuba in the four-digit convolution.

Important qualifications:

- The same 31 modular normalizations remain.
- A straightforward schedule adds **2,614 limb add/subtract-with-carry positions** and up to **262 limb comparisons**, excluding final correction.
- Schoolbook cutoffs at widths 2, 4 or 8 yield **550, 702 or 862** full products instead.
- Simply pairing primes with schoolbook arithmetic gives
  \[
  30+15\cdot2\cdot28+29=899:
  \]
  **no 32-bit multiplication saving**.
- The 420 count is my derivation, not a published benchmark. Small-size Karatsuba overhead may erase the runtime gain.

### 6.4 The target fold is already cheap

For \(q=2^{1747}-\delta\),

\[
z=z_{\rm lo}+2^{1747}z_{\rm hi}
\equiv z_{\rm lo}+\delta z_{\rm hi}\pmod q.
\]

Each reconstructed digit coefficient is already much smaller than \(q\). There is no separate expensive reduction modulo \(q\) to eliminate at that point. The pseudo-Mersenne fold belongs after weighted recombination.

**Conclusion:** I found no verified pseudo-Mersenne-specific RNS exit beating your HPS approach directly. The product-tree opportunity is upstream of the existing fold.

---

## 7. Small special fields/rings and powers-of-two roots

### Exact prime supply

I exhaustively tested every candidate \(p=1+131072k<2^{31}\) by deterministic trial division.

The counts are:

- **1,586** admissible primes below \(2^{31}\).
- **822** below \(2^{30}\).
- **395 exactly 30-bit primes**, \(2^{29}\le p<2^{30}\).

“Tiny \(k\)” needs a convention. Using the canonical form

\[
p=k_{\rm odd}2^m+1,\qquad k_{\rm odd}\text{ odd},\quad m\ge17,
\]

there are:

- **9 primes with \(k_{\rm odd}\le16\)**.
- **114 with \(k_{\rm odd}\le256\)**.
- **No exactly 30-bit prime** in the first group.

The nine tiny-cofactor primes are

\[
786433,\ 1179649,\ 5767169,\ 7340033,\ 13631489,
\]
\[
23068673,\ 167772161,\ 469762049,\ 2013265921.
\]

Their combined product has only **221 bits**.

These are reproducible enumeration results, not counts copied from a paper.

### Shift-add reduction: applicable mechanism, but already excluded

For

\[
p=k2^m+1,
\]

one can replace a low product by

\[
\operatorname{lo}(tp)
=
\operatorname{lo}\bigl(t+(kt)2^m\bigr).
\]

For example, \(p=5\cdot2^{25}+1\) gives

\[
\operatorname{lo}(tp)
=
\operatorname{lo}\bigl(t+(t\ll25)+(t\ll27)\bigr).
\]

This can replace one Shoup low multiplication with shifts/additions. It is the **known special-prime mechanism**, not a new recommendation. The tiny-cofactor supply above cannot furnish 31 full-width channels.

A relevant primary implementation is:

**Michael B. Monagan and collaborators’ polynomial-multiplication work:** **Law et al.**, “A parallel implementation for polynomial multiplication modulo a prime,” *PASCO 2015*. [Author PDF](https://www.cecm.sfu.ca/CAG/papers/LawPasco2015.pdf). The paper lists several small-cofactor NTT primes. **I did not verify the complete author list from the retrieved metadata, so this citation is bibliographically incomplete.**

### Three primes where 2 itself has sufficient power-of-two order

Among the admissible primes below \(2^{31}\), exactly three have a pure power-of-two order of 2 at least \(2^{17}\):

\[
p=13631489,\quad \operatorname{ord}_p(2)=2^{19},
\]

\[
p=167772161,\quad \operatorname{ord}_p(2)=2^{24},
\]

\[
p=825753601,\quad \operatorname{ord}_p(2)=2^{17}.
\]

I verified both the full power returning 1 and the half power returning \(-1\).

**But this does not make every twiddle a one-word shift.** Exponents can be tens of thousands or millions. Multiplication by \(2^e\bmod p\) is cheap as a literal shift only when the shift and modular folding are cheap. Otherwise its precomputed residue is an ordinary constant.

Thus these primes do not establish a full-transform multiplication-free algorithm or a 31-prime family.

The obvious 32-bit Goldilocks analogue is composite:

\[
2^{32}-2^{16}+1
=
193\cdot22253377.
\]

### Fermat rings: a genuine recent paper, unfavorable arithmetic here

**Andrey Kim, Ahmet Can Mert, Anisha Mukherjee, Aikata Aikata, Maxim Deryabin, Sunmin Kwon, Hyung Chul Kang, Sujoy Sinha Roy.** “Exploring the Advantages and Challenges of Fermat NTT in FHE Acceleration.” *CRYPTO 2024*, LNCS 14922, 76–106. [DOI/full text](https://doi.org/10.1007/978-3-031-68382-4_3), [ePrint 2024/314](https://eprint.iacr.org/2024/314).

For \(P=2^w+1\), \(d\mid w\),

\[
\psi=2^{w/d},\qquad \psi^d=-1.
\]

Twiddle products become shifts **plus folding**. However:

- For \(65537=2^{16}+1\), the order of 2 is only **32**.
- The field has no primitive \(131072\)-nd root at all.
- Kim et al. instead use \(2^{128}+1\) and a padded **\(128\times128\times16\)** multivariate tensor for \(N=65536\).

Their Table 1 replaces 524,288 conventional butterfly positions by 2,359,296 multiplier-less positions: 4.5 times as many, with 129-bit rather than 30-bit arithmetic.

For an ordinary two-forward/one-inverse limb product, the tensor also has four times as many pointwise positions. Appendix A uses nine component multiplications of widths 32–34 bits per 129-bit variable product.

**Assessment:** removes generic twiddle multipliers but increases other arithmetic and widths. No net arithmetic saving established for your pipeline. The implemented method is distinct from Nussbaumer, which the paper separately discusses and credits with fewer additions/reductions.

Also relevant:

**Yile Xing, Guangyan Li, Zewen Ye, Ryan W. L. Luk, Donglong Chen, Hong Yan, Ray C. C. Cheung.** “High-Radix/Mixed-Radix NTT Multiplication Algorithm/Architecture Co-Design Over Fermat Modulus.” *IEEE Transactions on Computers* **74**(10), 3519–3533, 2025. [DOI](https://doi.org/10.1109/TC.2025.3590972).

Its public abstract reports DSP and BRAM area-time savings for Fermat-modulus FPGA designs. **I could not verify a public full-text arithmetic table applicable to your parameters. Those percentages cannot be converted into arithmetic savings here.**

---

## 8. 2023–2026 GPU/FHE reductions cheaper than 1H + 2L

### Closest direct parameter match: BetterBarrett

**Neal Livesay, Gilbert Jonatan, Evelio Mora, Kaustubh Shivdikar, Rashmi Agrawal, Ajay Joshi, José L. Abellán, John Kim, David Kaeli.** “Accelerating Finite Field Arithmetic for Homomorphic Encryption on GPUs.” *IEEE Micro* **43**(5), 55–63, 2023. [DOI](https://doi.org/10.1109/MM.2023.3253052), [PDF](https://bu-icsg.github.io/publications/2023/livesay_micro_2023.pdf).

Algorithm 3 uses

\[
\mu=\left\lfloor\frac{2^{2m+1}}p\right\rfloor,\qquad
c=\left\lfloor\frac{x}{2^{m-2}}\right\rfloor,
\]

\[
d=\left\lfloor\frac{c\mu}{2^{m+3}}\right\rfloor,\qquad
r=x-dp,
\]

then one correction. Conditions include \(x<2^{2m}\), \(m\le w-2\).

For \(m=30,w=32\), forming \(x=a\zeta\) and reducing it costs

\[
\boxed{2H+2L},
\]

or one wide product plus H+L.

The paper tests \(N=2^{16}\) with 30-bit limbs and reports improvement over classical Barrett, not over Shoup’s constant-operand count.

**Saving versus your multiplication count: none.**

### GPU Plantard comparison

**Alişah Özcan, Arsalan Javeed, Erkay Savaş.** “High-Performance Number Theoretic Transform on GPU Through radix2-CT and 4-Step Algorithms.” *IEEE Access* **13**, 87862–87883, 2025. [DOI](https://doi.org/10.1109/ACCESS.2025.3570024), [PDF](https://research.sabanciuniv.edu/id/eprint/51889/1/High-Performance.pdf).

Its archived Plantard implementation uses one low and two high products at **64-bit limb width**. The paper’s Algorithm 3 contains a material typo, \(T(q+1)\) instead of \((T+1)q\).

The measured reduction comparison reports no significant latency advantage among Plantard, Barrett and Goldilocks across the tested GPUs. This is not evidence for a cheaper 30-bit butterfly.

### Cheddar’s two-multiply line is not a complete butterfly

**Wonseok Choi, Jongmin Kim, Jung Ho Ahn.** “Cheddar: A Swift Fully Homomorphic Encryption Library Designed for GPU Architectures.” *ASPLOS ’26*, vol. 1, 35–49, 2026. [DOI](https://doi.org/10.1145/3760250.3762223), [full text](https://arxiv.org/html/2407.13055v2).

Its “2 * mullo32 + add32” Shoup row describes reduction work, not the complete constant multiplication; the quotient-estimation high product must also be counted. Likewise, signed reduction assumes an already available wide product.

I am citing this only to resolve the counting ambiguity, **not reporting Cheddar as new**.

### A 2026 “one multiply per digit” result has the wrong modulus family

**Yukimasa Sugizaki, Daisuke Takahashi.** “Improved Implementation of Number Theoretic Transform on NVIDIA GPU with Tensor Cores.” *SCA/HPCAsia ’26*, 142–152, 2026. [DOI](https://doi.org/10.1145/3773656.3773673).

Section 3.3 reduces the reduction-stage cost from 3.5 to one multiplication per 32-bit digit, but assumes

\[
p=N_1\,2^{32}+1,\qquad N_1\ge1.
\]

No 30-bit prime has this form. The count also excludes forming the original product.

**Application here: none.** This is not a new tensor-core recommendation.

### FHECore requires new hardware

**Lohit Daksha, Seyda Guzelhan, Kaustubh Shivdikar, Carlos Agulló Domingo, Óscar Vera Lopez, Gilbert Jonatan, Hubert Dymarkowski, Aymane El Jerari, José Cano, José L. Abellán, John Kim, David Kaeli, Ajay Joshi.** “FHECore: Rethinking GPU Microarchitecture for Fully Homomorphic Encryption.” *arXiv:2602.22229v2*, 2026. [Paper](https://arxiv.org/html/2602.22229v2).

Its custom processing element combines multiplication and Barrett reduction in a six-stage pipeline, producing one result per cycle after filling.

This is a proposed GPU functional unit and ISA extension, evaluated by simulation, **not an instruction available on ordinary current GPU cores**.

**Overall finding for item 8:** no verified applicable software result below **three 32-bit multiplication halves per complete arbitrary-twiddle product**. That is a research finding, not a lower-bound proof.

---

## Recommended priorities

1. **Prototype corrected Winograd radix-16.** Strongest verified transform saving: **12.5% fewer transform MMs**, approximately **10.71%** in the simplified transform-plus-pointwise model.
2. **Compare CRT product trees with several integer-multiplication cutoffs.** The multiplication-count opportunity is real; the best runtime cutoff is unknown.
3. **Use a smaller reconstruction base for the highest folded digit.** Small but straightforward: **one inverse and \(4N\) pointwise products saved per product** after checking the prime product.
4. **Use inverse-table symmetry for storage/setup**, not as an arithmetic-count claim.
5. **Do not expect Plantard, ordinary radix-4, TFT or forward-only 15-prime RNS to reduce arithmetic against this baseline.**

One additional baseline audit, not a literature novelty: using fewer, wider digits changes the multiplication counts materially. With suitably chosen large 30-bit primes and sharp output bounds, two 874-bit digits require **240 forward + 119 inverse transforms** and **238N pointwise products**, versus **372 transforms and 496N** currently. That is about **10.43% fewer field multiplications in the simplified model**, but increases reconstruction width and conversion costs. It deserves comparison alongside the literature-derived options, not an assumed speedup.