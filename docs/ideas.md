# 22.4 ms → ≤ 8 ms: 설계 가정 재검토와 아이디어 순위 (B=128, N=2^16, W=1747, RTX PRO 6000 Blackwell SE)

## 요약
- **q = 2^1747 − 9699327** (pseudo-Mersenne)임을 이용해 계수를 D=2~4 자릿수로 쪼개면, 자릿수 방향 wrap이 작은 상수 곱으로 닫혀 RNS 범위가 3511 bit → ≈ 1790 bit(D=2)/930 bit(D=4)로 준다. 소수는 60개/32개만 쓰고 residue 다항식 수는 120~128로 거의 그대로다. **변환·CRT GEMM(TC)이 6.0 ms → 4.1 ms(D=2) / 2.4 ms(D=4)**, IMAD는 +5~18 %. 정수 항등식이라 정확하고, 실제 q로 소규모 검증을 마쳤다(§3).
- 그 뒤의 바닥은 IMAD(NTT butterfly)다: 피크 5.1~5.8 ms. TC NTT를 포함해 IMAD 일을 TC로 옮기는 방법은 전부 손해였다(§6). 따라서 목표는 "TC·DRAM·L2를 IMAD 밑에 숨기는 것"이고, 수단은 2-phase CUDA Graph(§4.2) → 역할 분리 megakernel(§4.3)이다.
- v1 butterfly(`mul.wide + mullo + mulhi` + ALU 7개)는 측정 butterfly(3 IMAD + 4 ALU)보다 1.3~1.5배 무겁다 [추정: `IMAD.WIDE`의 slot 비용에 달림, E6]. Seiler형 3-IMAD 곱 + ALU 축소가 모든 IMAD 수치의 전제다(§5.3). 최종 감축은 δ-fold로 fp64 없이 한다(§5.2).
- **예상**: P3(D=4 + 2-phase graph)에서 7~8 ms(겹침이 전혀 없어도 9.9 ms), P4(megakernel)에서 6~7 ms. 가장 먼저 필요한 실측은 E1(같은 SM에서 mma와 butterfly의 동시 처리량)이다(§8).

표기: **[측정]** = Main이 러너에서 잰 값, **[계산]** = 이 문서에서 스크립트/산수로 확인, **[추정]** = 검증 안 된 추론. 시간은 별도 언급이 없으면 "해당 자원이 100% 그 일만 할 때"의 피크 시간이다.

## 0. 새로 확인한 구조적 사실 (설계를 바꾸는 것)

1. **q는 pseudo-Mersenne다** [계산]. `ntt_prime(N, 1747)`은 2^1747 바로 아래에서 73번째 후보이고
   `q = 2^1747 − δ`, `δ = 9699327 = 74·2^17 − 1 = 0x93FFFF` (24 bit).
   따라서 `2^1747 ≡ δ (mod q)`: (a) 최종 mod q는 나눗셈/fp64 몫 추정 없이 "상위부 × δ를 하위부에 더하기" 1~2회로 끝난다. (b) 계수를 자릿수(digit)로 쪼갰을 때 자릿수 방향의 wrap-around가 **작은 상수 c = 2^s·δ 곱**으로 닫힌다 → 아이디어 1의 근거.
2. **SM의 issue 예산 모델** [측정에서 유도]. butterfly(3 IMAD + 4 ALU) 5.78e12/s = 12.65 bf/clk/SM. `3/64 + 4/128 = 10/128 clk`와 정확히 맞는다. 즉 IMAD = 2 half-slot, 단순 ALU(add/sub/min/setp) = 1 half-slot, SM당 128 half-slot/clk. 이하 IMAD측 비용은 "bf 환산"(10 half-slot = butterfly 1개)으로 세고, **계수당 1000 bf환산 = 배치 1.45 ms**(8.39e6 계수 × 1000 / 5.78e12)다.
3. **INT8 TC**: 900 TOPS = 450e12 MAC/s = 2.88e16 bit²/s. butterfly 경로는 5.78e12 × 900 bit² = 5.2e15 bit²/s. TC가 5.5배 싸지만 **GEMM 형태(행렬×상수행렬)에만** 쓸 수 있고, 출력마다 재결합+REDC(≈1.4 bf 환산)가 IMAD에 남는다.
4. 필수 DRAM 트래픽 5.54 GB → **3.7 ms 하한**. L2 트래픽은 현재 구조에서 제품당 ≈ 250 MB → 32 GB → 9.4 TB/s로 3.4 ms 상당(다른 자원과 병렬).

## 1. 현재 설계(v1)의 피크 예산 [계산]

| 자원 | 내용 | 양 | 피크 시간 |
|---|---|---|---|
| TC | 변환 GEMM 2×[224×480] + CRT [480×224] = 322,560 MAC/계수 | 2.71e12 MAC | **6.0 ms** |
| IMAD | NTT 3×118×8 = 2832 bf/계수 | 2.38e10 bf | **4.1 ms** (측정 butterfly 10 half-slot 기준. v1 코드의 `ct/gs`는 13~15 half-slot이라 5.3~6.2 ms [추정]) |
| IMAD | 변환 epilogue(236×1.4) + pointwise 165 + CRT 스케일 83 + v 35 + carry/reduce 210 ≈ 820 bf환산/계수 (아이디어 4·5d 적용 후 ≈ 660) | 6.9e9 | 1.2 ms (→ 1.0 ms) |
| DRAM | 입력 3.69 GB + 출력 1.85 GB | 5.54 GB | 3.7 ms |
| launch | 512회 (제품당 커널 4개, 커널 하나가 ~15 µs여야 하는 규모) | | 2–5 ms [추정] |

결론: TC와 IMAD가 **완전히 겹쳐도** 6.0 ms, 전혀 안 겹치면 11~13 ms + launch. ≤ 8 ms를 안정적으로 내려면 (i) TC 일을 절반 이하로, (ii) IMAD 일을 늘리지 않고, (iii) TC‖IMAD‖DRAM을 실제로 겹치고, (iv) launch/배리어 오버헤드를 1 ms 미만으로 만들어야 한다. IMAD쪽 5 ms(피크)는 아래에서 보듯 사실상 바닥이므로, **목표 시간은 IMAD 파이프의 실효율이 결정한다**.

## 2. 아이디어 순위 (요약표)

| # | 아이디어 | TC | IMAD | 위험 | 공수 | 판정 |
|---|---|---|---|---|---|---|
| 1 | **Digit-split RNS + pseudo-Mersenne wrap** (계수를 D=2~4 자릿수로, 자릿수 교차항은 pointwise에서 schoolbook) | 6.0 → **4.1 (D=2) / 2.4 (D=4)** ms | 5.1 → 5.3 (D=2) / 6.0 (D=4) ms | 낮음 (정수 항등식, 소규모 검증 완료) | D=2: 1~2일, D=4: 3~4일 | **채택 1순위** |
| 2 | **TC‖IMAD를 겹치는 실행 구조**: 2a = persistent grid + 2-phase CUDA Graph, 2b/2c = warp 특화 파이프라인 megakernel (launch 1회) | 합이 아니라 max로 | 〃 | 2a 낮음, 2b/2c 중 (동시성 실측 필요) | 2a 1~2일, 2b/2c 4~6일 | **채택 2순위** |
| 3 | **i1+crt 융합**: Y 버퍼 제거(블록 전용 scratch 또는 smem), 작업집합 −8~31 MB, L2 트래픽 최대 −25 % | – | −0.3~0.6 ms [추정] | 낮음~중 (smem 99 KB 제약) | 1~3일 | **채택 3순위** (scratch 방식은 2a부터) |
| 4 | δ-fold 최종 감축 (fp64 몫 추정·128-bit 곱 제거) | – | −0.18 ms | 낮음 | 0.5일 | 채택 |
| 5 | butterfly를 3 IMAD + 4~5 ALU로 (Seiler형 Montgomery; v1은 mul.wide 포함 3~4 IMAD + 7 ALU), 스케일 상수를 b쪽 변환에 접기 | – | NTT −15~27 % (v1 대비 −0.7~1.5 ms) | 낮음 | 1~2일 | 채택 (모든 IMAD 수치의 전제) |
| 6 | GEMM 패딩/타일 정합 (K=16 단위 `m16n8k16` 혼용, N=240 정확히 30타일) | −5~15 % | – | 낮음 | 1일 | 채택 |
| 7 | 소수 31/32-bit화 (118→114/110) | −3~7 % | ±0 (ALU 증가와 상쇄) | 중 | 2일 | 보류 |
| 8 | Y방향 FFT(D=8~16, 2D NTT) | 1.2 / 0.7 ms | 6.5 / 7.9 ms | 중 | 5일 | 기각 (D ≤ 4 schoolbook이 우월) |
| 9 | TC NTT (radix-16 dense GEMM pass) | +1.8 ms/pass | −0.43 ms/pass | – | – | 기각 (4:1 손해) |
| 10 | q 위 직접 NTT + pseudo-Mersenne big-int 곱(TC) | 21.6 ms | – | – | – | 기각 |
| 11 | Nussbaumer/SSA (곱셈 없는 변환) | – | 1.4× | – | – | 기각 |
| 12 | FP16/BF16/TF32/FP8 TC, FP32 butterfly, FP64 | – | – | – | – | 기각 (bit²/s가 INT8 이하) |
| 13 | 특수형 소수(Solinas/Proth)로 IMAD 제거, 2-level remainder tree, Ozaki-II 변환 | – | – | – | – | 기각 |

(세부 근거는 §3~§5, 기각 근거는 §6.)

## 3. 아이디어 1 (최우선): Digit-split RNS + pseudo-Mersenne wrap

### 3.1 원리와 정확성
계수를 D개 자릿수로 쪼갠다: `a = Σ_{j<D} A_j·Y^j`, `Y = 2^w`, `Y^D = 2^{wD} ≡ c := 2^{wD−1747}·δ (mod q)`.
다항식으로는 `a(X) = Σ_j A_j(X)·Y^j`이고, 정수환 `Z[X,Y]/(X^N+1, Y^D − c)`에서

```
C_k(X) = Σ_{i+j=k} A_i(X)·B_j(X) + c·Σ_{i+j=k+D} A_i(X)·B_j(X)      (k = 0..D−1, X^N = −1)
c(X)   ≡ Σ_k C_k(X)·2^{wk}  (mod q)
```

은 정수 항등식이다(mod q로 볼 때 `Y^D`를 c로 바꾼 것뿐). 따라서 RNS는 **C_k 하나의 범위**만 덮으면 된다:
`|C_k| ≤ N·max_k Σ(자릿수 상한 곱)·(1 또는 c)` → 2·1747+17 = 3511 bit가 아니라 **≈ 2w + 16 + |c| + 1 bit**.
Y방향 곱(자릿수 D×D 교차항)은 NTT 영역의 **pointwise 단계에서 schoolbook**으로 한다(D ≤ 4에서는 Y-FFT보다 싸고, 소수에 추가 조건이 없다).

작은 N(=16), 실제 q, 최악 입력(q−1 포함)으로 D=2,3,4 모두 직접 계산과 일치함을 확인했다 [계산].

### 3.2 파라미터 (상한은 자릿수별 실제 범위로 스크립트 계산, 소수는 2^30 아래 큰 것부터) [계산]

| D | 자릿수 창(바이트) | w | c | 필요 bit | P' (30-bit 소수) | log2 M' / 여유 | R = D·P' (residue 다항식/피연산자) |
|---|---|---|---|---|---|---|---|
| 1 (현재) | [0,220) | – | – | 3511 | 118 | 3526.2 / 15.2 | 118 |
| **2** | [0,110) [110,219) | 880 | 2^13·δ (37 bit) | 1787.2 | **60** | 1796.3 / 9.1 | **120** |
| 3 | [0,73) [73,146) [146,219) | 583 (shift 0,1,2) | 4δ | 1209.2 | 41 | 1228.3 / 19.1 | 123 |
| **4** | [0,55) [55,110) [110,164) [164,219) | 437 (shift 0,3,6,1) | 2δ | 921.3 | **31** | 929.0 / 7.7 | **124** |
| 4 (단순형) | 55바이트×4 | 440 | 2^13·δ | 933.2 | 32 | 958.9 / 25.7 | 128 |
| 8 | 27~28바이트×8 | 219 | 2^5·δ | 495.2 | 17 | 509.7 / 14.5 | 136 |

"필요 bit" = `log2(N · max_k Σ 자릿수상한곱 · (1 또는 c)) + 1(부호)`. 여유는 HPS 반올림(§7.1 불변식 4)에만 쓰이며 1 bit 이상이면 충분하다.

"shift"는 창을 바이트 경계에 두면서 `A_j = A'_j·2^{8b_j − wj}`로 맞추는 양으로, 변환 GEMM 상수(자릿수별 `2^{8k+s_j+32} mod p`)에 흡수한다. 입력 비트 시프트가 필요 없다.

### 3.3 비용 (계수당, 패딩 포함) [계산]

| D | 변환 GEMM (피연산자당) | CRT GEMM | TC 합계/계수 | TC 피크 | NTT bf/계수 | pointwise bf환산 | IMAD 합계 bf환산/계수 | IMAD 피크 |
|---|---|---|---|---|---|---|---|---|
| 1 | 224×480 = 107,520 | 480×224 = 107,520 | 322,560 | 6.0 ms | 2832 | 130 | ≈3505 | 5.1 ms |
| **2** | 2×112×240 = 53,760 | 496×224 = 111,104 (fold형) | 218,624 | **4.1 ms** | 2880 | 240 | ≈3640 | **5.3 ms** |
| 3 | 3×80×168 = 40,320 | 3×176×152 = 80,256 | 160,896 | 3.0 ms | 2952 | 370 | ≈3830 | 5.5 ms |
| **4** | 4×64×128 = 32,768 | 4×128×128 = 65,536 | 131,072 | **2.4 ms** | 3072 (P'=32) | 440 | ≈4110 | 6.0 ms |
| 8 | 8×32×72 = 18,432 | 8×80×64 = 40,960 | 77,824 | 1.45 ms | 3264 | 850 (Karatsuba) | ≈4700 | 6.8 ms |

- TC는 `1/D`로 줄고 IMAD는 `(16+ε)/30` 소수/자릿수씩 늘어난다. **TC‖IMAD가 잘 겹치면 D=2**(max 5.3 ms), **안 겹치면 D=4**(합 8.4 ms, D=1은 11.1 ms)가 최적이다. D를 컴파일 상수로 두고 러너에서 고른다.
- D=2에서는 CRT GEMM(2.07 ms)이 TC의 절반이다. unfold형(자릿수별 [240(+v)]×[228] 2개)도 ≈ 109k MAC로 같아서 이득이 없다. CRT를 줄이는 방법은 D를 키우는 것뿐이다(D=3: 1.5 ms, D=4: 1.2 ms).

### 3.4 D=2 구현 (현재 코드에서 최소 변경)

**소수**: p < 2^30, p ≡ 1 (mod 2^17), 큰 것부터 60개 (`need = 1787.2` bit, `log2 M = 1796.3` → 여유 9 bit [계산]). `KS = 120` 슬롯을 그대로 쓰되 슬롯 = (digit h, prime P) = `2P + h`.

**k_conv_f1 (변환 + CT 0..7)**
- smem: 열 타일의 256계수 × 220 B를 **512 half-row × 112 B**로 적재. half 0 = 바이트 [0,110) (+2 B zero), half 1 = 바이트 [110,219) → u32 기준 16-bit 어긋남: `w1[k] = (in[27+k] >> 16) | (in[28+k] << 16)`, 마지막 워드는 상위 0. 57.3 KB.
- GEMM: M = 512 half-row(32 m-tile), K = 112 = `m16n8k32`×3 + `m16n8k16`×1, N = 240 = 정확히 30 n-tile(패딩 0). 상수 `Tc[k][4P+jb] = byte_jb(2^{8k+32}·g mod p_P)`는 두 half에 **같은 행렬**(둘 다 "880-bit 미만 정수 → residue")이므로 B fragment가 현재의 절반(30 tile × 3.5 kstep × uint2)이다. `g`는 피연산자별 접어 넣는 상수: a쪽 g=1, b쪽 `g = N^{-1}·(M/p)^{-1}·R` (아이디어 5d) → k_i1의 스케일 곱이 사라진다.
- epilogue: 지금과 같음(4 부분합 → 48-bit → REDC). 현재의 `quad` 루프(warp당 n-tile 2개 = 소수 4개, lane당 16 m-tile 값)를 **digit h = 0, 1에 대해 두 번** 돈다: h의 half-row 256개가 16 m-tile이므로 뒤의 CT 0..7 레지스터 코드는 그대로이고, B fragment는 두 digit이 공유한다. 출력 `res[op][2P+h][i0*256+i1]`.
- accumulate 상한: 112·255² = 7.28e6 < 2^23, 4부분합 결합 < 2^48 < p·2^32 → REDC 출력 < 2p ✓.

**k_f2 (CT 8..15 → pointwise → GS 15..8)**: grid (16 row-group, 60 primes). 한 블록이 a0,a1,b0,b1 네 개를 처리(smem 4×16×258 words = 66 KB → 8행 묶음이면 33 KB). pointwise (모두 canonical [0,p)로 csub 후, `cR = c·2^32 mod p`):
```
bc1 = mont(b1, cR)                           // = c·b1, 3 IMAD (Seiler형, §5.3a)
c0  = REDC(a0*b0 + a1*bc1)                   // 2 mul.wide + 64-bit add + REDC, 합 < 2p·p + p² < p·2^32 ✓
c1  = REDC(a0*b1 + a1*b0)                    // 합 < 2p² < p·2^31 ✓
```
15 IMAD + ~17 ALU = (coef, prime)당 4.7 bf환산. 출력 c0→a0 자리, c1→a1 자리.

**k_i1 + k_crt**: 슬롯 120개 = (digit, prime). CRT 상수 행 (i, h): `E_{i,h} = (M/p_i)·2^{880h} mod q`의 바이트(4개 shift), v 행 2개: `F_h = q − (M·2^{880h} mod q)`. `v_h = rint(Σ_i y_{h,i}/p_i)` (fp32 FMA 60개×2; 누적 오차 < 2^-13, `|C_h|/M < 2^-9`라 rint 안전). K = 480 + 16(v_0, v_1 한 바이트씩 + 0) = 496 = k32×15 + k16×1, N = 224. 합 `S < 2^1784` (시험에서 최대 1782 bit).
- 최종 감축은 §5의 δ-fold로 교체.

정확성 체크리스트(D=2): (1) `log2 M = 1796.3 > 1787.2 + 1`; (2) GEMM 누적 < 2^31: 변환 7.3e6, CRT 496·255² = 3.2e7 ✓; (3) pointwise 합 < p·2^32; (4) fold 뒤 `S1 < q + δ + 2^61 < 2q`. fold형 CRT + fp32 HPS + δ-fold 전체를 N=8, 실제 q·소수 60개(D=2), 32개(D=4 단순형), 41개(D=3)로 돌려 직접 계산과 일치함을 확인했다 [계산].

### 3.5 D=4 구현 차이점
- 변환: digit 창 55 B → half-row 대신 **quarter-row 64 B**(K=64=k32×2), N = 4·P' = 124→128(16 tile). 자릿수별 상수 행렬 4개(shift 흡수; 단순형 w=440이면 1개, P'=32).
- pointwise: `bc_j = csub(mont(b_j, cR), p)` (j=1..3) 후 `c_k = REDC(Σ_{i+j=k} a_i·b_j + Σ_{i+j=k+4} a_i·bc_j)` — 모든 피연산자가 canonical [0,p)이므로 항 4개의 합 < 4p² < p·2^32 ✓, REDC 출력 < 2p. 16 mul.wide + 4 REDC + 3 mont = 49 IMAD + ~50 ALU = (coef, prime)당 ≈ 15 bf환산.
- CRT(unfold형): 자릿수 k마다 GEMM [4P' y-바이트] × [M'/p_i의 바이트 ≈ 120 B] → 부분합 결합 → `Z_k = Σ y_i·(M'/p_i) − v_k·M'` (v_k·M'는 IMAD 30워드 mul-sub; 부호 있는 ≈ 930-bit) → `X = Σ_k Z_k·2^{wk}` (워드 단위 funnel shift 가산, 부호 있는 ≈ 2250-bit) → δ-fold 2회 → 조건부 ±q. 계수당 ≈ 150 bf환산.
- 또는 fold형(한 GEMM [512+4]×[224], 기존 epilogue 재사용, TC +0.9 ms)으로 먼저 구현하고 나중에 unfold형으로 바꾼다.

## 4. 아이디어 2: TC‖IMAD‖DRAM을 실제로 겹치는 실행 구조

### 4.1 왜 필요한가
- §1대로 IMAD 일(≈5 ms 피크)이 바닥이다. TC 일(2.4~4.1 ms)이 그 **위에 더해지면** 7.5~9.5 ms, **밑에 숨으면** 5~6 ms다. 차이는 전적으로 스케줄링이다.
- 현재 v1은 제품당 4커널 × 128 = 512 launch를 한 stream에 직렬로 건다. 목표 시간에서는 커널 하나가 ≈ 15 µs라 launch/드레인 간격이 실행 시간과 같은 크기다. 또 `k_conv_f1` 안에서 모든 warp이 "mma 구간 → butterfly 구간"을 **동시에** 오가므로 TC가 포화된 동안 ALU가 놀고, 그 반대도 된다.
- IMAD 일의 분포(D=2, bf환산/계수): K1(conv epilogue 336 + CT 0..7 ×2피연산자 960) = 1296, K2(CT 8..15 ×2 + GS 15..8 + pointwise) = 1680, K3(GS 7..0 480 + CRT epilogue ≈ 120) = 600. TC 일은 K1(변환)과 K3(CRT)에만 있다.

### 4.2 단계 2a — 2-phase CUDA Graph (저위험, 1~2일, 현재 4커널 그대로)
TC가 있는 커널과 IMAD만 있는 커널을 짝지어 번갈아 실행한다.
```
X_j = { k_conv_f1(j+1)  ‖  k_crt(j) }        TC 전부 + IMAD 일부 (변환 epilogue, CT 0..7, CRT epilogue)
Y_j = { k_f2(j+1) → k_i1(j+1) }              IMAD만 (CT 8..15, pointwise, GS 15..0, 전치)
conv(0) → Y → X_0 → Y → X_1 → … → Y → crt(127)
```
- 의존 간선: `conv(j)→f2(j)→i1(j)→crt(j)`, `i1(j)→conv(j+1)`(res 버퍼 재사용), `crt(j−1)→i1(j)`(Y 버퍼 재사용). `cudaGraphAddKernelNode`로 **init에서** 512노드 그래프를 만들어 두고(데이터 무관이므로 규칙상 문제 없음) run에서는 `cudaGraphLaunch` 1회 + sync.
- 버퍼는 지금처럼 고정 주소 3영역: `res`(a, b → c가 a 자리에 덮어씀) 63 MB + `Y` 31.5 MB = **94.5 MB < L2 128 MB**. X 구간에서 conv(j+1)이 쓰는 res는 i1(j)가 끝나 죽은 영역이고, crt(j)가 읽는 Y는 conv와 무관하다. stale-dirty 라인이 DRAM으로 쫓겨나기 전에 항상 덮어써진다.
- X 구간에서 두 커널의 블록이 같은 SM에 공존해야 겹친다: SM당 warp 48, smem 합 ≤ 100 KB [추정: Ada와 동일, E3로 확인]. conv = 15 warp/57 KB, crt = 14 warp, y 타일을 32계수로 줄여 15.9 + 14.3(T, 16계수) = 30 KB. 두 커널 모두 grid = SM 수(persistent 루프)라 SM마다 하나씩 올라간다.
- 변형(§5.1 d): `k_i1`과 `k_crt`를 블록 전용 scratch로 한 커널(`k_i1crt`, 14 warp/38 KB)로 합치면 X = {conv(j+1) ‖ i1crt(j)}, Y = f2(j+1)가 되어 IMAD가 두 구간에 더 고르게 나뉜다(D=4: X 3.5 + Y 3.3 = 6.8 ms 현실 추정). 4커널 버전이 돌면 바로 이어서 한다.
- 주의: conv 안에서는 warp 15개가 **동시에** mma 구간 → butterfly 구간을 오가므로, conv 블록만 있는 SM에서는 타일 시간이 max가 아니라 합(T_tc + T_alu)이 된다. 2a에서 겹침을 만드는 것은 공존하는 crt/i1crt 블록이다(conv가 butterfly 구간일 때 crt가 TC를 쓰고, 그 반대도 성립). conv 단독으로 겹치게 하려면 타일 경계의 `__syncthreads` 없이 warp들이 엇갈려 도는 구조(입력 타일 이중 버퍼 + lane 분리), 즉 §4.3의 2c가 필요하다.
- 피크/현실 추정(현실 = TC 75 %, IMAD 85 % 효율, X = max(TC, IMAD_X)) [계산]:

| D | X: TC | X: IMAD | Y: IMAD | 합 (피크) | 합 (현실) | 겹침 0일 때 (현실) |
|---|---|---|---|---|---|---|
| 1 | 6.0 | 2.0 | 3.0 | 9.0 | 11.6 | 14.0 |
| 2 | 4.1 | 2.05 | 3.1 | 7.2 | 9.2 | 11.6 |
| 3 | 3.0 | 2.1 | 3.4 | 6.4 | 8.0 | 10.5 |
| **4** | 2.4 | 2.2 | 3.5 | **5.9** | **7.3** | 9.9 |
| 8 | 1.45 | 2.4 | 4.4 | 6.8 | 8.0 | 9.9 |

  2-phase에서는 TC가 X 구간에만 돌므로 **TC ≈ X의 IMAD**가 되는 D=4가 최적이고, 겹침이 전혀 없는 최악에도 9.9 ms다.
- 위 표의 X = max(TC, IMAD_X)는 낙관적이다. conv 블록은 내부적으로 mma → butterfly가 직렬이므로(아래 "주의") X의 실제 하한은 `max(conv의 T_tc + T_alu, …)`다: D=4에서 1.22 + 1.95 = 3.2 ms(피크) → 합 6.7 ms(피크), **현실 7.3~8.0 ms**. `k_i1crt` 변형은 X 3.2 + Y 2.8 = 6.0 ms(피크), 현실 ≈ 7.0 ms.
- megakernel(§4.3)의 예상: 2b(역할 블록 2개/SM, T 블록 내부는 직렬) `max(IMAD 합, TC + T 블록의 IMAD)` = D=2 6.2 / D=3 5.9 / **D=4 5.8 ms(피크) → 현실 ≈ 6.9 ms**. 2c(lane 분리로 T 블록 내부까지 겹침) `max(TC/0.75, IMAD/0.85)` = **D=2 6.2 ms**, D=3 6.5, D=4 7.0. 즉 **2c 없이는 어느 구조에서나 D=4가 최적**이고, 2c까지 가야 D=2~3이 이긴다. D는 컴파일 상수로 두고 구조마다 다시 고른다.

### 4.3 단계 2b — persistent megakernel (4~6일, 2a 측정 후)
launch 1회. **grid = 2 × SM 수, 역할 = `blockIdx / nSM`** (0 = T-role, 1 = A-role). 블록은 보통 SM을 한 바퀴씩 채우므로 SM마다 T 블록 1개 + A 블록 1개가 올라간다 [추정, E3로 확인].

| 역할 | warp | smem | 맡는 job (D=2 기준) | SM 자원 |
|---|---|---|---|---|
| T-role | 16 | 57 KB | `J1` = conv + CT 0..7 (타일 = 열 i0 × op, 제품당 512개), `J34` = GS 7..0 + CRT (타일 = 열 i0, 제품당 256개) | TC 전부 + IMAD 39 % |
| A-role | 8 | 41 KB | `J2` = CT 8..15 ×4다항식 → pointwise → GS 15..8 ×2 (타일 = 소수 × 8행, 제품당 1920개) | IMAD 61 % |

- 진행표(디바이스 메모리 4 KB, run 시작 시 0으로 리셋 — 데이터 무관): `claim[j][s]`, `done[j][s]` (u32). 블록 루프:
  ```
  for (;;) {
      (j, s) = 내 역할의 job 중, 선행 단계가 끝났고(done[j][s-1] == ntiles[s-1]) 미배정 타일이 남은 가장 오래된 것
      if (없음) { if (done[B-1][J34] == 256) break; 짧게 대기 후 재시도; }
      t = atomicAdd(&claim[j][s], 1); if (t >= ntiles[s]) continue;
      run_tile(s, j, t); atomicAdd(&done[j][s], 1);
  }
  ```
  선행 관계: `J1(j) → J2(j) → J34(j)`. 창 제한: `J1(j)`는 `done[j−2][J34] == 256`이어야 시작(동시에 살아 있는 제품 ≤ 2). T 블록은 할 TC job이 없으면 `J2`도 집는다(smem 57 KB ≥ 41 KB).
- **`J34`는 Y 버퍼 대신 블록 전용 scratch를 쓴다**: 블록마다 전역 메모리에 123 KB(256계수 × 480 B)를 하나씩 갖고, GS 7..0의 결과 y를 계수-major로 거기에 쓴 뒤 같은 블록이 곧바로 32계수씩 읽어 CRT GEMM을 한다. 블록 간 의존도, 흐름 제어도 없다. scratch 합계 188 × 123 KB = 23 MB(항상 L2-hot). smem은 y 32계수 15.9 KB + T 14.3 KB + GS용 8.2 KB = 38 KB.
- L2 작업집합: res 3영역 회전(§4.4) 94.5 MB + scratch 23 MB = 117.5 MB(상한; 평균 ≈ 100 MB). 넘치면 `J34` 동시 실행 블록 수를 nSM/2로 제한(scratch 11.5 MB).
- 폴링 비용: 단계 전환당 블록별 전역 읽기 수 회(≈ 0.3 µs) → 384 전환 × 1 µs 미만. launch 오버헤드(추정 1~3 ms)가 0.1 ms 수준이 된다.
- 예상(피크): T 블록이 TC 구간과 자기 IMAD 구간을 직렬로 돌므로 `max(IMAD 합, TC + T 블록의 IMAD)`. D=2: max(5.3, 4.1 + 2.07) = 6.2 ms, D=4: max(5.84, 2.4 + 3.0) = **5.84 ms** → 현실 ≈ 6.9 ms. T 블록 내부까지 겹치려면 아래 2c.

**2c — 블록 안 warp 특화** (2b로 부족할 때만): T-role 블록의 16 warp을 `T-lane` 4 warp(mma 전용, 독립 누적 사슬 2개씩) + `A-lane` 12 warp(REDC·butterfly·carry)으로 나누고 smem FIFO로 잇는다. T-lane이 m-tile(16행) 단위로 부분합을 48-bit 2워드로 압축해 넣고(FIFO 한 칸 = 16행 × 120 slot × 8 B = 15.4 KB), A-lane이 꺼내 REDC → 레지스터 radix-16 NTT를 한다. `J1` 안에서 "전 warp이 mma → 전 warp이 butterfly"로 번갈아 도는 것을 없앤다.

2b/2c는 실험 E1(§8)에서 "같은 SM에서 mma warp과 butterfly warp을 섞었을 때 합산 처리량 ≥ 각자 단독의 85 %"가 확인될 때만 한다. 확인되지 않으면 TC와 IMAD는 사실상 한 자원이므로 D=4~8로 TC 일을 최소화하고(§4.2 표의 "겹침 0" 열) 2a에서 멈춘다.

### 4.4 DRAM 스트리밍
- 입력 28.8 MB/제품 읽기 + 출력 14.4 MB/제품 쓰기 = 43.2 MB/제품, 7 ms 목표에서 0.79 TB/s — DRAM 한계(1.5 TB/s)의 53 %. 여유가 있으나 **K1이 TC-bound라 입력 읽기가 몰리지 않도록** persistent 루프에서 다음 타일을 `prefetch`(다음 열 타일의 첫 워드들을 미리 `__ldg`)한다.
- 출력은 CRT 블록이 계수 16개(3.5 KB) 단위로 기록한다. 4커널 버전은 Y가 계수-major라 출력이 완전히 연속이고, scratch 방식(`J34`/`k_i1crt`)은 열 타일(stride 256) 순서라 쓰기 주소가 220 B 조각으로 흩어지지만 조각 자체는 연속(≥ 3 캐시라인)이다. 조각 경계의 부분 라인은 이웃 열 타일(거의 동시에 처리)이 채운다.
- 작업 버퍼(res, Y)는 **제품 간에 같은 주소를 재사용**해야 L2에 남는다(현재 코드와 동일). megakernel에서 제품 2개를 겹칠 때는 31.5 MB 영역 3개(R0, R1, R2)를 회전시킨다: 제품 j의 (a, b)를 (R_x, R_y)에 두면 c는 R_x에 덮어쓰고, 제품 j+1의 (a, b)는 죽은 R_y와 R_z에 쓴다. 총 94.5 MB로 고정된다.

## 5. 아이디어 3~7 (IMAD·L2 쪽 실효율)

### 5.1 아이디어 3 — k_i1 + k_crt 융합, L2 트래픽 25 % 삭감
- 현재 제품당 L2 트래픽(D=2): conv 쓰기 63 + f2 읽기 63/쓰기 31.5 + i1 읽기 31.5/쓰기 31.5(Y) + crt 읽기 31.5 = **252 MB → 배치 32 GB = L2 대역폭 3.4 ms 상당**. 연산과 병렬이지만 SM→L2 쓰기 경로가 병목이 될 수 있다(Theodosian). Y 버퍼를 없애면 189 MB(−25 %), 작업집합도 94.5 → 63 MB.
- 걸림돌은 smem이다: 열 타일(256계수) × R slot × 4 B = 123 KB > 99 KB. 해법 넷:
  - (a) **D=4 unfold형**: 자릿수별로 처리하면 y 타일 256×31×4 = 31.7 KB. 자릿수 k를 마칠 때마다 `X += Z_k·2^{wk}`를 하고 상위부를 δ로 접어 X를 56워드로 유지(57.3 KB), T(16계수) 7.7 KB → 96.7 KB. megakernel 전용(공존 불가).
  - (b) **7|9|9|7 분할**: conv+CT 0..6을 128계수 타일(stride 512)로, 중간 커널이 9+9 stage(행 길이 512, 8행 묶음 × 4다항식 = 65.5 KB), 마지막이 GS 6..0 + CRT. y 타일 128×496 = 63.5 KB + T 14.3 KB = 78 KB. conv 입력 타일도 28.7 KB로 준다.
  - (c) 2-CTA cluster + DSMEM으로 123 KB 타일을 나눠 갖기(sm_120에서 동작 보고는 있으나 성능 미확인).
  - (d) **블록 전용 L2 scratch**(§4.3의 `J34`): smem 대신 블록마다 123 KB 전역 scratch에 y를 쓰고 같은 블록이 곧바로 CRT. Y 트래픽(63 MB/제품)은 남지만 작업집합이 31.5 → 23 MB(또는 11.5 MB)로 줄고, i1과 crt 사이의 커널 경계·의존이 사라진다. smem 제약이 없어 가장 단순하다.
- 권고: 2a에서는 (d)로 `k_i1`+`k_crt`를 한 커널로 합친다(X = {conv(j+1) ‖ i1crt(j)}, Y = f2; D=4에서 X 3.5 + Y 3.3 = 6.8 ms 현실 추정). (a)/(b)는 E5에서 L2 쓰기 경로가 병목으로 드러날 때만 한다. 기대 이득 0.3~0.6 ms [추정].
- 참고: 4-CTA cluster로 residue 다항식 하나(256 KB)의 NTT를 한 커널에서 끝내는 방식은 트래픽을 더 줄이지 못한다. 변환은 계수-major(열 타일), NTT는 소수-major라서 그 사이 전치는 어차피 L2를 한 번 거친다: 하한 = res 쓰기 63 + 읽기 63 + c 쓰기 31.5 + 읽기 31.5 = 189 MB/제품이고, 융합된 3단 구조가 이미 그 하한이다.

### 5.2 아이디어 4 — δ-fold 최종 감축 (fp64·k·q 곱 제거)
`S`(carry 전파 후 56워드, fold형 D=2에서 `S < 2^1784`)에 대해
```
hi = S >> 1747            // = (S[54] >> 19) | (S[55] << 13), 37 bit
lo = S mod 2^1747
S1 = lo + hi·δ            // hi·δ < 2^61: mul.wide 1회, carry는 보통 2워드에서 멈추지만 끝까지 전파
S2 = S1 + δ               // S1 ≥ q  ⟺  S2 ≥ 2^1747
out = (S2 >> 1747) ? S2 − 2^1747 : S1      // 비트 1747 하나만 본다
```
- 정확성: `S ≡ lo + hi·δ (mod q)`, `S1 < 2^1747 + 2^61 = q + δ + 2^61 < 2q` → 감산 최대 1회. q의 limb 배열도 필요 없다(δ 하나).
- 비용: 현재 epilogue ≈ 210 bf환산/계수(부분합 결합 55 + k·q 128-bit 곱 77 + 감산 2패스 44 + fp64 ≈ 40) → ≈ 85 (결합 55 + S1/S2 동시 체인 25 + 선택 5). 배치 −0.18 ms, **FP64(1/64 rate) 완전 제거**.

### 5.3 아이디어 5 — butterfly를 측정치(10 half-slot) 수준으로
v1의 `ct()`는 `mul.wide + mullo + mulhi` + ALU 7개다. `IMAD.WIDE`가 IMAD 2개분이면 15 half-slot, 1개분이면 13 half-slot으로, 마이크로벤치 butterfly(3 IMAD + 4 ALU = 10)의 1.3~1.5배다 [추정, E6에서 확인]. §3~§4의 IMAD 수치는 전부 10~11 half-slot butterfly를 전제한다.
- (a) **Seiler형 Montgomery**: twiddle w마다 `wq = w·pinv mod 2^32`를 같이 둔다. `mont(V, w) = mulhi(V, w) − mulhi(V·wq, p) + p` → IMAD.HI + IMAD.LO + IMAD.HI = 3 IMAD. Shoup과 달리 `wq`는 mullo 1회로 만들 수 있어 실행 중 생성하는 twiddle(`f2_tw`의 R·G 곱)에도 쓸 수 있다. 표 twiddle(`tw1f/tw1i`, `stw`)은 (w, wq) 쌍으로 저장. ALU는 `csub`(ISUB + IMNMX) 2개와 add/sub 2~3개만 남긴다. butterfly 13~15 → 10~11 half-slot: NTT IMAD −15~27 % (v1 대비 −0.7~1.5 ms 피크).
- (b) `f2_tw` 생성은 스레드당 방향별 15개(stage 12~15)면 충분하다. 언롤된 u-루프에서 중복 생성되지 않는지 SASS로 확인하고, 안 되면 스레드 진입 시 15개를 미리 만든다.
- (c) lazy 범위: p < 2^29(61~62개 소수, D=2)이면 CT의 `csub(U, 2p)`를 2 stage에 한 번만 해도 `[0, 8p) ⊂ u32`. butterfly −1 half-slot/2 stage(−4.5 %) 대 소수 +3 % → 순이득 1~2 %. 보류.
- (d) `N^{-1}·(M/p_i)^{-1}`(및 Montgomery R 보정)을 **b쪽 변환 GEMM 상수**에 접는다(선형이므로 `NTT(g·b) = g·NTT(b)`). k_i1의 `mont(x, kc)`가 `csub` 2개로 바뀐다: −0.1 ms.
- (e) pointwise: D=2는 `c0 = a0·b0 + a1·(c·b1)`, `c1 = a0·b1 + a1·b0`를 64-bit로 누적한 뒤 REDC 2회(15 IMAD). Karatsuba(곱 3개)는 64-bit 감산이 늘어 이득이 없다. D=4는 2단 Karatsuba(곱 9개)로 `P_0..P_6`을 만든 뒤 `C_k = P_k + c·REDC(P_{k+4})`: 12 mul.wide + 7 REDC = 38 IMAD(schoolbook 49) → −0.1 ms. 선택 사항.
- (f) **정변환 첫 stage들의 곱을 변환 상수에 접기**: stage 0의 twiddle은 모든 butterfly에 공통(`w0 = ψ^{N/2}`)이므로 상반부 계수(i1 ≥ 128)의 변환 상수에 `w0`를 접으면(`g → g·w0`) stage 0은 `U ± V`뿐이다(11 → 5 half-slot). stage s의 twiddle들은 `w_s0 · {1, …}` 꼴이라 공통 인수 `w_s0`도 입력 블록 상수로 옮길 수 있고, 남는 곱은 stage s의 `1 − 2^{-s}`다. 열 타일의 m-tile(u = i1 >> 4)마다 상수 세트를 따로 두면(16벌, stage 0..3) 곱 `1 + 1/2 + 1/4 + 1/8 = 1.875` stage분이 사라진다: a, b 정변환 16 stage 중 1.875 → NTT IMAD −4 %(≈ −0.18 ms). 대가는 m-tile마다 B fragment를 다시 읽는 것(warp당 2 KB/m-tile, L2). 역변환 쪽에는 쓸 수 없다(출력 쪽 상수는 입력 상수로 못 옮긴다). 선택 사항.

### 5.4 아이디어 6 — GEMM 타일 정합
- `mma.sync m16n8k16`(.u8)을 `k32`와 섞어 K를 16 단위로 맞춘다: D=2 K=112(110), D=3 K=80(73), D=4 K=64(55). N은 8 단위: D=2 `4·60 = 240` 정확, D=4 단순형(w=440, P'=32) `128` 정확.
- B(상수) fragment는 warp당 레지스터 상주(지금처럼). D=2에서 변환 B는 30 tile × 3.5 kstep로 현재의 절반 → warp당 n-tile 2개 × 4 kstep × uint2 = 16 레지스터.
- A는 `ldmatrix`로 smem에서. 누적 사슬은 n-tile 2개(독립 사슬 2개)를 교차 발행해 mma latency를 가린다. E2에서 "warp 몇 개가 TC를 포화시키는가"를 재서 T-lane warp 수를 정한다.

### 5.5 아이디어 7 — 소수 31/32-bit (보류)
P'가 60 → 58/56 (D=2)로 줄어 NTT·GEMM −3~7 %지만 lazy 범위를 잃어 butterfly당 ALU +2~3 (11 → 13~14 half-slot, +20 %). 순손해. 30-bit 유지.

## 6. 검토 후 기각한 것 (수치 근거)

| # | 아이디어 | 수치 | 결론 |
|---|---|---|---|
| 9 | **TC NTT** (radix-16 dense GEMM pass) | 점·pass당 256 MAC(데이터 4 B × twiddle 4 B × 입력 16). butterfly 2개(22 half-slot)를 대체하지만 재결합+REDC 14 half-slot이 남는다. 전 변환 1 pass(D=2, 3.0e9점): TC **+1.7 ms**, IMAD **−0.4 ms** | 4:1 손해. 변환 GEMM에 X-stage s개를 접는 것도 MAC ×2^s (D=4, s=1: TC +1.2 ms, IMAD −0.18 ms) |
| 8 | **Y방향 FFT** (D=8~16, 2D NTT) | stage가 16 + log2 D로 늘어 NTT가 D=8 5.6 ms, D=16 7.0 ms(TC 1.2/0.75 ms). c의 D제곱근이 있는 소수만 쓸 수 있음. IBDWT(가변폭 자릿수, 가중치 2^{j/D} mod p)로 c=δ까지 줄여도 D=16에서 R 160→144 | D ≤ 4는 pointwise schoolbook이 더 싸다. TC와 IMAD가 완전히 가산적일 때만 D=8이 D=4와 비슷(§4.2 표) |
| 10 | **Z_q 위 직접 NTT** (큰 정수 butterfly) | 모듈러 곱 2.0e8회 × (220×220 B = 48,400 MAC, 감축은 δ-fold로 거의 공짜) = 9.7e12 MAC = **21.6 ms**(TC). IMAD로는 55² mul.wide → 41 ms | 1위(22.4 ms) 수준에 그침 |
| 11 | **SSA / Nussbaumer** | SSA: 2N차 단위근이 2의 거듭제곱이려면 계수환이 2^n+1, n ≥ N/2 = 32768 bit(필요 3511 bit의 9배). RNS-Nussbaumer(256×256): 바깥 9 stage가 가산뿐이지만 데이터 2배 → 안쪽 곱이 2배 | 총 IMAD 1.4배. 단위근이 있는 체에서는 NTT가 우월 |
| 12 | **FP TC 경로** | 정확 누적 조건 `w_a + w_b + log2 K ≤ 24`(FP32 누적). FP16 10×10 bit, K=16: 100 bit² × 252e12 = 2.5e16 bit²/s < INT8 2.88e16. BF16 = INT8의 절반 속도, TF32 1.5e16, FP8(E4M3 4 bit) 0.8e16, FP64 1/64 | INT8 u8×u8가 bit²/s 최대 |
| 12' | **FP32 FMA butterfly** | FMA는 128/clk/SM(IMAD의 2배)이나 무오차 modmul에 FP 연산 ≥ 6개, p < 2^22 → 8 half-slot × (30/22) = 10.9 > 10 | 이득 없음 |
| 13 | **특수형 소수** | (i) Proth/Solinas `k·2^m+1`로 REDC를 shift-add화: IMAD 2개(4 half-slot) → shift/add ≥ 6개. (ii) `2^E ± 1`의 약수로 limb fold: 2^17 \| p−1이면서 32-bit 이하인 것은 손꼽을 정도(예: 825753601 \| F_16) | 불가 |
| 13' | **2-level remainder tree / Ozaki-II 변환** | level-1의 bit²가 직접 변환과 같다(1747 × ΣP). 준이차 곱이 있어야만 이득. Ozaki-II는 출력당 재조립 비용이 4바이트 결합+REDC보다 큼 | 불가 |
| – | **CUDA-core 변환(전부 또는 일부)** | residue당 limb 수 × (mul.wide + 64-bit add) = D=1 55×7 = 385 half-slot(38.5 bf환산), D=4 14×7 = 98(9.8). TC 경로는 epilogue 1.4 bf환산뿐 | IMAD가 희소 자원이므로 변환은 전부 TC에 둔다. TC가 남는다고 IMAD로 옮길 이유가 없다 |
| – | **변환 없는 표현** (D=64, 28-bit 자릿수 = 그대로 residue) | 변환 GEMM 0. 그러나 c = 2^45·δ(69 bit)라 P'=5, R = 320(2.7배) + Y 교차항 64² | NTT ≥ 14 ms. 한쪽 변환을 없애는 대가가 NTT 3배 |
| – | **GEMM 안에서 Karatsuba/Toom** | 상수 행렬과의 GEMM은 선형 사상이라 쌍선형 구조가 없다. limb 차원의 쌍선형 구조를 쓰는 올바른 방법이 아이디어 1(자릿수 분할 → pointwise에서 교차항) | 아이디어 1로 흡수 |
| – | **balanced 자릿수 / s8** | 범위 2 bit 절약: D=1에서 소수 ≤ 1개, D=2에서는 60 그대로. s8×s8은 7×7 bit² | 무의미 |
| – | **불완전 NTT**(마지막 stage 생략 + 2항 base-case 곱) | 점 2개당 butterfly 3개 절약, 곱 +2~3개 | ≤ 2 % |
| – | **64-bit 소수** | butterfly 19~20 IMAD slot 대 6 | 3배 손해(조사 §5.1) |

부수 결론: **TC는 IMAD 일을 덜어 줄 수 없다**(TC NTT가 비효율). 따라서 이 GPU에서 이 문제의 실질 바닥은 "IMAD NTT 4.2 ms + 기타 IMAD 1 ms ≈ 5.2 ms"이고, TC·DRAM·L2는 그 밑에 숨겨야 하는 병렬 자원이다. 1위의 22.4 ms는 이 바닥의 4.3배다.

## 7. 구체 계획과 예상 시간

| 단계 | 내용 | 공수 | 단계 후 예상 (현실 효율: TC 75 %, IMAD 85 %) |
|---|---|---|---|
| P0 | 실험 E1~E4(§8)를 진단 빌드로 러너에서 실행 | 0.5일 | 구조 결정용 수치 |
| P1 | v1(D=1)에 아이디어 5a·5d(3-IMAD butterfly, b쪽 상수 접기) + 아이디어 4(δ-fold) | 1~2일 | 직렬 8.0 + 6.0 = **≈ 14 ms** + launch |
| P2 | 아이디어 1: `D`를 컴파일 상수로. D=2(fold형 CRT, §3.4) → D=4 단순형(w=440, P'=32, 처음엔 fold형 CRT, 이어서 unfold형) | 2~4일 | 직렬 D=4: 3.2 + 7.0 = **≈ 10.2 ms** |
| P3 | 아이디어 2a: persistent grid + 2-phase CUDA Graph(§4.2), `k_i1crt`(scratch 융합), 아이디어 6 타일 정합 | 2~3일 | D=4: **≈ 7.0~8.0 ms** (피크 6.0~6.7, 겹침 0이면 9.9) + 그래프 오버헤드(E4, 목표 < 0.5 ms) |
| P4 | 아이디어 2b megakernel(역할 블록 2개/SM) → 2c(lane 분리). E1이 좋을 때만 | 4~6일 | 2b D=4: **≈ 6.9 ms**, 2c D=2: **≈ 6.2 ms** |

- P3까지가 "≤ 10 ms를 겨냥한 계획"이다: TC‖IMAD 겹침이 전혀 없어도(효율 TC 75 %, IMAD 85 % 가정) ≈ 9.9 ms, 겹치면 7~8 ms다. 이 두 효율 가정 자체는 E1·E2·E6로 확인해야 한다. P4가 "≤ 8 ms를 여유 있게"(6~7 ms) 만드는 단계다. 이론 바닥은 IMAD 5.1~5.8 ms(피크)이므로 5 ms대는 butterfly 자체를 더 줄이지 않는 한 불가능하다.
- 마감(2026-11-29)까지 14일: P0~P3 ≈ 6일, P4 ≈ 6일, 여유 2일. P3에서 22.4 ms의 1/3 수준이면 그 시점에 먼저 제출하고 P4를 계속한다.
- 검증: 단계마다 `FHERMA_MODE=1`식 stage check를 유지한다. D-split은 `work/proto.py`에 digit 분할·wrap·δ-fold를 먼저 넣어 oracle과 대조한다(이 문서의 §3.1 확인 스크립트와 같은 구조: N=16, q−1 포함 입력, D=2/3/4 일치 확인됨).

### 7.1 최종 구조(P3 시점)의 커널 경계와 데이터 배치 (D=4 단순형)
```
입력 a,b : [B][N][55 u32]                      (DRAM, 그대로)
res      : [op 2][digit 4][prime 32][N] u32     (L2, 67 MB)   idx = i0*256 + i1  (열 타일 연속)
Y        : [N][digit 4][prime 32] u32           (L2, 33.5 MB) 계수-major, y ∈ [0,p)
출력 c   : [B][N][55 u32]                      (DRAM)

k_conv_f1  grid=SM수(persistent, 타일 = (열 i0, op)), 15 warp, smem 57 KB
           적재(220 B/계수 → quarter-row 4×64 B, 바이트 창 [0,55)[55,110)[110,165)[165,220))
           → GEMM M=1024행(64 m-tile), K=64(k32×2), N=128(16 n-tile), 상수 = byte(2^{8k+32}·g mod p)
           → 48-bit 결합 + REDC → CT 0..7(레지스터 radix-16 ×2) → res
k_f2       grid=(32 row-group(8행) × 32 prime) 또는 persistent, 4 warp
           smem: 변환 끝난 8다항식 저장 8×8×256×4 = 65.5 KB + 전치 버퍼 8.3 KB (행끼리 독립이라 블록당 행 수는 자유)
           a_0..3, b_0..3 CT 8..15 → canonical → bc_j = b_j·c → c_k = REDC(Σ a_i·b_j [+ a_i·bc_j]) → GS 15..8 → res(a 자리)
k_i1       GS 7..0 → csub → Y[coef][digit][prime]
k_crt      persistent, 14 warp, smem 30 KB: y 32계수 타일 → v_k = rint(Σ y/p) → GEMM → carry → δ-fold → c
           fold형: K = 512+16(v 4개), N = 224, 상수 E_{i,k} = (M'/p_i)·2^{440k} mod q
           unfold형: 자릿수별 K = 128, N = 128, 상수 = byte(M'/p_i); Z_k −= v_k·M'; X = Σ Z_k << 440k; δ-fold ×2
스케줄     conv(0) → [f2(0)→i1(0)] → {conv(1) ‖ crt(0)} → [f2(1)→i1(1)] → … (CUDA Graph 1회 launch)
```
불변식: (1) `M' = Π 32 primes ≈ 2^959.7 > 2^{933.2+8}` (여유 26 bit; shift 흡수형 P'=31은 여유 8 bit); (2) 변환 누적 64·255² < 2^23, CRT 누적 528·255² < 2^26; (3) pointwise 4항 합 < 4p² < p·2^32 (피연산자 canonical); (4) HPS: `|C_k|/M' < 2^-26`이라 `Σ y_i/p_i`는 정수에서 2^-26 이내, fp32 누적 오차 < 2^-14 ≪ 1/2 → `rint`가 항상 옳다; (5) fold형 `S < 2^1784`, δ-fold 후 `< 2q`.

작업집합은 res 67 MB + Y 33.5 MB = 100.6 MB(D=2는 94.5 MB)로 L2 128 MB에 들어가지만 입출력 스트리밍분(제품당 43 MB가 지나감)과 겹치므로 E5로 확인한다. 넘치면 Y를 digit 2개씩 두 번에 나눠(i1→crt를 반씩) 16.8 MB로 줄인다.

## 8. 먼저 해야 할 실험 (결정에 직접 쓰이는 것만)

| # | 실험 | 측정 | 결정 |
|---|---|---|---|
| E1 | 한 블록에 mma 전용 warp W_T개 + butterfly 전용 warp W_A개 (레지스터만, smem·메모리 없음). (W_T, W_A) ∈ {1,2,4} × {4,8,12} | 각 파이프의 단독 대비 처리량 | 합산 ≥ 85 % → megakernel/D=2~3. ≤ 60 % → TC와 IMAD는 한 자원: D=4~8, 2-phase로 끝 |
| E2 | mma 포화: warp 수, 독립 누적 사슬 수, `k16` 대 `k32`의 MAC당 속도, `ldmatrix` 공급 포함 여부 | TOPS | T-lane warp 수, K 패딩 방식 |
| E3 | 서로 다른 persistent 커널 2개(15 warp/57 KB, 14 warp/30 KB)를 2 stream으로 | 둘 다 전 SM에서 동시에 도는지, SM당 smem 합 한계(100 대 128 KB) | 2a 성립 여부. 안 되면 conv 타일을 128계수(28.7 KB)로 |
| E4 | 512노드 CUDA Graph(빈 커널, §4.2 간선) launch→완료 시간, stream+event 방식과 비교 | ms | 2a의 오버헤드. > 1 ms면 2b를 앞당김 |
| E5 | 94.5 MB 작업집합 + 제품당 43 MB DRAM 스트리밍을 제품 주기로 돌릴 때의 처리량 | L2 적중 유지 여부 | 작업집합 상한(융합 필요성) |
| E6 | Seiler butterfly(3 IMAD + 4~5 ALU) 마이크로벤치, `IMAD.HI`/`IMAD.WIDE` slot 비용 | bf/s (목표 ≥ 5.5e12) | 5a 확정, 5c 여부 |

## 9. 규칙 준수와 경계선
- **준수**: 모든 계산은 `fherma_run` 안. `fherma_init`은 (B, N, W, L, q)만으로 소수·twiddle·CRT 상수·δ·그래프·버퍼를 만들고 0 데이터로 커널을 예열한다(데이터 무관). `h2d`/`d2h`는 `cudaMemcpy`로 B×N×L 배열을 그대로 복사. run은 그래프 완료를 동기화한 뒤 반환(계산을 d2h로 미루지 않음).
- **하지 않을 것(위반)**: h2d에서 half/quarter-row 재배치·전치·패딩 삽입·바이트 정렬 변경(바이트 단위 복사를 벗어남) → 재배치는 전부 k_conv_f1의 smem 적재에서 한다. h2d에서 커널 실행이나 prefetch. 생성기의 균등분포·시드에 기댄 범위 축소(M을 통계적으로 줄이기) — 모든 `a, b ∈ [0, q)`에 대해 정확해야 하므로 §3.2의 상한은 최악값 기준이다.
- **경계선(쓰지 않음을 권고)**: (i) init에서 띄운 keep-alive 커널/스레드가 h2d 동안 GPU 클럭·전력 상태를 유지하게 하는 것 — 데이터는 보지 않지만 측정 구간 밖에서 run을 돕는 일이라 취지에 어긋날 수 있다. (ii) h2d에서 계수 stride를 220 → 224 B로 넓혀 복사하는 것 — "바이트 복사"의 해석에 따라 위반. (iii) d2h에서 조건부 감산 같은 "마무리" — 명백한 위반.
- **허용으로 보는 것**: 여러 case에 걸친 state·버퍼 재사용, init의 그래프 구축과 예열, run 안에서의 host 스레드 사용.
- 입력 전제는 `a, b < q < 2^1747`뿐이다(생성기가 보장하고 ring의 정의이기도 함). 최상위 limb의 상위 13 bit가 0이라는 사실은 digit 상한(§3.2)에 이미 반영했다.

## 10. 배치 구조: 공유할 수 있는 것과 없는 것
- 공유 가능한 것은 데이터 무관 상수뿐이다: q, δ, 소수, twiddle, 변환/CRT 상수 행렬(D=4에서 합쳐 수백 KB, L1/L2 상주). 128개 곱 사이에 공유할 수 있는 변환이나 중간값은 없다.
- 배치가 주는 것은 **정상상태 파이프라인**이다: (1) X/Y 구간이 제품 경계에서 끊기지 않고 TC·IMAD·DRAM이 계속 겹친다, (2) launch 1회, (3) 고정 주소 작업 버퍼가 제품 간에 L2-hot으로 남는다, (4) persistent 블록이 타일을 atomics로 나눠 가져 SM 간 부하가 평준화된다.
- 제품을 묶어 GEMM의 M을 키우는 것은 이득이 없다(m-tile 16행은 한 제품 안에서 이미 가득 찬다). 제품 여러 개를 한 wave로 묶으면 작업집합이 L2를 넘는다(제품당 94.5 MB) → **wave = 제품 1개**(2-phase) 또는 1.5개(megakernel)가 최적이다. 1위의 VRAM 피크 5.9 GB(입출력 5.54 GB + 0.36 GB)도 같은 결론을 가리킨다.

## 부록 A. 검증 스크립트 요지 (D-split + fold형 CRT + fp32 HPS + δ-fold, 순수 Python)
이 문서의 [계산] 항목은 아래 구조의 스크립트로 확인했다(N=8~16, 실제 q, 소수는 2^30 아래 p ≡ 1 mod 2^17 큰 것부터). `work/proto.py`에 옮겨 oracle과 대조하면 된다.
```python
W = 1747; delta = 9699327; q = (1 << W) - delta            # ntt_prime(65536, 1747)과 동일
def plan(D, w, bb):                                          # bb: 바이트 경계 D+1개, 예 D=2: [0,110,220]
    s = [8*bb[j] - w*j for j in range(D)]                    # shift ≥ 0 이어야 함
    top = [((1 << (min(8*bb[j+1], W) - 8*bb[j])) << s[j]) for j in range(D)]   # 자릿수 상한
    c = (1 << (w*D - W)) * delta                             # Y^D ≡ c (mod q)
    worst = max(sum(top[i]*top[j]*(1 if i+j == k else c)
                    for i in range(D) for j in range(D) if i+j in (k, k+D)) for k in range(D))
    return s, c, worst.bit_length() + 16 + 1                 # need bits (N=2^16, 부호 포함)

def digits(x, D, bb, s):                                     # A_j = (바이트 창) << s_j,  Σ A_j·2^{wj} == x
    raw = x.to_bytes(220, 'little')
    return [int.from_bytes(raw[bb[j]:bb[j+1]], 'little') << s[j] for j in range(D)]

# 소수별: C_k = Σ_{i+j=k} A_i*B_j + c·Σ_{i+j=k+D} A_i*B_j  (negacyclic, mod p)
#         y[k][i] = C_k · (M/p_i)^{-1} mod p_i
# 계수별: v_k = rint(float32 Σ_i y[k][i]/p_i)
#         S   = Σ_k ( Σ_i y[k][i]·E[k][i] + v_k·F[k] ),  E[k][i] = (M/p_i)·2^{wk} mod q,  F[k] = (q − M·2^{wk} mod q) mod q
#         hi, lo = S >> W, S & (2^W − 1);  S1 = lo + hi·δ;  S2 = S1 + δ;  out = S2 − 2^W if S2 >> W else S1
```
확인된 조합: D=2 `[0,110,220]` w=880 (소수 60), D=3 `[0,73,146,220]` w=584 (41), D=4 `[0,55,110,165,220]` w=440 (32); 입력에 `q−1`, 0, 1 포함. 모두 직접 계산 `negaconv(a, b) mod q`와 일치, `S` 최대 1782 bit, `|Σy/p − rint|` 최대 7.6e-6.

## 최적화 기록 (2026-11-16, dev pod B=128 run path)

| commit | 변경 | pod ms |
|---|---|---|
| 9e2d889 | 공식 17.82 ms 제출본 | 17.39 |
| (R3Conv) | k_conv fp32 몫 축약, warp당 n-tile 1개, stage-0 twiddle을 GEMM 상수에 접음 | 17.18 |
| 231d97c | CUDA graph + programmatic dependent launch | 16.25 |
| 248cd74 | RCW=16 res 배치, k_f2 `tw_from_mont` | 15.82 |
| f4d7e2e | k_crt k-보정·몫 추정 경량화 | 15.70 |
| b77d6e3 | k_f2 swizzle 교환·barrier 짝, conv quad mma 배치 | 15.45 |
| 6de3d9a | 437-bit digit (cY 2^24.2), 소수 32 → 31 | 15.34 |
| 23ef575 | conv grid 128 (1024 unit 균등 분할) | 15.13 |
| 8859717 | crt K 16 k-step 재배치, i1→crt programmatic edge | 14.95 |
| 96004a2 | crt grid 3/4, GEMM-first warp 4 | 14.95 |
| c31f21d | conv: data를 mma A, 상수를 B로(shuffle 없는 byte 합), cv_mod 반올림 | 14.72 |
| 3dc9754 | crt reduction 재작성, 128 B line tile + L2 discard, L2 hitRatio 1.0 | 14.04 |
| 6a65430 | crt GEMM epilogue: 짝 lane 교환, lane당 store 1회 | 13.94 |
| 41162b3 | f2 plane load 단계화 | 13.89 |
| a92204f | 첫 conv, 마지막 crt를 full grid로 | 13.84 |
| 5e39ca9 | conv 첫 transpose를 stmatrix/ldmatrix로 | 13.72 |
| 62bc009 | f2 L1/L2 교환을 stmatrix/ldmatrix x4로 | 13.57 |
| 7fa5dd6 | conv loader store를 stmatrix로, transpose 주소 기준 레지스터 | 13.45 |
| 931949c | conv cv_mod 변환 1회, stage-0 미사용 twiddle load 제거 | 13.40 |

공식 결과: 96004a2 14.989 ms(11-17 adopt). 3dc9754 14.317, 41162b3 14.103, a92204f 14.091, 62bc009 13.819(adopt, 1위 탈환), 7fa5dd6 13.632(adopt), 931949c run `6afd0b0d539d634995fad754` 3/3 통과 median 13.619 ms(adopt, 1위; 2위 alakazam 13.840).

효과 없음/악화: stream·node 우선순위, crt 타일 카운터, crt grid 축소, 세 번째 b 평면(L2 초과), conv 커널 내 대기, 2 n-tile/warp, self-loading conv warp, TMA(16 B 정렬 불가), crt 압축 프래그먼트 표, twisted digit DFT(이득 0), k_f2 fp32 몫(몫 2^30 이상이라 불가), L2 prefetch, i1 융합, crt 안 i1 역 NTT(21.1 ms), 31-bit 소수로 30개(+0.8 ms), p<2^29 lazy csub(+0.1 ms), crt v·F를 reduction으로(0), conv 죽은 prime-31 lane 회수(≤0.05 ms).
추가 효과 없음/악화(11-18): megakernel/dynamic schedule(유휴 SM 3%뿐), f2→i1 PDL(+1.0 ms), plane packing(+0.07 ms, 비사용 slot은 L2를 차지하지 않음), node별 L2 window(0), f2 a-plane discard(+0.11 ms), i1 full-sector load(+0.07 ms), i1 4열 stmatrix(0), crt 16 B A-fragment load(+0.24 ms), conv self-load(+0.3~0.45 ms), conv 104 reg cap(launch 실패), f2 twiddle 128-bit read(0), fill/drain(≈0.02 ms).
추가 효과 없음(11-18 후반): conv 8 compute warp × 2 quad 교차(+0.77 ms, warp 수 부족으로 지연 은닉 실패), 16 warp + twiddle job별 load(+3.9 ms), fused add+min csub(`__viaddmin_u32`는 sm_120a에서 IADD3+VIMNMX로 컴파일되어 이득 없음), i1 마지막 csub 제거 + crt y∈[0,2p)(정확하지만 +0.02 ms). 구조 재설계 분석(work/tmp/r26plan.md): 소수 수, digit 배치, CRT 형태, tensor-core NTT, 2D 분할, cluster 융합 모두 손익분기 이하.
추가 효과 없음(11-18 마지막): f2 역방향 row factor를 i1로 이동(정확하지만 16 MB 표 +0.70 ms, 분해 표 +0.32 ms; i1 연산은 메모리 아래에 숨지 않는다), f2 plane TMA load(정확하지만 +0.17~0.20 ms; 32-bit tile은 ldmatrix 배치로 착지하지 않아 명령 수 그대로). 남은 후보 목록(work/tmp/r26plan.md)은 모두 소진했다.
11-19: 공식 1위 재탈환. 180583b(conv unit-0 병렬 cold fill, -0.22 ms) 공식 13.292 ms, f7ed2d4(k_crt8: 8-warp CRT 커널 기본값, A/B -0.11~-0.15 ms, 원인 미규명) 공식 13.244 ms(adopt, 1위; 2위 alakazam 13.273). 효과 없음: conv warp pair 지연(B, +0.04), crt reduction barrier 제거(D, +0.18), crt per-chunk early start(+0.38; polling/fence 비용), cold-start 조정(0), design A(crt를 f2 옆에 공존: +1.7~3.4 ms, 실제 공존 0~14%). 측정 사실: 채점 단일 호출은 약 2250 MHz cycle-bound(전력 제한 전)라서 energy-only 절감은 거의 반영되지 않는다(work/tmp/r31probe.md). 검토 문서: work/tmp/astra_review.md, work/tmp/fable_review.md, work/tmp/r29plan.md, work/tmp/r29bench.md.
11-19(이후): 6653b6d(k_crt8 블록 종료 시 product j+2의 a를 `prefetch.global.L2`, crt8 grid 296) A/B -0.22 ms, 공식 13.056 ms(adopt, 1위; 2위 alakazam 13.273). k_crt8이 빠른 이유: 파이프라인이 work-conserving(유휴 2.6%)이라 주기 = SM 시간 합 / 188이고, crt8 블록 쌍의 계수당 비용이 4.8% 낮다(내부 원인은 미규명). b까지 crt 끝에서 prefetch하면 f2 중 L2가 넘쳐 +0.33 ms. 효과 없음: crt8 prefetch distance 3(0). 후보: conv 안 4 unit 앞 prefetch(CV_PF=4, 4라운드 -0.07 ms).
CV_PF=4(conv loader가 unit i+4를 L2 prefetch): pod 10라운드 -0.06 ms였지만 공식 2회 13.104 / 13.085 ms로 6653b6d(13.056)보다 느려 revert(7eabd25). pod에서 0.06 ms 이하 이득인 prefetch 계열 변경은 공식 runner에서 재현되지 않을 수 있다.
11-19(저녁): b4f8e9e(k_conv quad warp의 stage 4..7 twiddle을 load 순서대로 복사한 표로 coalesce; 블록 시작 시 warp당 256 line L1 miss가 MSHR을 약 4 µs 막던 stall 제거, A/B -0.12 ms) 공식 12.947 ms. 1d2ad24(k_crt8: y load/discard를 GEMM 전용 warp 2..5만 발행, unit table 재분배; 블록 반복 시간 = 가장 긴 warp 직렬 체인, A/B -0.128 ms) 공식 12.817 ms(adopt, 1위; 2위 alakazam 13.273, 차이 3.4%). 효과 없음: 부분 누산기 2개(악화), v를 tensor-core n-tile로(-0.035 추정), 출력 store를 warp 2,3으로(0). crt8 출력 store 제거 시 -0.21 ms(상한, timing only).
crt8 출력 store 변형 9종(cache hint .cg/.wt/no_allocate, 16 B 2행 store, 대기 warp가 store, GEMM 뒤로 미룸, 128 B line 분할) 모두 +0.01~+0.15 ms로 효과 없음(work/tmp/r37_experiments.cu). store 제거 상한 -0.226 ms 중 crt 자체는 약 60%이고, crt 반복은 v warp 체인도 같은 길이라 store를 빼도 약 130 cycle만 줄어든다.
11-19(새벽, pod 없이 공식 runner로 측정): bf106ec(L1::no_allocate: conv 입력 load, i1 y store, f2 plane load) 공식 12.729. b4bb98e(crt8 B fragment load도 L1::no_allocate) 공식 12.653. 1112725(conv 입력 load에 createpolicy L2::evict_first cache_hint; k_conv spill 12 B -> 0) 공식 12.463 ms, 1위 회복(2위 alakazam 12.510). 악화: conv B fragment(af) L1::no_allocate 12.844, conv T0 twiddle을 shuffle로 공유(spill 68 B) 13.477, k_f2 두 다항식 stage 교차(Astra item 2) 12.588. conv per-warp 체인 분석: 16 compute warp 모두 약 95% busy로 재분배 여지 없음(loader 4개 +0.19, loader sleep, pair barrier 하나 제거 모두 noise).
11-19(공식 runner 추가 최적화): 2411486(crt8 출력 L2 evict_first + conv policy literal 정리) 12.451. 38d910b(k_f2 주소 immediate, pointwise csub 축소, barrier 8→5, k_i1 y를 [0,4p)로 유지) 12.344. ccba2f1(k_crt8 loader/discard 주소 factoring, SASS 6776→4240) 12.281. bfeaf9d(k_i1 16 B shared exchange, column당 shared 명령 32→20) 12.255. 778a196(k_crt8 linear tile 주소 + ring index 회전, SASS 4240→4056) 공식 12.217 ms로 1위 재탈환(2위 alakazam 12.250). 공식 동일 코드 재실행 변동은 약 0.03~0.07 ms다.
778a196 pod 검증: c4 MATCH, worst-case edge MATCH, B=128 12.414~12.444 ms. persistent k_f2(P2)는 10라운드 interleaved A/B에서 base 평균 12.457 ms 대비 E1 포함 13.195 ms(+0.738), E1 제외 13.147 ms(+0.690)로 악화했다. k_f2 twiddle 16 B pair load(T2)도 평균 12.487 ms로 base 12.464 ms보다 0.024 ms 느렸다. k_conv의 128-block compile-time specialization은 c4/edge MATCH였지만 평균 12.462 ms로 base 12.456 ms보다 0.006 ms 느렸다. k_crt8의 scored-parameter specialization은 레지스터를 126개에서 124개로 줄였지만 c4/edge MATCH 후 평균 12.478 ms로 base 12.477 ms와 같았다. 이 후보들은 제출하지 않았다.
11-19(10 ms 목표 라운드, 공식 2위: alakazam 12.001): 현재 master 프로파일은 제품당 conv 6,982 / f2 약 5,150 / crt8 약 3,815 / i1 1,813 SM-µs, 주기 101.1 µs, 정상 상태 유휴 160 SM-µs다. 버터플라이 하한(12.7 lane-bf/clk/SM)은 conv 2,275, f2 3,412, i1 1,137이다. conv phase 측정(work/tmp/r47cv): warp-job 약 8,200 cycle 중 GEMM 2,850, T0 load+stage 0..3 1,550, stage 4..7 960, 출력 staging 650, store 500, job 사이 대기 900이다. issue는 약 35%, TC는 약 25%만 쓰므로 conv는 지연·lockstep bound다. i1은 global I/O를 빼면 2,292→1,358 SM-µs로 메모리 bound다. 모두 c4/edge MATCH였지만 느렸다(4라운드 A/B): grid/prefetch 환경변수 재스윕(기본값 최적), f2 3 blocks/SM(2 교환 버퍼, 80 reg, spill 112 B, +1.237 ms), crt8 GEMM 재배치(A load 113→81, +0.257 ms), i1 free-SM 1-wave grid(+0.08 ms), conv T0 constant memory(+0.07 ms).
11-19(Opus 5.5 라운드, pod A/B, 모두 c4/edge MATCH): conv는 GEMM 제거 시 오히려 느려 GEMM이 이미 숨어 있다(V=1 7.61 vs 7.50). 남은 비용은 NTT 구간 smem 교환·barrier·staging(약 4.5 ms standalone)과 L2 상주를 만드는 store다. warp 그룹 교대 GEMM +0.19, conv L2 window/정책 변경 +0.05~+1.8, store hint +0.32~+1.8, 30-bit packing(계산상 손해), T0 L1 hint 0. f2는 지연이 아니라 명령 수 bound(warp당 3,760 명령, 곱셈 pipe 87%, 버터플라이 72%): TMA c store +0.087, Karatsuba +2.3%, csub를 conv/i1로 이동 +0.010/+0.019. i1은 전체 L2 대역폭 bound(load+store 상한 약 5.9 TB/s, store-only 3.5 TB/s; 두 번째 pass도 같은 비용): cp.async ring +0.18~+0.22, 4 blocks/SM +0.06, 128-thread block −0.006(noise), Y evict_normal +0.43. i1을 CRT에 융합하는 512×128 설계는 −0.25 ms(−0.86~+0.36) 추정에 10~13일이라 보류(work/tmp/r50_fuse.md). crt8 B fragment load를 pdl_wait 뒤로 +0.05. crt8 y buffer 4개 + tile i+3 load를 GEMM 뒤로(5f8412b, branch exp-crt4buf): pod 14라운드 −0.04~−0.05, standalone crt8 −6%, 그러나 공식 12.265 ms로 adopt 12.217보다 느려 채택하지 않았다. 주의: mode 5 knock-out graph는 `fn == prod` 조건 때문에 k_crt8 대신 k_crt로 측정되어 왔다.
11-19 저녁 공식 재측정: crt8 4버퍼(5f8412b) 12.265 / 12.340 ms, 같은 시간대 master(778a196) 재실행 12.262 ms(adopt 기록 12.217). pod의 −0.04 ms는 공식 runner에서 재현되지 않았다.
11-20 512×128 분할 + i1 융합(공식 runner만 사용, 모두 3 seed digest 통과): v1 문서 설계(k_f2 512점 행, 512 thread 1 block/SM) 14.28 ms, v2(f2 = 256점 절반 둘) 14.14, v3(2-block cluster) 24.69, v5(독립 256 thread 2 blocks/SM, stage 7을 L2로 넘김) 13.55 ms로 모두 master 12.22~12.26보다 느렸다. v5도 f2 +970 SM-µs(+19%): 512점 행의 stage 7을 열 작업 전에 끝내야 하는 분할 자체의 비용이다. i1을 없애도 최대 약 1.2 ms라 회수 불가. Astra k_cin(CRT + GS 6..0 융합, 114 reg, spill 0, v1 기반)은 24.93 ms(+12.7). 역 NTT를 GEMM warp가 직렬 처리하는 R3Fuse와 같은 약점. 융합 방향 종료(work/tmp/r51_split.md, work/tmp/r52_cin.md, branch exp-split512-*, exp-astra-cin).
측정 결론: 채점 단일 호출은 약 2250 MHz에서 cycle-bound이며 전력 제한 전에 끝난다. 명령 수, 직렬 의존 체인, shared/global 명령 수를 줄이는 변경만 안정적으로 시간을 줄인다. 가장 큰 효과는 scalar shared 접근을 stmatrix/ldmatrix로 바꾼 것과 hot loop 주소 계산을 factoring한 것이다. 현재 conv butterfly와 crt IMMA 수는 산술 하한에 가깝고, persistent f2도 실패했다. 남은 방향은 반복당 제어·주소 명령 제거와 정확한 range 완화다.
