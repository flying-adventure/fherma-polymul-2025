# 특이 산술 문헌 조사: 현재 설계를 이기는 수학이 남아 있는가 (2026-11-20)

조사 전용 문서다. 코드는 건드리지 않았고, GPU 실행도 없다.
표기: **[문헌]** = 원문에서 확인한 공식, **[계산]** = 이 조사에서 파이썬 정확 정수 연산으로 확인, **[기존 측정]** = 저장소에 이미 기록된 실측(`work/tmp/r29bench.md`, `docs/experiment_log.md`, `docs/ideas.md`), **[추정]** = 검증 안 된 추론.

## 0. 결론

**이 범위(부동소수 정확 곱, 가중 변환, 부호 있는 표현, 변환 구조 교체, 변환 횟수, 복원 축소)에서 단독으로 3%(0.37 ms)를 내는 방법은 찾지 못했다.** 종이 위 이득이 있는 것은 "자릿수 방향 가중치(IBDWT형)로 cY 곱을 없애고 pointwise 곱을 16개에서 8개로 줄이는 것" 하나뿐이고, 기대치는 합쳐서 0.05~0.15 ms(0.4~1.2%)다. 같은 계열의 4점 DFT 변형은 이미 측정돼 이득 0이었다는 점도 감안해야 한다.

이유는 세 가지로 요약된다.

1. **버터플라이 한 개의 곱셈 비용은 어떤 표현으로 바꿔도 8 사이클 아래로 내려가지 않는다.** Shoup(느린 상위 곱 1 + 하위 곱 2), fp32 FMA 몫 두 번 + 하위 곱 3, K-RED, 부호 있는 Montgomery 모두 곱셈 파이프 기준 8 사이클 이상이다(1번, 3번 항목).
2. **fp32로 정확히 다룰 수 있는 소수(약 2^21 이하)는 길이 65536 변환에 필요한 형태로 2~3개뿐이다.** 2^24 아래 전부를 써도 458비트로, 필요한 925비트의 절반이다(1번 항목).
3. **변환 횟수 12(정방향 8 + 역방향 4)는 이미 하한이다.** 줄일 수 있는 것은 변환 사이의 pointwise 곱뿐이다(5번 항목).

측정해 볼 만한 후보 순위는 10장에 있다.

## 1. 비교 기준과 용어

### 1.1 용어 풀이

- **버터플라이**: NTT(수론 변환, 정수 나머지 세계의 FFT)의 기본 단위. 값 두 개 U, V와 상수 w로 (U + wV, U − wV)를 만든다.
- **Shoup 곱**: 상수 w를 곱하고 p로 나눈 나머지를 구할 때, 미리 계산해 둔 ws = floor(w·2^32 / p)로 몫을 어림하는 방법. 곱셈 3번(상위 절반 1번, 하위 절반 2번)이 든다.
- **REDC(Montgomery 축소)**: 64비트 값을 2^32로 나눈 것과 합동인 32비트 값으로 줄이는 방법.
- **csub(조건부 뺄셈)**: 값이 범위를 넘으면 한 번 빼 주는 연산. 이 코드에서는 `min(x, x − m)` 두 명령이다.
- **cY**: 자릿수를 4개로 쪼갰을 때 넘친 자리를 되접는 상수. Y = 2^437, cY = 2^1748 mod q = 2 × 9699327 (25비트).
- **pointwise**: 변환 뒤 같은 위치의 값끼리 곱하는 단계. 여기서는 자릿수 4개끼리의 4×4 곱(곱 16개)이다.
- **IBDWT**: 자릿수마다 가중치를 곱해 "넘친 자리 처리"를 변환 안으로 흡수하는 기법(Crandall·Fagin 1994). 메르센 소수 탐색(GIMPS)에서 쓴다.

### 1.2 명령 비용 [기존 측정, r29bench]

| 명령 | 뜻 | 곱셈(FMA) 파이프 사이클 |
|---|---|---|
| IMAD | 32비트 곱의 하위 절반(+덧셈) | 2 |
| IMAD.HI / IMAD.WIDE | 상위 절반 / 64비트 전체 곱 | 4 |
| FFMA, FADD, FMUL | fp32 연산 | 1 |
| VIMNMX | 정수 min/max | 1 |
| IADD3, LOP3, SHF | 덧셈·비트 연산·시프트 | 별도 파이프, 개당 0.4~1 사이클 추가 |
| I2F, F2I | 정수↔실수 변환 | 4 |
| fp64 연산 | | 64 |

IMAD와 FFMA는 같은 파이프라 겹치지 않는다.

### 1.3 현재 설계의 비용 [계산, 코드 기준]

(계수 1개, 소수 1개)당:

| 구간 | 내용 | 곱셈 파이프 사이클 |
|---|---|---|
| 변환 12개 | 버터플라이 96개 × (IMAD.HI 4 + IMAD 2 + IMAD 2 + VIMNMX 1) | 864 |
| pointwise | IMAD.WIDE 16개(64) + cY Shoup 3개(24) + REDC 4개(24) + csub 14개(14) | 126 |
| 합 | 소수 31개에 대해 반복 | 약 990 |

- 현재 CT 버터플라이는 명령 7개(IMAD 2, IMAD.HI 1, IADD3 3, VIMNMX 1)이고 실측 10.1 사이클이다.
- **어느 커널에서 줄이느냐가 중요하다** [기존 측정]. k_f2(전체 시간의 약 29%)만 곱셈 파이프에 묶여 있다(파이프 사용률 87%). k_conv는 지연에 묶여 있고(issue 35%), k_i1은 L2 대역폭에, k_crt는 텐서 코어 지연에 묶여 있다. 그래서 산술을 줄여 시간이 줄어드는 곳은 사실상 k_f2다.
- k_f2의 (계수, 소수)당 곱셈 파이프 수요는 약 595 사이클이다: 버터플라이 48개 432, pointwise 126, 회전인자 생성 약 37. 스레드당 느린 곱 384 + 184 + 37 = 605개로, 컴파일 지표 605와 맞는다.
- **3%를 k_f2 산술만으로 내려면 k_f2 곱셈 파이프를 약 12% 줄여야 한다**(0.03 ÷ 0.29 ÷ 0.87).

## 2. 항목 1 — fp32 FMA로 만드는 정확한 모듈러 곱

### 2.1 문헌의 공식

**van der Hoeven·Lecerf·Quintin, "Modular SIMD arithmetic in Mathemagix", ACM TOMS 43(1), 2016, 3.3절 Function 16, Proposition 13** (https://arxiv.org/pdf/1407.3383). Fortin·Fleury·Lemaire·Monagan, "High-performance SIMD modular arithmetic for polynomial evaluation", 2021, 3.1절 Algorithm 2 (https://arxiv.org/abs/2004.11571)도 같은 구성이다. [문헌]

```
u = 1/p (미리 계산)
h = a × b                 (반올림된 곱)
l = fma(a, b, −h)         (반올림 오차. h + l = a×b 가 정확히 성립)
c = floor(h × u)          (몫 어림, 오차 ±1)
d = fma(−c, p, h)
e = d + l                 (그 뒤 범위 보정 1~2번)
```

- 조건: 가수(mantissa) 길이에서 1을 뺀 값을 ℓ이라 할 때 p는 최대 ℓ − 2 비트. double은 p < 2^50, **fp32는 p < 2^21**.
- 연산 수: 곱 2 + FMA 2 + 덧셈 1 + floor 1, 보정까지 SIMD 명령 10개.
- [계산] 이 순서를 정확한 유리수 반올림으로 흉내 내 p = 786433, 1179649에서 각 2만 쌍이 a×b mod p와 일치함을 확인했다. p = 13631489(2^23.7)에서는 2만 쌍 중 19쌍이 틀린다. 조건이 실제로 필요하다는 뜻이다.

**Harvey, "Faster arithmetic for number-theoretic transforms", J. Symbolic Computation 60, 2014, 3절 Algorithm 3, 4절 Algorithm 4** (https://arxiv.org/abs/1205.2926). [문헌] 조건은 p < β/4(β = 2^32이면 p < 2^30), 범위는 정방향 [0, 4p), 역방향 [0, 2p), 버터플라이당 워드 곱 3번(상위 1, 하위 2) + 덧셈·뺄셈 4번 + 조건부 뺄셈 1번. **현재 코드의 `ct`/`gs`가 정확히 이것이다.** 더 줄인 변형은 이 논문에 없다.

### 2.2 필요한 형태의 소수가 몇 개 있는가 [계산]

길이 65536 negacyclic 변환에는 p − 1이 2^17의 배수여야 한다.

| 소수 크기 상한 | 개수 | 곱의 비트 수 | 비고 |
|---|---|---|---|
| 2^21 | 2 | 39.8 | 문헌이 보장하는 fp32 범위 |
| 2^22 | 3 | 61.1 | |
| 2^23 | 8 | 174.8 | |
| 2^24 | 20 | 458.0 | 필요량 925.3의 49% |
| 2^25 | 38 | 901.1 | 아직 부족 |
| 2^26 | 60 | 1463.3 | 여기서야 충족(소수 37개) |
| 2^30 | 822 | | 현재는 위에서부터 31개(929.0비트) |

fp32 전용 채널로는 925비트를 채울 수 없다. 섞어 쓰더라도 fp32 채널이 줄 수 있는 것은 61비트(소수 2개분)다.
잔여 다항식 수로 보면, 24비트 소수가 충분히 있다고 가정해도 소수 40개 × 자릿수 4 = 160개로 지금의 124개보다 29% 많다.

### 2.3 fp32로 30비트 소수의 상위 곱을 대신할 수 있는가

**직접은 불가능하다.** Shoup 몫 q = floor(V × ws / 2^32)는 V가 32비트이므로 32비트 값이고, 나머지가 32비트 안에 남으려면 몫 오차가 2 이하여야 한다. fp32는 24비트만 맞으므로 오차가 최대 2^8쯤 된다. 저장소 기록의 "k_f2 fp32 몫(몫 2^30 이상이라 불가)"와 같은 결론이다.

**V를 16비트 둘로 쪼개면 가능하다. 이 조사에서 유도하고 확인한 공식이다.** [계산]

```
V = Vh × 2^16 + Vl                    (Vh, Vl < 2^16)
w16 = w × 2^16 mod p                  (미리 계산)
qh = rint(Vh × (w16 / p))             (fp32 FMA 1번, 몫 < 2^16 이라 fp32로 충분)
ql = rint(Vl × (w / p))               (fp32 FMA 1번)
r  = Vh × w16 + Vl × w − (qh + ql) × p    (하위 곱 3번, 32비트로 계산)
```

- [계산] 30비트 소수 3개, 각 2만 쌍(V는 0 ~ 2^32 − 1 전 범위 포함)에서 r ≡ V×w (mod p)이고 |r| < p였다.
- 정수→실수 변환(I2F, 4 사이클)은 "2^23 + x의 비트 표현 = 0x4B000000 OR x" 성질로 피할 수 있다 [계산].
- **비용: IMAD 3개(6 사이클) + FFMA 2개(2 사이클) = 8 사이클, 여기에 시프트·마스크·태그·덧셈 4개.** Shoup은 8 사이클에 추가 연산이 없다. **느린 상위 곱은 0개가 되지만 파이프 사이클은 같고 일반 명령이 4개 늘어난다. 이득 없음.**

**두 워드 표현(double-single)**: 잔여 하나를 fp32 두 개로 들고 다니는 방식. 곱 하나에 TwoProductFMA 2 + 교차항 FMA 2 + 정규화 3, 축소에 다시 비슷한 양이 들어 FP 연산 20개 안팎이다(오차 없는 변환의 연산 수는 Ogita·Rump·Oishi 2005, Joldes·Muller·Popescu 2017의 표준 구성에서 센 것 [추정: 원문 절 번호 미확인]). 8 사이클과 비교가 안 된다. 기각.

**문헌 공백**: fp32 FMA로 GPU NTT를 한 1차 문헌은 찾지 못했다. 가장 가까운 Fan 외, "Towards Faster Fully Homomorphic Encryption Implementation with Integer and Floating-point Computing Power of GPUs", IPDPS 2023, III-B절(https://zhengfangyu.github.io/assets/papers/IPDPS2023.pdf)은 fp32를 검토한 뒤 30비트 이상 모듈러스 때문에 INT32/FP64를 택했다. [문헌]

**부동소수 FFT의 반올림 한계(GIMPS 계열)**: gpuOwl/Mlucas 기록은 길이 4M에서 double 하나에 18.5비트를 싣는다(https://github.com/primesearch/Mlucas/blob/main/docs/gpuowl_stats.txt). Crandall·Fagin의 오차식(4절 식 4.5~4.6)은 저자 스스로 추측이라고 밝혔고, 최악 입력 보장이 아니다. fp32 가수 24비트에서 길이 2^16 × 자릿수 곱을 최악 입력까지 정확히 하려면 워드당 3~4비트밖에 못 싣는다 [추정]. fp64는 1/64 속도라 이미 기각됐다.

**판정: 기각.** 저장소의 실측(r29bench 3a: 순수 fp32, 비트당 처리량 0.62배. 3b: fp32 몫 + 정수 곱 혼합, 0.81배)과 문헌이 같은 방향이다.

## 3. 항목 2 — IBDWT와 그 정수판

### 3.1 문헌의 공식

**Crandall·Fagin, "Discrete weighted transforms and large-integer arithmetic", Math. Comp. 62, 1994, 6절 식 6.5~6.9.** [문헌] 2^q − 1을 법으로 길이 N 순환 곱을 할 때:

```
e_j = ceil(q × j / N)
자릿수 j의 폭 = e_(j+1) − e_j        (두 가지 폭이 섞인다)
가중치 a_j = 2^(e_j − q×j/N)          (1 이상 2 미만의 무리수)
z = (1/a) × 순환곱(a×x, a×y)          → 넘친 자리가 자동으로 접힌다
```

같은 논문 5절 식 5.11~5.13의 "직각(right-angle) 변환"은 길이 2L 실수 negacyclic 곱을 길이 L 복소 변환으로 접는다: X_j = x_j + i × x_(j+L), 가중치 A^j (A^L = i).

**정수판은 발표돼 있다.** Harvey·van der Hoeven·Lecerf, "Even faster integer multiplication", J. Complexity 36, 2016, 9.2절 (https://arxiv.org/abs/1407.3360). 보조 법 P에서 θ^N = 2인 θ를 잡아 가중치 a_j = θ^(N×e_j − n×j)를 쓴다. [문헌] 이 문헌이 밝히는 효과는 "패딩 2배를 없앤다"이지, 이미 길이 N인 변환의 버터플라이 수를 줄이는 것이 아니다.

### 3.2 X 방향(negacyclic 비틀기)에 적용

현재 코드는 비틀기 ψ^j를 회전인자에 합쳐 넣은 변환을 쓴다. 비틀기 비용은 이미 0이다. 줄일 것이 없다.

### 3.3 자릿수 방향(Y^4 ≡ cY)에 적용

**가변 폭 자릿수로 범위를 줄이는 효과는 없다.** [계산]

| 자릿수 구성 | 되접는 상수 | 필요 비트(부호 포함, 여유 제외) |
|---|---|---|
| 현재 바이트 창(시프트 0, 3, 6, 1) | 2δ (25비트) | 921.30 |
| 정확히 437비트 × 4 | 2δ | 916.79 |
| IBDWT식 437, 437, 437, 436 | δ (24비트) | 915.21 |
| (가상) 되접는 상수가 1 | 1 | 893.00 |

소수 30개의 곱은 899.07비트다. IBDWT식 폭 조정은 1.6비트를 줄일 뿐이라 소수 수가 31에서 바뀌지 않는다. 되접는 상수가 85 이하가 돼야 30개로 줄어드는데, q = 2^1747 − 9699327의 δ가 24비트이고 2δ = 2 × 3² × 11 × 97973에는 4제곱 인수가 없어서, 2의 거듭제곱을 밑으로 하는 한 불가능하다.

밑을 2의 거듭제곱이 아닌 수로 바꿔 되접는 상수를 작게 만드는 방법은 PMNS/AMNS(다항식 모듈러 수 체계)다. Bajard·Imbert·Plantard, "Modular number systems: beyond the Mersenne family", SAC 2004, 2절 정의 1~2(γ^n mod P가 작은 수 c가 되도록 γ를 잡고, 값을 γ의 n차 미만 다항식으로 표현. 계수 상한 ρ는 P^(1/n) 이상), 부호 있는 판은 Didier·Dosso·Véron, J. Cryptographic Engineering 10, 2020, 2절 명제 1(ρ는 p^(1/n) / 2 이상). [문헌] 계수 크기는 q^(1/4) 근처로 유지되지만, 그 표현으로 들어가는 변환이 선형이 아니다. 원 논문 6.1절은 (x, 0, …, 0)에서 시작해 계수 축소 알고리즘을 돌리고, 2020년 논문 2.2.1절 Algorithm 2는 Montgomery 스케일을 곱한 뒤 ρ진 전개와 다항식 곱·내부 축소를 한다. 지금은 "바이트 × 상수" 선형 사상 한 번(텐서 코어 GEMM, 출력당 55바이트)으로 끝나는 변환이, 계수 전체 220바이트와 몫 벡터를 입력으로 하는 다중 정밀 곱으로 바뀐다. 얻는 것은 소수 1개(실측 기준 약 0.14 ms)다. 기각 [추정: 변환 비용은 MAC 수 어림].

**가중치로 cY 곱을 흡수하는 것은 가능하다.** p마다 θ^4 ≡ cY (mod p)인 θ를 잡고 자릿수 d에 θ^d를 곱해 두면(변환 GEMM의 상수에 접으므로 공짜), 자릿수 곱이 "cY로 되접는 곱"에서 순수 순환 곱으로 바뀐다. 이것이 IBDWT의 정수판을 자릿수 방향에 쓴 것이다. 자세한 비용은 5번 항목에서 다룬다. 저장소 기록에 "twisted digit DFT(이득 0)"로 한 번 측정돼 있다는 점은 미리 밝힌다.

**판정: 범위 축소 효과 없음. cY 곱 흡수는 5번 항목의 후보로 넘김.**

## 4. 항목 3 — 부호 있는 표현, 여분 표현으로 조건부 뺄셈 없애기

### 4.1 문헌의 공식과 곱셈 수

| 방법 | 출처 | 공식 | 범위 | 곱 수(상위 H, 하위 L) |
|---|---|---|---|---|
| 부호 있는 Montgomery | Seiler, ePrint 2018/039, 3.1절 Algorithm 3 | m = center(A0 × q^-1), r = A1 − floor(m×q / R) | −q < r < q, 입력은 절댓값 R×q/2 미만 | 이미 있는 곱에 대해 1L + 1H, 곱 포함 2L + 2H |
| 상수 곱 최적화 | Lyubashevsky·Seiler, NTTRU, TCHES 2019(3), 4.2절 | r = mulhi(b, c) − mulhi(mullo(b, c×q^-1), q) | −q < r < q | **1L + 2H** |
| K-RED | Longa·Naehrig, ePrint 2016/504, 3절 | q = k×2^m + 1, C0 = C mod 2^m, C1 = floor(C / 2^m), D = k×C0 − C1 ≡ k×C | 절댓값 q + 절댓값 C / 2^m 미만 | 축소만 0H + 1L (k가 작으면 시프트) |
| K-RED-2x | 같은 곳 | D = k²×C0 − k×C1 + C2 ≡ k²×C | | 0H + 2L |
| 초과량 추적 | Scott, ePrint 2017/727, 2절·3.3절 | 값마다 "q의 몇 배 미만인가"를 정적으로 추적, 넘칠 때만 축소 | | 축소 일정만 바꿈 |
| Shoup(현재) | Harvey 2014 | 위 2.1절 | [0, 4p) | **1H + 2L** |

(출처 URL: https://eprint.iacr.org/2018/039 , https://eprint.iacr.org/2019/040 , https://eprint.iacr.org/2016/504 , https://eprint.iacr.org/2017/727)

### 4.2 이 GPU의 32비트 워드에서 정직하게 세기

- **NTTRU형 1L + 2H**: 4 + 4 + 2 = 10 사이클. Shoup은 8 사이클. 조건부 뺄셈을 없애도 1 사이클(VIMNMX)과 일반 명령 1개를 버는 것뿐이라 손해다. [기존 측정] r29bench 2c: 비트당 처리량 0.62배.
- **K-RED**: Longa·Naehrig의 실제 사용처는 q = 12289 = 3 × 2^12 + 1 (14비트, k = 3)이다. 30비트 소수에서 m = 17이면 k는 13비트다. [계산] p = 1073479681(k = 8190)에서 K-RED-2x의 결과는 최대 2^43이라 32비트에 들어가지 않는다. 세 번 접어야 하고, 그러면 IMAD.WIDE 4 + IMAD 3개 6 = 10 사이클 이상에 64비트 시프트가 붙는다. k가 작은 30비트 소수는 없다(기존 조사: k가 16 이하인 것 9개 중 정확히 30비트인 것 0개).
- **특수형 소수로 q×p를 시프트로**: Tosun 외, "Optimized FPGA Architecture for Modular Reduction in NTT", LightSec 2025(https://doi.org/10.1007/978-3-032-15541-2_7)는 q = k×2^ω + 1, k가 2의 거듭제곱 서너 개의 합·차인 32비트 소수에서 곱 2개(1H + 1L)로 끝낸다. FPGA 결과다. [기존 측정] 이 GPU에서는 컴파일러가 시프트를 다시 IMAD 하나로 합치고, 강제로 시프트를 쓰면 7.5 대 6.3으로 더 느리다. 그런 형태의 30비트 소수도 약 16개뿐이다.
- **부호 있는 Shoup(더하기를 IMAD에 접기)**: [기존 측정] r29bench 1c/1d, r30bf. 버터플라이 명령 4개로 줄지만 범위가 한 단계에 0.75p씩 자라서 소수를 2^28.24 아래로 내려야 하고(34개 필요), k_f2 안에서 잰 정방향 비율 0.846, 역방향 1.0, pointwise 1.08로 전체 0.90. 필요치 0.836에 못 미쳐 기각됐다.
- **30비트 소수 + 32비트 워드에서 csub 없는 닫힌 범위**: 여유가 2비트([0, 4p))뿐이라 합 가지는 단계마다 2p씩 자란다. 음수를 허용하면 Shoup의 부호 없는 몫 가정이 깨져 몫 편향 보정이 필요하고, 그 결과 범위가 5p까지 가서 2^32를 넘는다 [계산: 범위 산수]. 문헌에도 이 조건에서 csub를 없애는 구성은 없다.
- **상위 곱을 근사하는 방법**: Hwang·Kim·Seo, "Multiplying Polynomials without Powerful Multiplication Instructions", TCHES 2025(1), 4.1절은 상위 곱 하나를 더 작은 곱 3개로 바꾼다. 곱셈기가 약한 CPU용이고 총 곱 수는 늘어난다. [문헌]

**판정: 기각.** 3개 미만의 절반 곱으로 임의 회전인자 곱을 끝내는 일반 방법은 문헌에 없다(특수형 소수 제외). 저장소 실측과 일치한다. [기존 측정] csub를 지워도 시간이 거의 줄지 않았다는 기록(p < 2^29 실험)도 같은 결론을 가리킨다.

## 5. 항목 4 — 곱셈과 덧셈의 균형을 바꾸는 변환 구조

### 5.1 접선 FFT, split-radix

**Bernstein, "The tangent FFT", AAECC 2007, 4~5절** (https://cr.yp.to/arith/tangentfft-20070919.pdf), **Johnson·Frigo, "A modified split-radix FFT with fewer arithmetic operations", IEEE TSP 55(1), 2007, 식 1, 4, 5, 13** (https://fftw.org/newsplit.pdf). [문헌]

복소 입력 길이 n = 2^ℓ에 대한 실수 연산 수(복소 곱을 실수 곱 4 + 덧셈 2로 셀 때):

```
접선 FFT:    곱 (10/9)nℓ − (76/27)n − …,   덧셈 (8/3)nℓ − (16/9)n + …
split-radix: 곱 (4/3)nℓ − (38/9)n + …,     덧셈 같음
split-radix(복소 곱을 실수 곱 3 + 덧셈 3으로 셀 때): 곱 nℓ − 3n + 4, 덧셈 3nℓ − 3n + 4
```

이 절약은 두 가지에 기대고 있다. (가) i를 곱하는 것이 공짜(실수부·허수부 교환)이고, (나) 회전인자 cos + i sin을 cos × (1 + i tan)으로 쪼개 실수 곱 2개로 끝낸다. **소수체 F_p에는 실수부·허수부가 없으므로 둘 다 성립하지 않는다.** 기존 조사(research_arithmetic.md 2절)의 "일반 radix-4, split-radix는 F_p에서 8N 그대로"가 이 때문이다.

### 5.2 확장체 F_(p²) (p ≡ 3 mod 4, i² = −1)

여기서는 (가), (나)가 대수적으로 그대로 성립한다. 그래서 실제로 따져 봤다.

- **근 조건**: 실수 계수 N개를 직각 변환으로 복소 N/2점에 접으려면 위수 2N = 2^17인 원소가 필요하고, p ≡ 3 mod 4에서는 2^16이 p + 1을 나누면 된다. [계산] 그런 소수는 2^30 아래 1630개, 2^31 아래 3169개. 공급은 충분하다.
- **Crandall의 DGT가 정확히 이것이다**: Crandall, "Integer convolution via split-radix fast Galois transform", 1999, 1~3절 (https://www.reed.edu/physics/faculty/crandall/papers/confgt.pdf). [문헌]

N = 65536, 복소 길이 n = 32768, ℓ = 15일 때 변환 하나의 F_p 곱 수 [계산]:

| 방식 | F_p 상수 곱 | 덧셈·뺄셈 | 비고 |
|---|---|---|---|
| **현재: F_p radix-2, 비틀기 합침** | **8N** | **16N** | 정방향은 단계 0을 접어 7.5N |
| F_p Winograd radix-16 | 7N | 18.5N | 범위 관리 연산이 늘어남(실험 3) |
| F_(p²) radix-2, 복소 곱 = 실수 곱 3 | 15 × (N/4) × 3 = 11.25N | 16N보다 많음 | 손해 |
| F_(p²) split-radix (순환) | 6N | 21N | 직각 가중치 N/2개(복소) = 1.5N이 빠져 있음 |
| F_(p²) split-radix + 직각 가중치 | 약 7.5N | 약 21N | negacyclic에 필요한 형태 |
| F_(p²) 접선 FFT (순환, 4곱 관례) | 6.93N | 19.1N | 위와 같은 주의 |

- 곱 절약은 많아야 6%(8N → 7.5N)이고 덧셈은 31% 늘어난다. Winograd radix-16(7N)보다도 못하다.
- pointwise가 복소 곱으로 바뀌어 자릿수 곱 16개가 계수당 IMAD.WIDE 32개가 된다(현재 16개). 다만 F_(p²)에서는 i가 공짜라 5번 항목의 4점 분할을 곱 없이 할 수 있어 계수당 8개까지 줄일 수 있다.
- **블록 구조와 맞지 않는다.** 6N이라는 수는 재귀 전체에 걸친 L자형 버터플라이에서 나온다. 현재 파이프라인은 256 × 256으로 쪼개 스레드가 8~16개 값을 레지스터에 들고 도는 구조다. 그 블록마다 가중치를 따로 곱하는 형태로 세면, 복소 16점 블록 하나가 가중치 15개 × 3 + 핵 20 = 실수 곱 65개, 실수 값 32개에 4단계이므로 값·단계당 0.508로 현재의 0.5와 같다 [계산]. 즉 절약이 사라진다.
- 유한체 위 접선 FFT의 구현 문헌은 찾지 못했다. 위 수치는 복소 FFT의 연산 수를 대수적으로 옮긴 것이다 [추정: 구현 검증 없음].

**판정: 기각.** 세 변환 커널, 표, 소수 집합을 전부 새로 쓰는 일이고, 종이 위 이득이 Winograd보다 작다. Winograd 8점 묶음(실험 3)이 빨라지지 않으면 같은 맞바꿈(곱 감소, 덧셈·csub 증가)인 이 방향도 끝이다.

### 5.3 Mersenne-31과 원(circle) FFT

- **p = 2^31 − 1**: p − 1 = 2 × 3² × 7 × 11 × 31 × 151 × 331이라 F_p 안에는 2^17차 근이 없다. p + 1 = 2^31이므로 F_(p²)에는 있다 [계산]. 축소는 곱 없이 된다: s = (z AND p) + (z >> 31), 필요하면 p를 한 번 뺀다(Stwo 구현 `m31.rs` 50~60행, https://docs.rs/stwo/latest/src/stwo/core/fields/m31.rs.html). 확장체 곱은 실수 곱 4 + 덧셈 2(같은 저장소 `cm31.rs`), Karatsuba로 곱 3 + 덧셈 5. [문헌]
- **u32 연산으로 센 버터플라이**: 복소 버터플라이 하나(실수 값 4개)에 IMAD.WIDE 4개(16 사이클) + 64비트 시프트·마스크·덧셈 6개 + 덧셈·뺄셈 4개. F_p Shoup은 같은 4개 값에 버터플라이 2개 = 16 사이클에 추가 연산 0개. **같은 사이클에 일반 명령이 6개 더 든다.** 단계 수는 15 대 16으로 6% 적지만 pointwise가 두 배다.
- **채널 수**: 이런 값싼 축소가 되는 소수는 사실상 M31 하나다. [계산] 2^31 − 1 − m × 2^16 꼴(p + 1이 2^16의 배수) 소수는 m < 256에서 22개지만, m이 0이 아니면 접는 상수가 2^16 × m + 1이라 접기 한 번에 IMAD가 들고 두세 번 접어야 해서 REDC와 같아진다. **31비트 채널 1개로는 의미가 없다.** 31비트 소수는 지연 범위를 잃는다는 실측(+0.8 ms)도 있다.
- **원 FFT**: Haböck·Levit·Papini, "Circle STARKs", ePrint 2024/278, 4절 정의 4, 4.2절, 부록 D Algorithm 1 (https://eprint.iacr.org/2024/278). 버터플라이는 (u + t×v, u − t×v)로 곱 1 + 덧셈 2, 전체 (N×n/2) 곱. 비용은 보통 NTT와 같다. 그러나 이 변환이 다루는 것은 x² + y² = 1 위의 함수 공간(기저 y^j0 × Π v_k(x)^jk)이고, 그 안의 곱은 (A + yB)(C + yD) = AC + (1 − x²)BD + y(AD + BC)다. **X^N + 1을 법으로 하는 다항식 곱이 아니다.** RNS 채널로 쓰려면 기저 변환이 추가로 필요하다. [문헌] 기각.
- **BabyBear(2^31 − 2^27 + 1), KoalaBear(2^31 − 2^24 + 1)**: [계산] 둘 다 소수이고 p − 1에 2가 27개, 24개 들어 있어 근 조건은 만족한다. 그러나 31비트이고 두 개뿐이다. 기각.

### 5.4 ECFFT, Bruun

- **ECFFT**: Ben-Sasson·Carmon·Kopparty·Levit, "Elliptic Curve Fast Fourier Transform (ECFFT) Part I", arXiv 2107.08473, 6.1~6.2절. 곱은 "평가값 표현"에서 EXTEND 두 번 + 점별 곱 n개로 O(n log n)이지만, 계수 표현에서 들어가고 나오는 ENTER/EXIT가 각각 O(n log² n)이다. 근이 없는 체를 위한 방법이다. 근이 있는 우리 경우에는 손해다. [문헌] 기각.
- **Bruun형 분해**: Blake·Gao·Mullin, AAECC 4, 1993, Theorem 1은 p ≡ 3 mod 4에서 X^(2^k) + 1의 삼항식 인수분해를 준다. 버터플라이 비용은 Chen·Chung·Hwang·Liu·Yang, ePrint 2023/541, 3.3.3~3.3.4절: 일반 Bruun은 값 4개당 곱 4 + 덧셈 6, 즉 **계수당 곱 1 + 덧셈 1.5**. radix-2는 계수당 곱 0.5 + 덧셈 1. [문헌] 근이 없는 체에서 쓰는 방법이고, 근이 있으면 두 배 비싸다. 기각.

**항목 4 판정: 전부 기각.**

## 6. 항목 5 — 변환 횟수와 pointwise 곱 (유일하게 남는 후보)

### 6.1 변환 횟수 12는 줄지 않는다

- 소수 하나에서 피연산자 a는 서로 독립인 잔여 다항식 4개(자릿수 4개)다. 어떤 쌍선형 알고리즘을 쓰든 출력 4개(C_0 ~ C_3 mod p)를 정하려면 X 방향 점마다 a 쪽 선형결합 4개, b 쪽 4개가 필요하다. 선형결합으로 바꿔도 변환해야 할 다항식 수는 4 + 4, 역방향은 4다.
- 자릿수 수 ND와 소수 수 K를 바꿔도 총 변환 수 3 × ND × K의 하한은 3 × (2 × 1747 + 47 × ND) / 30이다. ND = 1일 때 354, 현재 372. 차이 5%는 GEMM 증가로 상쇄된다는 것이 저장소의 r29 모델 결론이다.
- "결과 mod q만 필요하다"는 사실로 역변환 수를 줄이는 것도 안 된다. mod q 축소는 계수별 비선형 연산(반올림)이라 변환 영역에서 할 수 없다. 7장 참조.

### 6.2 Y^4 − cY의 근에서 평가하기: pointwise 곱 16 → 8

**필요한 근이 있는 소수의 수** [계산] (2^30 아래, p − 1이 2^17의 배수인 822개 중):

| 조건 | 2^30 아래 | 그중 (2^29.5, 2^30) | 큰 것부터 31개의 곱 | 최소 소수 |
|---|---|---|---|---|
| 조건 없음(현재) | 822 | 245 | 929.01비트 | 2^29.939 |
| cY가 제곱잉여 (Y² = ±s로 2갈래) | 399 | 115 | 928.15비트 | 2^29.877 |
| cY가 4제곱잉여 (θ^4 = cY) | 199 | 57 | **926.73비트** | 2^29.760 |

필요량은 코드 기준 925.30비트(부호 1 + 반올림 여유 4 포함)다. **4제곱잉여 소수 31개로 충족된다**(여유 1.43비트). cv_mod의 하한 2^29.5도 지킨다.

**구성** (p마다 θ^4 ≡ cY):

1. **가중치**: 자릿수 d의 변환 상수에 θ^d를 곱해 둔다. a, b 양쪽 모두. GEMM 상수만 바뀌므로 실행 비용 0.
   그러면 C'_k = Σ(i + j ≡ k mod 4) A'_i × B'_j = θ^k × C_k 가 된다. **cY를 곱하는 Shoup 3개가 사라진다.**
2. **곱 없는 2갈래 분할**(선택): Z^4 − 1 = (Z² − 1)(Z² + 1).
   ```
   â0 = a'0 + a'2,  â1 = a'1 + a'3        (Z² = +1 쪽)
   ǎ0 = a'0 − a'2,  ǎ1 = a'1 − a'3        (Z² = −1 쪽)   b도 같음
   u0 = â0×b̂0 + â1×b̂1,   u1 = â0×b̂1 + â1×b̂0
   v0 = ǎ0×b̌0 − ǎ1×b̌1,   v1 = ǎ0×b̌1 + ǎ1×b̌0
   C'_0 = (u0 + v0)/2,  C'_2 = (u0 − v0)/2,  C'_1 = (u1 + v1)/2,  C'_3 = (u1 − v1)/2
   ```
   곱 8개. 1/2은 b 쪽 스케일 상수에 접는다. u ± v는 64비트 누산기끼리 더하고 뺀 뒤 REDC 4번이면 된다.
3. **가중치 되돌리기**: C_k = θ^(−k) × C'_k (k = 1, 2, 3). 출력 자릿수마다 다른 상수라 입력 쪽에 접을 수 없다(접을 수 있는 것은 1의 4제곱근뿐이다). 역변환 GS 단계 하나에서 합 가지에 곱을 하나 더하고 차 가지는 회전인자에 합치면, 다항식당 N/2번, 즉 **(계수, 소수)당 Shoup 1.5개**다. CRT 상수에 접는 것은 안 된다(θ가 소수마다 다른 값이라 정수로 일관되지 않고, 접으면 반올림 보정 v가 35비트 정확도를 요구한다).

[계산] 확인한 것:
- 4제곱잉여 소수 31개 전부, 각 1500쌍(극단값 0, p − 1 포함)에서 세 가지 형태 모두 원래의 4×4 + cY 접기 결과와 일치.
- 가중치만 쓴 형태(곱 16개): 현재의 지연 범위(a < p, b0·b1 < 4p, b2·b3 < 2p) 그대로 누산기 최댓값이 12p² 미만. REDC 조건(3p × 2^32 미만)을 만족한다. csub를 늘릴 필요가 없다.
- 2갈래 형태(곱 8개): a 쪽 [0, p), b 쪽 [0, 2p)이면 누산기 합이 8p² 미만으로 조건 만족.
- 곱 6개 형태(Z² = 1 쪽을 Z = ±1로 더 쪼갬): 항등식은 맞지만 누산기가 REDC 범위를 넘는다(실측 3.38 대 한계 3). 피연산자를 더 줄여야 해서 csub가 늘어난다.
- GS 단계 하나에서 (u + v) × λ, (u − v) × (w × λ)로 바꾸면 그 뒤 출력 전체가 λ배가 된다(N = 16 모형, 모든 단계 위치에서 확인).
- Y² = ±s만 쓰는 형태(제곱잉여 소수, cY Shoup 2개 유지)도 31개 소수에서 일치.

### 6.3 정직한 비용 비교

k_f2의 (계수, 소수)당 pointwise:

| 형태 | IMAD.WIDE | Shoup | REDC | csub | 곱셈 파이프 사이클 | 다른 곳의 추가 |
|---|---|---|---|---|---|---|
| **현재** | 16 | 3 (cY) | 4 | 14 | **126** | 없음 |
| 가중치만 | 16 | 1.5 (되돌리기) | 4 | 14 | 114 (−12) | 없음 |
| 가중치 + 2갈래 | 8 | 1.5 | 4 | 16 | **84 (−42)** | 분할 덧셈·뺄셈: 피연산자당 4개. 64비트 덧셈·뺄셈 4쌍 |
| 4점 완전 분할(i 사용) | 4 | 3 + 되돌리기 1.5 | 4 | 더 많음 | 약 76 | i 곱 때문에 덧셈·csub 다수 |

- 가중치 + 2갈래는 k_f2의 곱셈 파이프 수요를 595에서 553으로 7.1% 줄인다. 스레드당 느린 곱은 605에서 529가 된다.
- **분할 덧셈·뺄셈을 어디서 하느냐가 성패를 가른다.**
  - **k_f2 안에서 하면 이득이 거의 없다.** 값들이 [0, 4p) 지연 범위라 더하기 전에 csub가 필요하다. 세어 보면 csub 14 → 24, 덧셈·뺄셈 +16이라 명령 수가 오히려 약 28개 늘고 곱셈 파이프는 22 사이클만 준다. k_f2는 명령 수에 묶여 있으므로 0에 가깝다. **기록된 "twisted digit DFT 이득 0"과 맞는 계산이다.**
  - **k_conv에서 축소 전에 하면 csub가 필요 없다.** GEMM 누산값(lo, hi)은 아직 정수이므로 자릿수 d와 d + 2의 것을 그대로 더하고 뺀 뒤 cv_mod를 하면 된다. 추가는 (계수, 소수)당 덧셈·뺄셈 16개(피연산자 2개 × 값 4개 × lo·hi)다. cv_mod의 입력 상한이 2^31 근처라 몫이 2^18까지 커지므로 오차 증명을 다시 해야 한다.
  - 걸림돌: 현재 k_conv는 자릿수 쌍을 (0,1), (2,3)으로 묶고 한 번에 한 자릿수(x[16])만 레지스터에 둔다. (0,2), (1,3)으로 묶고 두 자릿수의 32개 값을 동시에 들어야 한다. 레지스터 한도 96에서 spill 위험이 있다.
- **기대 시간** [추정]: k_f2가 5,150 SM-µs(전체의 약 29%), 곱셈 파이프 의존 87%라고 두면 상한은 −0.22 ms. k_conv 쪽 추가 연산(작업당 warp 명령 약 128개, k_conv의 약 3%)이 0.05~0.15 ms를 되가져간다. **순 기대치 −0.05 ~ −0.15 ms.** 가중치만 쓰는 형태는 상한 −0.06 ms로, 공식 러너의 재실행 변동(0.03~0.07 ms)과 같은 크기다.

**판정: 측정 후보(순위 1, 2). 단 3%에는 못 미친다.**

## 7. 항목 6 — 복원 작업 줄이기

- **현재 방식이 이미 "법 q에 대한 명시적 CRT"다.** Bernstein·Sorenson, "Modular exponentiation via the explicit Chinese remainder theorem", Math. Comp. 76, 2007, 2절 Theorem 2.1~2.2, 3절 Theorem 3.1 (https://cr.yp.to/antiforgery/meecrt-20060914-ams.pdf): 절댓값 u < P/2이면 u mod m = Σ t_i × (P/p_i mod m) − r × (P mod m), r = round(Σ t_i / p_i). 고정 정밀도로 r을 구하는 쪽은 절댓값 u < P/4와 2^a ≥ 2s(s는 법의 수)를 요구하고, r = floor(3/4 + 2^(−a) × Σ floor(2^a × t_i / p_i))다. [문헌] k_crt의 "E = (M/p) × Y^k mod q를 곱해 더하고 v × F를 보정"이 이것이다.
- **부동소수 보정**: Halevi·Polyakov·Shoup, ePrint 2018/117, 2절 식 2, 2.2절: v = round(Σ y_i / q_i). 합이 반정수에서 오차보다 멀리 떨어져 있어야 정확하다. double 오차는 항 32개 이하에서 2^−48 미만으로 제시하고, 반정수에 너무 가까우면 더 높은 정밀도로 다시 계산하라고 한다. [문헌] 현재 코드는 여유 4비트로 이 조건을 항상 만족시킨다. 여유를 0.01비트로 줄여도 필요량이 921.3이 될 뿐 소수 수(31)는 그대로다 [계산].
- **Garner 혼합 기수**: 소수 31개에 대해 순차 모듈러 곱 465번(자릿수당). 병렬성이 없고 느린 곱이 늘어난다. 기각.
- **"출력 3680비트 중 1747비트만 필요"**: 네 출력 C_k는 각각 921비트 정수이고, 그 정수값을 알아야 Y^k를 곱해 접을 수 있다. C_0 + Y × C_1처럼 미리 합치면 1360비트가 되어 소수 31개의 범위(929비트)를 넘는다. 합치려면 정방향부터 소수가 46개 이상 필요하다. 정보량 하한(1747비트 = 잔여 59개)과 실제(124개)의 차이는 "곱을 접기 전의 값이 두 배 길다"는 쌍선형 곱의 성질에서 오고, 변환 영역에서 mod q를 할 수 없는 한 없앨 수 없다.
- **여분 법으로 순위 계산(Shenoy·Kumaresan)**: 2의 거듭제곱을 법으로 한 채널이 따로 필요한데, 그 법에서는 NTT 근이 없다. 기각.

**판정: 새로 줄일 것이 없다.**

## 8. 부수 관찰 (범위 가장자리)

**REDC를 곱-덧셈 한 번으로**: 현재 `redc64`는 `hi − umulhi(lo × pinv, p) + p`로 IMAD, IMAD.HI, IADD3 세 명령이다. m = lo × (−p^-1) mod 2^32로 두고 (v + m × p)의 상위 워드를 취하면 하위 32비트가 정확히 0이 되어 올림이 자동으로 들어간다. 64비트 누산기를 addend로 받는 곱-덧셈 한 번(IMAD.WIDE 또는 64비트 addend를 받는 IMAD.HI)이면 IADD3가 빠진다. [계산] 소수 3개 × 20만 값에서 결과가 [0, 4p)이고 기존 값과 합동임을 확인. REDC당 일반 명령 1개, (계수, 소수)당 4개 절약. **먼저 SASS를 보고 컴파일러가 이미 그렇게 내는지 확인해야 한다.** 기대치는 0.03 ms 이하다.

## 9. 직접 확인한 것 목록

스크립트는 스크래치패드에 있다(`v1.py` ~ `v5.py`, 세션 한정).

| 확인 | 결과 |
|---|---|
| 2^1748 mod q = 2 × 9699327, 코드와 같은 방식의 필요 비트 | 925.30 (바이트 창, 여유 포함) |
| p ≡ 1 (mod 2^17) 소수 수 | 2^31 아래 1586, 2^30 아래 822, 2^24 아래 20(458.0비트), 2^22 아래 3 |
| cY의 제곱잉여·4제곱잉여 소수 수와 31개 곱 | 399개 / 928.15비트, 199개 / 926.73비트 |
| δ, 2δ, 4δ, 8δ가 완전제곱인가 | 모두 아님. δ = 3² × 11 × 97973 |
| p ≡ −1 (mod 2^16) 소수 수 | 2^30 아래 1630, 2^31 아래 3169 |
| M31, BabyBear, KoalaBear | 소수. M31은 p − 1에 2가 1개, p + 1 = 2^31 |
| fp32 Function 16 | p < 2^21 표본에서 정확, 2^23.7에서 오답 발생 |
| fp32 몫 2개 + 하위 곱 3개 (30비트 소수) | 정확, 절댓값 r < p |
| K-RED-2x를 30비트 소수에 | 결과 2^43, 32비트 초과 |
| 접선 FFT·split-radix 공식에 n = 2^15 대입 | 6.93N, 6N(3곱 관례), 덧셈 19.1N ~ 21N |
| 자릿수 가중치·2갈래·6곱 형태의 항등식과 누산기 범위 | 6.2절 |
| GS 단계 하나에 스케일 접기 | 성립 |
| REDC 곱-덧셈 형태, 실수 태그 비트 성질 | 성립 |

확인하지 못한 것: GPU 실행 전부, SASS, 기존 "twisted digit DFT" 실험이 정확히 어떤 형태였는지(기록에 한 줄뿐이다), F_(p²) 접선 FFT의 실제 구현 비용, Ogita·Rump·Oishi와 Joldes·Muller·Popescu 원문의 절 번호.

## 10. 측정해 볼 만한 후보 (최대 5개 중 3개만 남음)

| 순위 | 바꿀 것 | 기대 이득과 가정 | 무엇이 나오면 접는가 |
|---|---|---|---|
| 1 | **자릿수 가중치만**: 소수를 cY의 4제곱잉여 31개로 교체, 변환 상수에 θ^d 접기, k_f2에서 cY Shoup 3개 삭제, 역방향 GS 단계 하나(회전인자 종류가 가장 적은 단계)에 θ^(−k) 되돌리기 추가 | k_f2 곱셈 파이프 −2%, **−0.02 ~ −0.06 ms**. 가정: 되돌리기용 회전인자 변형을 만드는 비용이 스레드당 Shoup 3개 이하 | k_f2 단독 시간이 1% 이상 줄지 않으면 종료. 최소 소수가 2^29.76으로 내려가며 cv_mod나 CRT의 0 건너뛰기 배치가 나빠지면 종료. 기존 twisted 실험이 이미 이 형태였다면 건너뜀 |
| 2 | **1에 더해 곱 없는 2갈래 분할**: k_conv에서 자릿수 d와 d + 2의 GEMM 누산값을 축소 전에 더하고 빼기, k_f2 pointwise를 곱 8개로 | k_f2 곱셈 파이프 −7.1%, 상한 −0.22 ms, k_conv 추가분을 빼고 **−0.05 ~ −0.15 ms**. 가정: k_conv가 두 자릿수를 spill 없이 들 수 있고, cv_mod가 2^18 크기의 몫에서도 증명됨 | k_conv에 spill이 생기거나 k_conv 단독 시간이 1.5% 이상 늘면 종료. 분할을 k_f2 안으로 옮기는 변형은 계산상 0이므로 시도하지 않음 |
| 3 | **REDC를 곱-덧셈 한 번으로**(8장) | (계수, 소수)당 IADD3 4개, **0.03 ms 이하**. 가정: 컴파일러가 아직 그렇게 내지 않음 | SASS에서 이미 2명령이면 종료 |

- 세 후보의 기대치를 모두 더해도 0.1 ~ 0.2 ms로, 필요한 0.37 ms에 못 미친다.
- 기준 재실행 변동이 0.03 ~ 0.07 ms이므로 1번과 3번은 단독으로는 판별이 어렵다. 2번까지 합쳐 한 번에 재는 편이 낫다.
- **전면 재작성이 필요한 것**(F_(p²) split-radix DGT, fp32 소수 채널, PMNS 자릿수)은 순위에 넣지 않았다. 각각 변환 커널 3개와 표, 소수 집합, 범위 증명을 새로 써야 하고(1~2주), 정당화하려면 최소 0.37 ms(3%)의 순이득이 필요한데 종이 위 곱셈 절약이 0 ~ 6%이고 덧셈·범위 관리가 늘어난다. Winograd 8점 묶음(실험 3)의 실측이 "곱을 줄이고 덧셈을 늘리는 맞바꿈"의 값을 알려 줄 것이고, 그것이 0 이하면 이 부류는 모두 닫힌다.

## 11. 참고문헌

- Harvey, Faster arithmetic for number-theoretic transforms, JSC 60 (2014). https://arxiv.org/abs/1205.2926
- van der Hoeven, Lecerf, Quintin, Modular SIMD arithmetic in Mathemagix, ACM TOMS 43(1) (2016). https://arxiv.org/abs/1407.3383
- Fortin, Fleury, Lemaire, Monagan, High-performance SIMD modular arithmetic for polynomial evaluation (2021). https://arxiv.org/abs/2004.11571
- Fan 외, Towards Faster FHE Implementation with Integer and Floating-point Computing Power of GPUs, IPDPS 2023. https://zhengfangyu.github.io/assets/papers/IPDPS2023.pdf
- Crandall, Fagin, Discrete weighted transforms and large-integer arithmetic, Math. Comp. 62 (1994). http://www.faginfamily.net/barry/Papers/Discrete%20Weighted%20Transforms.pdf
- Harvey, van der Hoeven, Lecerf, Even faster integer multiplication, J. Complexity 36 (2016), 9.2절. https://arxiv.org/abs/1407.3360
- Crandall, Integer convolution via split-radix fast Galois transform (1999). https://www.reed.edu/physics/faculty/crandall/papers/confgt.pdf
- Bajard, Imbert, Plantard, Modular number systems: beyond the Mersenne family, SAC 2004. https://www.lirmm.fr/~imbert/pdfs/amns_sac_2004.pdf
- Didier, Dosso, Véron, Efficient modular operations using the adapted modular number system, J. Cryptographic Engineering 10 (2020). https://arxiv.org/abs/1901.11485
- Longa, Naehrig, Speeding up the NTT for faster ideal lattice-based cryptography, CANS 2016. https://eprint.iacr.org/2016/504
- Seiler, Faster AVX2 optimized NTT multiplication for Ring-LWE lattice cryptography. https://eprint.iacr.org/2018/039
- Lyubashevsky, Seiler, NTTRU, TCHES 2019(3). https://eprint.iacr.org/2019/040
- Scott, A note on the implementation of the Number Theoretic Transform. https://eprint.iacr.org/2017/727
- Tosun, Kırbıyık, Koçer, Alaybeyoğlu, Optimized FPGA Architecture for Modular Reduction in NTT, LightSec 2025. https://doi.org/10.1007/978-3-032-15541-2_7
- Hwang, Kim, Seo, Multiplying Polynomials without Powerful Multiplication Instructions, TCHES 2025(1). https://doi.org/10.46586/tches.v2025.i1.160-202
- Bernstein, The tangent FFT, AAECC 2007. https://cr.yp.to/arith/tangentfft-20070919.pdf
- Johnson, Frigo, A modified split-radix FFT with fewer arithmetic operations, IEEE TSP 55(1) (2007). https://fftw.org/newsplit.pdf
- Haböck, Levit, Papini, Circle STARKs. https://eprint.iacr.org/2024/278
- Ben-Sasson, Carmon, Kopparty, Levit, ECFFT Part I. https://arxiv.org/abs/2107.08473
- StarkWare Stwo, m31.rs / cm31.rs. https://docs.rs/stwo/latest/src/stwo/core/fields/m31.rs.html
- Blake, Gao, Mullin, Explicit factorization of x^(2^k)+1 over F_p with prime p ≡ 3 mod 4, AAECC 4 (1993). https://doi.org/10.1007/BF01386832
- Chen, Chung, Hwang, Liu, Yang, Algorithmic Views of Vectorized Polynomial Multipliers for NTRU and NTRU Prime. https://eprint.iacr.org/2023/541
- Bernstein, Sorenson, Modular exponentiation via the explicit Chinese remainder theorem, Math. Comp. 76 (2007). https://cr.yp.to/papers.html#meecrt
- Halevi, Polyakov, Shoup, An Improved RNS Variant of the BFV Homomorphic Encryption Scheme. https://eprint.iacr.org/2018/117
- Mlucas/gpuOwl 통계, Prime95 gwnum 안내. https://github.com/primesearch/Mlucas/blob/main/docs/gpuowl_stats.txt , https://github.com/shafferjohn/Prime95/blob/master/gwnum/tutorial.txt
