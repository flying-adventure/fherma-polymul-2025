# GPU NTT·다항식 곱셈 문헌 조사 (2024~2026): 이 코드에 옮길 수 있는 것

작성일 2026-11-20. 대상: `solution/solve.cu` (master `8badf82`, 공식 12.217 ms, 1위 11.846 ms, 필요한 개선 약 3% = 0.37 ms).
`docs/papers.md`, `docs/research_arithmetic.md`에 이미 있는 항목은 다시 적지 않았다.

## 0. 결론 먼저

1. **논문·블로그에 "가져다 쓰면 3%"인 기법은 없었다.** 2024~2026년 GPU NTT 논문 약 30편, ZK 증명기(영지식 증명 프로그램) 코드 7종을 봤지만, 32비트 버터플라이를 Shoup(상위 곱 1 + 하위 곱 2)보다 싸게 만든 구현은 하나도 확인하지 못했다. 메모리·스케줄 기법(커널 융합, CUDA graph, PDL, L2 힌트, stmatrix 교환)은 이 코드가 이미 문헌보다 앞서 있다.
2. **가장 쓸모 있는 새 자료는 논문이 아니라 sm_120 칩을 직접 잰 공개 실험 노트**(`cicuvc/nvidia-sass-document`, 2절)다. 이 노트는 실험 기록의 두 교훈("명령 수로 시간을 예측 못 한다", "배치·읽기 순서만으로 3% 움직인다")을 설명하는 구체적 자원 모델을 준다: 파이프별 처리율, SM 전체가 공유하는 메모리 명령 통로(0.5 명령/클록), 64 KiB 명령 캐시.
3. 그 모델을 우리 SASS(컴파일된 기계어)와 대조해 **측정할 가치가 있는 후보 4개**를 얻었다(9절). 기대 효과는 각각 0~0.17 ms로, 하나로 3%를 채운다는 보장은 없다. 모두 "반증 조건"을 붙였다.
4. 부동소수(fp32) 버터플라이는 이 칩에서 FFMA가 정수 상위 곱보다 4배 싸다는 사실 때문에 매력적으로 보이지만, **조건을 만족하는 소수가 3~20개뿐이라 불가능**하다(6.3절, 직접 계산).

표기: [확인] = 내가 원문·코드를 직접 열어 봄. [aside] = 브라우저 에이전트 보고서로만 확인(원문 표·절 번호는 보고서 인용). [유도] = 원문 수치에서 내가 계산. [미확인] = 확인 못 함.

용어 풀이(처음 한 번):
- SASS: nvcc가 만든 최종 GPU 기계어. 명령 1개가 16바이트.
- warp: 함께 실행되는 스레드 32개 묶음. subcore: SM(연산 블록 단위) 안의 실행 엔진 4개 중 하나. 블록 안에서 warp 번호를 4로 나눈 나머지가 subcore 번호다.
- wavefront: 메모리 명령 하나가 내부에서 실제로 처리되는 "한 번의 통과". 한 명령이 여러 캐시 줄(128바이트)을 건드리면 wavefront가 여러 개가 된다.
- SM-µs: SM 1개가 1 µs 일한 양. 현재 제품(다항식 곱 1개)당 합계는 약 17,760 SM-µs(conv 6,982 / f2 5,150 / crt8 3,815 / i1 1,813). **환산: 178 SM-µs = 1% = 0.122 ms.**

---

## 1. 조사 범위와 방법

- `aside`(브라우저 에이전트) 4회: (가) 2024~2026 GPU FHE/NTT 논문, (나) ZK 증명기의 작은 체(31/64비트) GPU NTT, (다) Ada/Blackwell 메모리 계층·PTX 캐시 힌트·정수 처리율, (라) 32비트 모듈러 산술과 정수 행렬 엔진.
- `gh`로 직접 읽은 코드: sppark(`ff/mont32_t.cuh`, `ntt/kernels/gs_mixed_radix_wide.cu`), ICICLE v2.8.0(`icicle/src/ntt/kernel_ntt.cu`), yrrid/GoldilocksNTT, cicuvc/nvidia-sass-document(`notes/sm120/*.md` 30여 개), LaurieWired/BenchmarkCustomPTX.
- 우리 코드 대조: 스크래치패드에 이미 있던 master 빌드의 SASS 덤프(`cuobjdump -sass`, CUDA 12.8.1, `sm_120a`)를 파싱해 커널별 명령 수, 명령 종류, 피연산자 형태를 셌다(2.6절).

---

## 2. sm_120(GB202) 미세구조 실측 노트 — 이번 조사의 핵심

출처: https://github.com/cicuvc/nvidia-sass-document (`notes/sm120/`). 개인이 SASS 어셈블러를 만들어 RTX 5090과 **RTX PRO 6000 Server Edition**(우리 채점 GPU와 같은 GB202 칩)에서 명령을 하나씩 흘려 보내며 잰 기록이다. [확인: 파일을 내려받아 읽음]
주의: 동료 평가를 거친 논문이 아니다(별 16개짜리 저장소, 최종 수정 2026-11-15). 다만 수치가 우리 쪽 실측과 맞는다: 코드 주석의 "IMAD.HI / IMAD.WIDE run at quarter rate", ideas.md의 "IMAD = 2 half-slot", NVIDIA 포럼의 "IMAD 64/clk/SM". 그래서 신뢰도 "중상"으로 보고 가설의 근거로만 쓴다.

### 2.1 subcore 하나의 파이프별 처리율

`gb202_compute_pipelines.md` "Scalar family admission and execution pipes" 표. 단위는 subcore 1개가 1클록에 받는 warp 명령 수. SM 전체는 4배.

| 명령군 | 파이프 이름 | 처리율(명령/클록/subcore) | 우리 코드에서 |
|---|---|---|---|
| IMAD(하위 곱, `mul.lo`/`mad.lo`) | FMA Heavy | 약 0.5 (실측 2.077 클록/명령) | Shoup의 하위 곱 2개 |
| IMAD.HI, IMAD.WIDE(상위 곱, 64비트 곱) | FMA Heavy | 약 0.25 (실측 4.074 클록/명령) | Shoup의 몫 추정, pointwise 64비트 곱 |
| IADD3, LOP3, SHF(3입력 덧셈, 논리, 시프트) | ALU Heavy | 약 0.5 | 버터플라이의 덧셈·뺄셈 전부(2.6절) |
| MOV, SEL, **2입력 IADD**, IMNMX/VIMNMX, ISETP | ALU Lite | 1 이상, IMAD 사이의 빈 틈에 들어감 | `min`(조건부 뺄셈의 절반) |
| FADD, FFMA(fp32) | FMA Lite | 1 이상(레지스터 읽기가 허락하면) | `cv_mod`, v 합 |
| I2F, F2I(구형 변환) | XU(MIO 쪽) | 약 0.125 (8 클록/명령) | crt8의 `rintf` 뒤 F2I 5개뿐 |
| I2FP, F2IP(신형 변환) | ALU Heavy | 약 0.5 (2 클록/명령) | 컴파일러가 이미 이쪽을 씀(I2FP 128개) |
| IMMA.16816.U8.U8(INT8 텐서) | tensor | 16 클록/명령(PRO 6000, 5090 같음) | conv, crt8의 GEMM |

원문 인용: "IMAD.LO measures 2.077 clocks/instruction and IMAD.HI/WIDE measure 4.074. Marking all three source slots reusable changes these to 2.075 and 4.073" — 상위 곱이 느린 것은 레지스터 읽기 때문이 아니라 곱셈기 내부가 두 박자를 쓰기 때문이라는 뜻이다.

**이 표가 뜻하는 것 [유도]**
- Shoup 버터플라이 = IMAD 2개(4클록) + IMAD.HI 1개(4클록) = **FMA Heavy 8클록**. 상위 곱 하나가 하위 곱 둘과 같은 값이다.
- 같은 잣대로 다른 방식: Montgomery 상수곱(상위 2 + 하위 1) = 10클록, Plantard(상위 2 + 하위 1) = 10클록, 64비트 곱 뒤 REDC(WIDE 4 + 하위 2 + 상위 4) = 10클록. **이 칩에서는 Shoup이 알려진 방식 중 가장 싸다.** `research_arithmetic.md`의 "곱셈 수는 같다"보다 강한 결론이다(상위 곱이 2배 비싸므로 상위 곱이 적은 Shoup이 실제로 이긴다).
- pointwise의 64비트 곱은 IMAD.WIDE 한 번(4클록)이 하위+상위 따로(6클록)보다 싸다. 이미 그렇게 컴파일되어 있다.

### 2.2 레지스터 파일: 짝수·홀수 은행

`subcore_compute_conflict.md`. subcore마다 레지스터가 짝수 번호 은행과 홀수 번호 은행으로 나뉘고, **은행 하나는 1클록에 warp 한 줄(피연산자 1개)만 읽어 준다.**

| 명령의 입력 레지스터 | 읽기에 드는 클록 |
|---|---|
| 짝 1 + 홀 1 | 약 1 |
| 짝 2 + 홀 1 | 약 2 |
| 짝 3 | 약 3 |

즉 같은 명령이라도 **입력 레지스터 번호의 짝홀 조합에 따라 1~3클록**이 든다. 명령 수가 줄어도 느려질 수 있는 한 가지 이유다.
우리 SASS 대조 [확인, 2.6절]: k_f2에서 VIMNMX 512개 중 509개, 2입력 IADD3 757개 중 735개가 "짝 1 + 홀 1"이다. **ptxas(어셈블러)가 이미 짝홀을 맞춰 배정하고 있다.** 반면 IMAD.HI는 2입력 386개 중 165개가 같은 은행인데, 상위 곱은 어차피 4클록이 걸려 숨는다. 결론: 여기서 우리가 손댈 것은 없다. 다만 "레지스터 한도 때문에 값 하나를 더 살려 두면 비싸다"는 경험칙의 원인 하나(짝홀 균형이 깨짐)로 기록해 둔다.

### 2.3 메모리 명령 통로(LSU)는 SM 전체가 하나를 나눠 쓴다

`mio_lsu_xu_topology.md`. LSU = load/store unit, shared memory·global memory 명령과 warp shuffle(SHFL)을 처리하는 장치.

1. **SM 전체 한도 약 0.5 warp 명령/클록.** 표 "SHFL / LDS aggregate inst/cycle": warp 1개 0.497, 같은 subcore 2개 0.495, subcore 4개 0.504, warp 8개 0.500. subcore를 늘려도 늘지 않는다. 같은 조건에서 IADD3는 SM당 1.98/클록까지 간다.
2. **wavefront 비용.** bank 충돌이 k겹인 LDS는 한 스트림에서 정확히 2k 클록/명령. 여러 subcore가 동시에 내면 합계가 "약 1 wavefront/클록"까지 올라간다. 원문: "'one shared LSU instruction every two clocks' and 'L1TEX data wavefront throughput' are separate limits".
3. **16바이트 접근(`LDS.128`)의 바닥은 4 wavefront.** 표: 연속 주소(`16*lane`) 4 wavefront·8클록/명령, 주소 간격 32바이트면 8 wavefront·16클록.
4. **주소·데이터 레지스터 읽기 비용.** MIO 쪽 수집은 subcore당 "약 0.5개의 32비트 레지스터/클록". 실측: 레지스터 1개짜리 LDS 2.0클록, `LDG [Rlo:Rhi]`(64비트 주소 = 레지스터 2개) 3.98클록, 레지스터 3개짜리 SHFL 5.94클록. `[R+UR+상수]`처럼 uniform 레지스터(warp 전체가 같은 값)나 상수는 공짜.
5. I2F/F2I/MUFU(나눗셈·역수)는 subcore별 XU 큐(유효 2칸, 8클록/명령)를 쓴다. 같은 subcore의 LDG를 3.98 → 5.22클록으로 늦춘다.

**우리 기록과의 일치 [유도]**
- "scalar shared 접근을 stmatrix/ldmatrix로 바꾼 것이 가장 큰 효과", "hot loop 주소 계산 factoring", "f2 주소 immediate"가 왜 먹혔는지 설명된다: 요청 수(2클록/요청)와 레지스터 수집(2클록/레지스터)이 줄었기 때문이다.
- **k_i1을 이 모델로 세어 보면** (코드 1232~1296행, 열 하나·warp 하나 기준): `LDG.128` 2개 + `STS.128` 2개 + `LDS` 8개 + `STS` 8개 + `LDS.128` 2개 + `STG` 8개 = **메모리 요청 30개**. i1은 SM당 warp 24개(블록 3개)다. 블록 수명은 1,813 SM-µs × 3 / 496블록 = 10.97 µs = 약 24,700클록(2,250 MHz), 열 8개이므로 **열 한 바퀴에 3,080클록**. 요청만으로 30 × 24 × 2 = 1,440클록(47%). wavefront로 세면 global load 2 × 16줄 = 32, global store 8 × 2줄 = 16, `.128` shared 4 × 4 = 16, scalar shared 16, 합 80개/warp-열 → 24 warp에 1,920 wavefront. wavefront 처리율이 0.5~1개/클록이므로 **1,920~3,840클록 대 실제 3,080클록**. i1은 "L2 대역폭" 이전에 **SM의 LSU wavefront 통로에 묶여 있다**는 해석이 수치상 맞는다.
- 실험 2(`exp-mirror-diag`)와도 맞는다: 미러 배치는 global load 한 명령이 건드리는 줄 수를 16 → 32로 늘렸고(wavefront +32/warp-열, 80 → 112, +40%), 실측 손해 +0.337 ms는 +495 SM-µs = i1의 +27%다. 크기의 자릿수가 같다.

### 2.4 명령 캐시: SM 전체가 64 KiB 하나

`icache_topology.md` (RTX 5090 측정, 2026-09-15/21). ICC = SM의 1차 명령 캐시.
- 줄 크기 128바이트(SASS 명령 8개), 32 set × 16 way = **65,536바이트, 4개 subcore가 공유**. set 번호 = (명령 주소 >> 7) & 31.
- 순차 루프가 62.5 KiB를 넘으면 miss가 생긴다. 표: 62.5 KiB 2.0125클록/NOP·miss 9, 64.0 KiB 2.0934클록/NOP·miss 267. [유도] miss 1개당 (2.0934 − 2.0126) × 132,000명령 / 258 = **약 41클록**.
- 서로 다른 코드를 도는 warp들의 합계가 64 KiB를 넘어도 같다: 4 subcore × 16 KiB에서 miss 4,201, 2.37클록/NOP(12 KiB씩이면 2.065).
- 다음 단계 캐시(GCC)는 1 MiB까지 hit이라 정답은 항상 나오고 느려질 뿐이다.

**우리 커널 크기 [확인, SASS 덤프]**

| 커널 | SASS 명령 수 | 코드 크기 |
|---|---|---|
| k_crt8 | 4,056 | **63.4 KiB** |
| k_f2 | 3,760 | 58.8 KiB |
| k_conv | 1,488 | 23.2 KiB |
| k_i1 | 376 | 5.9 KiB |
| (k_crt, 미사용) | 5,640 | 88.1 KiB |

- k_crt8 혼자서 62.5~64 KiB의 "무릎" 구간에 있다. warp 역할별 코드가 거의 전부 뜨거운 경로다.
- 어떤 두 큰 커널도 한 SM에 같이 들어가지 않는다: f2 + i1 = 64.7, conv + f2 = 82.0, conv + crt8 = 86.6, crt8 + f2 = 122.2 KiB. 파이프라인은 SM마다 conv → f2 → i1 → crt8 블록이 번갈아 오므로, SM이 커널을 바꿀 때마다 캐시를 새로 채운다(f2는 470줄).
- 과거 기록과의 정합: k_crt8 SASS 6,776 → 4,240 → 4,056(108 → 66 → 63 KiB)에서 공식 12.344 → 12.281 → 12.217 ms. 당시에는 "주소 명령이 줄어서"로 해석했지만 명령 캐시 초과가 줄어든 효과와 구분되지 않는다.
- 실험 3(`exp-winograd8`)은 k_f2를 3,864명령(60.4 KiB)으로 키운다. 이 관점에서도 불리하다.
- 크기가 얼마나 손해인지는 모른다. f2의 곱셈 파이프가 87% 차 있다는 측정을 보면 평상시 손해는 작을 수 있다. 그래서 9절 후보 3은 "먼저 재라"다.

### 2.5 텐서 코어와 스칼라의 관계

`gb202_compute_pipelines.md` "Tensor admission and subpipes": IMMA는 subcore당 동시에 1개, 16클록. 텐서 명령은 스칼라 파이프와 실행부를 나누지 않지만 **레지스터 읽기 통로는 같이 쓴다**(같은 subcore의 스칼라 스트림을 IMMA 하나당 약 1.77클록 늦춤). predicate로 꺼진 텐서 명령도 자리를 그대로 차지한다. 텐서 결과는 일반 scoreboard 보호를 받지 않아 소비 명령까지 간격이 필요하다.
적용: conv와 crt8이 GEMM warp와 정수 warp를 subcore마다 하나씩 섞어 둔 현재 배치(crt8: GEMM warp 2..5 = subcore 2,3,0,1)는 이 모델로 보면 균형이 맞다. "k_crt8이 k_crt보다 0.11~0.15 ms 빠른 이유 미규명"의 후보 설명: 8 warp 블록 2개가 subcore당 GEMM warp를 정확히 2개씩 두기 때문. 추가로 할 일은 없다.

### 2.6 우리 SASS에서 센 것 [확인]

k_f2(warp 하나가 처음부터 끝까지 한 번 지나가는 직선 코드)의 명령 구성:

| 명령 | 개수 | 파이프 | 클록 합(개수 × 서비스 클록) |
|---|---|---|---|
| IMAD (하위) | 918 | FMA Heavy | 1,836 |
| IMAD.HI | 472 | FMA Heavy | 1,888 |
| IMAD.WIDE | 131 | FMA Heavy | 524 |
| IADD3 | 1,352 | ALU Heavy | 2,704 |
| VIMNMX | 513 | ALU Lite | 약 513 |
| LDG 70, LDS 56, STSM 40, LDSM 32, STG 32, STS 24 | 254 | LSU | 요청당 2 이상 |

- FMA Heavy 합 4,248클록/warp. SM에 warp 16개(subcore당 4개)이므로 subcore당 17.0k클록. f2 블록 수명은 5,150 SM-µs × 2 / 992블록 = 10.4 µs = 약 23.4k클록 → **FMA Heavy 점유 73%**(ideas.md 측정 87%와 같은 방향). 그 가운데 상위 곱·64비트 곱이 57%다.
- **IADD3 1,352개 중 934개(69%)는 사실 2입력 덧셈·뺄셈이다.** 형태별: `IADD3 R, R, -UR, RZ` 512개(x − 2p), `IADD3 R, R, R, RZ` 390개(u + v), 그 밖 32개. 진짜 3입력은 418개(u − v + 2p)뿐이다.
- **CUDA 12.8의 ptxas는 32비트 2입력 덧셈을 한 번도 `IADD`로 내지 않는다.** 다섯 커널 전체에서 `IADD`는 전부 `IADD.64`(64비트 덧셈, 255개, 대부분 k_crt8의 주소 계산)다. NVIDIA 직원 글(포럼 "Blackwell Integer" 137번, 2025-06-11): "Blackwell 12.0 now allows achieving this 2x throughput with a single instruction: IADD", "some instructions have not been improved/changed: this applies to IMAD, LOP3, PRMT for example, as well as IADD3". 즉 우리 버터플라이의 덧셈은 전부 **느린 쪽(ALU Heavy, 2클록)**에 실려 있다. ideas.md의 "`__viaddmin_u32`가 IADD3 + VIMNMX로 컴파일되어 이득 없음"과 같은 현상이다. → 후보 2.
- 변환 명령: 컴파일러가 이미 I2FP(빠른 쪽)를 쓴다(k_crt8 128개, k_conv 16개). 느린 F2I는 k_crt8에 5개, MUFU는 k_conv에 7개(초기화부)뿐이라 문제 없다.

---

## 3. 메모리 계층·캐시 힌트 문헌 (범주 a, e)

| 자료 | 내용과 수치 | 이 코드에 |
|---|---|---|
| PTX ISA 8.7 / 9.0 §9.7.9 (NVIDIA 문서) [aside] | 캐시 연산자는 "performance hints only". `createpolicy` 정책은 "may not always be respected". `discard.global.L2`는 128바이트 정렬·크기 128만 지원, 버린 범위의 값은 정해지지 않음. `ld`에 `L2::evict_*`를 직접 붙이는 형태는 ISA 8.8부터, sm_100 이상에서만 | 이미 `L1::no_allocate`, `L2::cache_hint`(evict_first), `discard`, `prefetch.global.L2`를 쓰고 있다. 새 명령 없음. sm_120에서 `ld ... L2::evict_first` 직접 형태는 못 쓴다 |
| Nsight Compute Profiling Guide §2.3.7 [aside] | sector = 32바이트, L1·L2 줄 = 4 sector = 128바이트. warp의 global 명령 하나는 L1TEX에 요청 1개를 보내고, 필요한 줄·sector로 펼쳐져 "multiple wavefronts ... in a serialized manner"로 처리된다 | 2.3절의 실측과 같은 말. "한 명령이 건드리는 줄 수"가 비용 단위라는 공식 근거 |
| Wang 외, "Security and Performance Implications of GPU Cache Eviction Priority Hints", MICRO 2025, pp. 1058–1072, https://doi.org/10.1145/3725843.3756116 [aside] | RTX 4090에서 `evict_last` 줄은 드라이버 535 이후 L2 set당 3줄만 유지된다(§4.2.5). 힌트의 실제 효과가 **드라이버 버전에 따라 달라진다** | pod(개발 서버)와 공식 서버의 prefetch·힌트 결과가 어긋난 일(CV_PF=4, crt8 4버퍼)을 설명할 수 있다. 0.06 ms 이하의 힌트성 이득은 공식 서버에서만 판정할 것 |
| Alpay, Başaran, "Non-Uniform L2 Cache Latency Across the SMs of an NVIDIA L40", arXiv 2606.22588 §9 [aside] | persisting L2 창: 64 MiB에서 465.74 → 284.36클록, 72 MiB 488.95 → 333.81, 80 MiB 512.14 → 512.08(이득 0). `L2::64B/128B/256B` prefetch 크기 힌트는 차이 없음(98.09 / 98.14 / 98.14 / 98.12 MiB) | 창이 예약분보다 크면 이득이 0이 된다는 것은 우리 "node별 L2 window(0)"와 일치. **`.L2::256B` 힌트는 시도하지 않았지만 이 측정상 기대할 것이 없다** |
| Luo 외, "Dissecting the NVIDIA Hopper Architecture through Microbenchmarking", arXiv 2501.12084 표 5 [aside] | RTX 4090: L2 대역폭 1622.2~1708.0 byte/clk, global 929.8 GB/s, 비율 4.67× | 참고 |
| Yu 외, "FlashGPU-sim", arXiv 2609.15311 §V [aside] | RTX 5090 실측: DRAM 1580 GB/s, SM 하나의 L2 76 GB/s, 칩 전체 L2 5.4 TB/s | 우리가 잰 i1 상한 "load+store 약 5.9 TB/s"와 같은 크기. i1은 L2 한도와 LSU 한도 양쪽에 가깝다 |
| Chips and Cheese, "Blackwell: Nvidia's Massive GPU" (2025-06) [aside] | RTX PRO 6000 Blackwell L2 대역폭 "approximately 8.7 TB/s", L2 128 MB | 측정 방법이 달라 5.4~5.9와 직접 비교 불가 |
| Finn, "What happens when a GPU reads memory", Doubleword 블로그 (2026) [aside] | RTX 4090에서 L2는 건드린 sector만 세고 줄 전체로 올림하지 않는다. 연속 72 MiB까지 thrash 없음 | sector 단위 전송이 맞다는 실측. i1 "full-sector load(+0.07)"가 이득이 없던 것과 모순되지 않는다 |
| DeepEP가 쓴 `ld.global.nc.L1::no_allocate.L2::256B` (LaurieWired/BenchmarkCustomPTX README) [확인] | Hopper용 벤치. 스트리밍 데이터가 L1을 더럽히지 않게 한다는 설명뿐, 수치 없음 | 이미 사용 중인 계열 |

실행 구조(범주 d와 겹침):

| 자료 | 수치 | 이 코드에 |
|---|---|---|
| llama.cpp PR #22522 (2026-05), RTX PRO 6000 Blackwell [aside] | PDL(커널이 끝나기 전에 다음 커널을 미리 띄우는 기능)로 생성 332.05 → 376.31 t/s(1.13×), prompt 처리 12490.92 → 12424.74(0.99×) | PDL은 작업에 따라 손해도 난다. 우리 "f2→i1 PDL +1.0 ms"와 같은 방향 |
| experts4bit-qlora P113 (2026-10), RTX 5090 [aside] | PDL: 요청 1개 4.381 → 4.211 ms, 16개 8.947 → 9.127 ms(악화) | 같은 결론 |
| AlpinDale, "Hitting 1,000 tokens per second on a single RTX 5090" (2026-02) [aside] | 상주(persistent) 커널: 813 → 890 → 905 → 1000 tok/s. "I tried CUDA graphs, but honestly it didn't make a difference" | 우리는 megakernel·persistent f2를 이미 시험해 기각. 새 정보 없음 |
| NVIDIA 블로그 "Constant Time Launch for Straight-Line CUDA Graphs" (2024) [aside] | 반복 launch 비용 2 µs + 200 ns/노드 → 2.5 µs + 약 1 ns/노드(CUDA 12.6) | 이미 graph 사용. CUDA 12.8이면 이 개선이 들어 있다 |

---

## 4. 2024~2026 GPU FHE·NTT 논문 (기존 문서에 없는 것)

모두 [aside]. "적용"은 이 코드 기준.

| 논문 | 옮길 만한 구체 기법과 수치 | 적용 |
|---|---|---|
| **HyperDrive** (Fan 외, ISCA 2026, pp. 1955–1969, https://zhengfangyu.github.io/assets/papers/ISCA2026-HyperDrive.pdf) | N=65536을 64점 warp 변환 두 단계로. 미리 전치한 배치로 "coalesced" 접근 단계를 1/4 → 3/4으로, 접근 패턴을 (흩어짐 7, 제한적 4, 연속 1) → (제한적 1, 연속 9)로(§IV-C, 그림 10). NTT–내적 융합은 72 reg/thread, 점유 35.3%, 1.32×. 역방향 twiddle에 N^-1을 미리 곱해 곱 1회 제거. A100에서 32비트 NTT 932.6 KOPS, H100 1669.5 KOPS | 전치 배치·상수 접기는 이미 함. **"접근 종류별 개수를 세는 표"라는 평가 방법**은 후보 4에 그대로 쓸 수 있다 |
| **BOLT-FHE** (Chen 외, TCHES 2026(3), pp. 198–223) | warp 하나가 32점 변환 2개 또는 16점 4개를 shared memory 제자리에서 처리. 표 10: spill 없는 구성(IPT=2/WPP=16) 21,403 ct/s 대 spill 32바이트씩 있는 구성(IPT=4/WPP=8) 31,301 ct/s | "spill 0"이 항상 최선은 아니라는 실측. 우리는 spill 구성이 번번이 졌으므로(conv 68 B, f2 112 B) 반대 사례로만 참고 |
| **Athena** (Yang 외, ESORICS 2025, LNCS 16054) | 256×256, warp당 256점 변환, thread당 8값, 단계 묶음 3+3+2, twiddle을 `cp.async`로 겹쳐 읽음. RTX 4090에서 NTT 813,504회/s | 우리 f2(3+3+2)와 같은 구조. twiddle `cp.async`는 conv에서 이미 시험(CV_CPA) |
| **Chameleon** (Wang 외, IEEE TPDS 36(11), 2025; arXiv 2410.05934) | (가) "butterfly decomposition": 다음 단계 짝이 같은 thread에 오도록 반쪽 버터플라이를 배정해 동기화 3 → 1. (나) SM 수에 맞춘 chunk 수 선택: RTX 3070(46 SM)과 A100(108 SM) 모두 64 chunk가 최적. 표 III: N=65536에서 25.89 / 24.31 µs → 20.25 / 19.01 µs | (가)는 stmatrix 교환으로 이미 더 싸게 하고 있음. (나)는 grid 스윕으로 이미 끝남 |
| **GIF-FHE** (Zheng 외, IEEE TPDS 36(8), 2025) | "Shoup's ModMul necessitates one HiMul and two LoMuls". INT32 다항식 곱이 INT64·FP64보다 빠름: A100에서 366 / 667 / 690 µs((logN, logQ) = (15, 881)). multi-stream보다 커널 통합이 낫다(§VI-A). 2-kernel NTT 43.2 µs 대 3-kernel 52.3 µs | 우리 설계 선택(32비트, 2 pass, 융합)을 뒷받침. 새 기법 없음 |
| **VeloFHE** (Shen 외, TCHES 2025(3), pp. 81–114) | 32점 변환을 lane당 1값 + XOR shuffle로. "zero-padding of one bank unit every 32 data elements" | shuffle(SHFL)은 2.3절대로 LSU 통로를 shared load와 똑같이 쓴다(2클록/명령, 값 1개). stmatrix x4(값 4개/명령)보다 불리. 기각 |
| **Maverick** (Wang 외, ASPLOS 2026) | 불완전 NTT: 마지막 단계를 생략하고 X^k − ζ 위의 작은 다항식 곱으로 대체 | **계산상 손해** [유도]: 마지막 1단계를 빼면 소수·slot당 버터플라이 6개(12변환 × 1/2)를 아끼지만, 4×4 자릿수 곱이 2×2 다항식 곱이 되어 64비트 곱이 slot당 16개 늘고(Karatsuba를 써도 8개), ζ 곱과 REDC가 slot당 2개씩 늘어난다. FMA Heavy 기준 절약 6 × 8 = 48클록 대 추가 16 × 4 + 2 × 6 + 2 × 8 = 92클록(Karatsuba면 8 × 4 + 12 + 16 = 60클록) |
| **CAT** (arXiv 2503.22227) | 융합으로 launch 수 1/5, stream으로 최대 40% | 이미 graph |
| **HI-CKKS** (IEEE TII 22(4), 2026; ePrint 2024/1976) | 단일 launch + `grid.sync()`, thread당 8값으로 3단계 연속 | 이미 함 |
| **MoMA** (Zhang, Franchetti, CGO 2025) | 다중 워드 체의 코드 생성. 256비트 NTT가 ICICLE 대비 13× (H100) | 큰 체 직접 NTT는 `papers.md` §5.2에서 기각 |
| Karatsuba–NTT (Huang 외, J. King Saud Univ. CIS 38, 2026) | 자릿수 분할 m개에 Karatsuba로 pointwise 벡터 곱 m(m+1)/2개 | 우리 f2 Karatsuba는 +2.3%로 기각. 논문은 64비트 데이터 기준이고 표와 본문 수치가 어긋남(652/159 = 4.10× 대 본문 2.44×) |
| Li 외, Mathematics 12(3):458 (2024); ArctyrEX (PoPETs 2025(1)) | Goldilocks 소수(2^64 − 2^32 + 1)에서 twiddle을 shift로 | 우리 소수에 2의 거듭제곱 근이 없음(`research_arithmetic.md` §7) |
| cuPQC 0.6 NTT 릴리스 노트 (2026-08-28) | RTX 6000 Ada에서 CPU 대비 12~42×. NT=1024 설정이 2^18에서 최대 56% 손해, SubSize 선택이 2^20에서 약 20% 차이 | 범용 라이브러리. 우리 전용 커널이 훨씬 앞섬 |

전문을 열지 못한 것 [미확인]: Peregrine(HPCA 2026), MNEMOS(ISCA 2026, "data relayout and access scheduling", TFHE·FFT 기반), TensorFHE+ 본문, UniNTT 평가 절.

---

## 5. ZK 증명기의 GPU NTT

| 자료 | 내용 | 적용 |
|---|---|---|
| **sppark** `ff/mont32_t.cuh` 196~210행 [확인] | BabyBear(p = 15·2^27 + 1) 곱: `mul.lo` + `mul.hi`(a·b) → `mul.lo`(× M0) → `mad.lo.cc` + `madc.hi.cc`(+ red·p) → 비교·뺄셈. **곱 5개.** p의 희소성(q·p = q + (q<<31) − (q<<27))을 쓰는 shift 축약은 코드에 없다 | 우리 Shoup(곱 3개)보다 비쌈. 가져올 것 없음. RISC Zero, SP1(KoalaBear `kb31_t.cuh`)도 같은 계열 [aside] |
| sppark `gs_mixed_radix_wide.cu` [확인] | thread당 값 2개, 거리 32 미만 단계는 `shfl_bfly`(warp shuffle), 그 이상은 shared memory + `__syncthreads()`, 한 커널에 최대 10단계 | 우리(thread당 8값, 16바이트 행렬 교환)가 교환 횟수·요청 수 모두 적다 |
| **ICICLE** v2.8.0 `kernel_ntt.cu`, `thread_ntt.cu` [확인] | 64점 = `ntt8win()`(Winograd 8점) 두 번 + shared 교환, thread당 X[8]. batch는 `columns_batch`(index = i·B + b)로 끼워 넣기 가능 | Winograd 8점은 실험 3으로 진행 중(명령 수 증가). 끼워 넣은 batch 배치는 우리처럼 소수·자릿수 평면이 이미 그 역할 |
| **yrrid/GoldilocksNTT** (Emmart, 2023) [확인] | thread당 값 32개를 레지스터에 두는 32점 변환 두 번으로 1024점. 값은 "4 signed int32 values, 24 bits ... 8 bits stores carries"(자리올림을 미루는 표현). warp가 `atomicAdd`로 다음 일을 받아 가는 상주 루프. shared stride를 blockDim+1(홀수)로 해 bank 충돌 회피. RTX 4070 Ti에서 6,520만 개/s, "achieved by remaining in L2 cache. Global memory bandwidth ... is about 2.5x too slow". `DataOnly.cu`(읽기·쓰기만)와 `COMPUTE_ONLY` 빌드로 병목 구분 | 2의 거듭제곱 twiddle은 못 씀. thread당 32값은 레지스터 한도상 불가. 병목 구분 빌드는 우리 V 변형과 같은 방법 |
| **ZKProphet** (Verma 외, IISWC 2025, arXiv 2509.22684) [aside] | A40에서 "combine up to 8 NTT stages into a single kernel launch", NTT 커널 live register 56개, 최적화 후 NTT가 증명 시간의 최대 91% | 256비트 체 기준. 새 기법 없음 |
| GZKP §3 (ASPLOS 2023, 사본으로만 확인) | 연속 B단계를 묶고, 인접 G개 그룹을 연속 chunk로 읽은 뒤 shared에서 재배열 | 이미 같은 원리 |
| UniNTT (Ji 외, ASPLOS 2025), BatchZK (Lu 외, ASPLOS 2025), cuZK (TCHES 2023) [aside] | UniNTT: warp/block/GPU 계층 재귀 분해, 8-GPU에서 4.26×(초록만). BatchZK: 단계별 전용 커널 + stream 파이프라인이지만 NTT 모듈이 없다. cuZK: 단계마다 global memory | 적용 없음 |

---

## 6. 32비트 모듈러 산술 (범주 b)

### 6.1 Shoup보다 싼 버터플라이: 찾지 못함

네 번의 조사 어디에서도 임의의 30~32비트 소수에 대해 "상위 곱 1 + 하위 곱 2"보다 적은 곱으로 상수 모듈러 곱을 하는 GPU 구현을 확인하지 못했다. 2.1절의 실측 비용(하위 2클록, 상위·64비트 4클록)으로 다시 세면:

| 방식 | 곱 구성 | FMA Heavy 클록 | 비고 |
|---|---|---|---|
| Shoup(현재) | 하위 2 + 상위 1 | **8** | |
| 부호 있는 Montgomery (Seiler, ePrint 2018/039 알고리즘 3) | 상위 2 + 하위 1 | 10 | r = hi(x·w) − hi(lo(x·w')·q), 결과 (−q, q) |
| Plantard 상수곱 | 상위 2 + 하위 1 | 10 | |
| Neon식 반올림 상위곱 Barrett (Becker 외, TCHES 2022(1) 알고리즘 9~10) | ARM 명령 3개(`mul`, `sqrdmulh`, `mls`) | — | `sqrdmulh`(반올림·2배 상위곱)에 대응하는 NVIDIA 명령이 없다(`mad.hi`는 반올림 안 함). 흉내 내면 명령이 늘어난다 |
| 64비트 곱 + REDC | WIDE 1 + 하위 1 + 상위 1 | 10 | pointwise에만 적합 |

그 밖에 본 것:
- LazyNTT (Kim 외, Electronics 13(24):4887, 2024): Montgomery 곱 일부를 축약 없는 일반 곱으로 바꾼다. 조건 R > q^2(더 나아가 q^3). 30비트 q면 60~90비트 중간값이 필요해 32비트 한 워드로는 불가. q=12289 CPU 측정뿐.
- "GPU-Accelerated Plantard Arithmetic" (Hafeez 외, IEEE ESL 18(4), 2026): Kyber(q=3329) 전용. aside가 공개 코드를 확인한 바로는 `__mulhi`에 16비트 값을 넣어 상위 절반이 0 또는 −1이 되므로 정방향 경로가 올바른 값을 낼 수 없다. 근거로 쓰지 말 것.
- BetterBarrett (Livesay 외, IEEE Micro 2023)는 이미 `research_arithmetic.md` §8에 있음. 덧붙일 사실: 395개의 30비트 negacyclic 소수 중 192개는 고전 Barrett에서도 보정이 1회 이하(원문 수치).

### 6.2 조건부 뺄셈을 줄이는 표현

32비트 한 워드의 한계 [유도, aside 보고서와 일치]: [0, 4p)는 p ≤ 2^30, [0, 8p)는 p ≤ 2^29, 부호 있는 [−2p, 2p)는 p ≤ 2^30. 현재 p < 2^30, [0, 4p)이므로 더 느슨한 범위는 소수를 29비트로 줄여야만 가능하고, 그것은 "p<2^29 lazy csub(+0.1 ms)"로 이미 기각됐다. Scott의 excess 추적(ePrint 2017/727)과 Plantard 범위 확장(Huang 외, TIFS 2024)은 16비트 워드에 12~13비트 소수를 넣는 경우의 이야기다.

### 6.3 fp32로 버터플라이를 하면? — 소수가 모자라서 불가

동기: 2.1절에서 FFMA는 1 명령/클록, IMAD.HI는 0.25 명령/클록이다. fp32 FMA만으로 모듈러 곱을 하면 싸 보인다.

정확성이 증명된 방식 (van der Hoeven, Lecerf, Quintin, "Modular SIMD arithmetic in Mathemagix", ACM TOMS 43(1), 2016, Function 16·Proposition 13, arXiv 1407.3383) [aside]:
```
h = a1 * a2
l = fma(a1, a2, -h)        (h + l = a1·a2 정확)
b = h * u                  (u = 1/p)
c = floor(b)
d = fma(-c, p, h)
e = d + l
e >= p 이면 e - p, e < 0 이면 e + p
```
조건: fp32에서 **p < 2^21**(원문 표 8의 "21"), fp64에서 p < 2^50. 연산은 곱 2 + FMA 2 + floor 1 + 덧셈 1 + 보정 2.

우리 문제에 필요한 것: p ≡ 1 (mod 2^17), 출력 자릿수 하나에 소수 곱 약 917비트 이상.

| p의 범위 | p ≡ 1 mod 2^17인 소수 개수 | log2 합 |
|---|---|---|
| p < 2^22 | 3 | 61.1비트 |
| p < 2^23 | 8 | 174.8비트 |
| p < 2^24 | 20 | 458.0비트 |

[확인: 직접 열거] 2^24까지 다 써도 458비트로, 필요한 917비트의 절반이다. 근 조건을 2^16으로 낮춰(마지막 단계 생략) 2^24까지 써도 36개·811.9비트로 모자라고, 그 경우 4절 Maverick 항목의 불완전 NTT 손해가 추가된다. **fp32 NTT는 닫힌 방향이다.**
30비트 소수의 Shoup 몫만 fp32로 구하는 것도 불가: 몫이 최대 32비트인데 fp32 가수는 24비트라 몫 오차가 약 2^8, 나머지 오차가 2^8·p ≈ 2^38로 32비트를 넘는다(ideas.md "k_f2 fp32 몫 불가"와 같은 결론). a를 16비트 둘로 쪼개 몫을 17비트로 만들면 정확해지지만 명령이 3개 → 10개(SHF, LOP3, I2FP 2, FMUL, FFMA, FADD, IMAD 3)가 되어 ALU Heavy가 먼저 포화된다 [유도: k_f2에서 ALU Heavy 수요가 warp당 2,704 → 6,480클록].
GIF-FHE(§III-B)도 "FHE 모듈러스는 보통 30비트 이상"이라는 이유로 FP32를 쓰지 않고 FP64 52비트 곱(`fma.rz` 2회)만 쓴다. sm_120의 FP64는 FP32의 1/64라 해당 없음.

---

## 7. RNS/CRT와 정수 행렬 엔진 (범주 c)

| 자료 | 내용 | 적용 |
|---|---|---|
| Uchino, Ozaki, Imamura, "Performance enhancement of the Ozaki Scheme on integer matrix multiplication unit", IJHPCA 39(3), 2025 (arXiv 2409.13313) [aside] | 부호 있는 조각 폭 β = min(7, floor((31 − log2 n)/2)), 같은 무게의 조각 곱 r = max(1, 2^(31 − 2β − ceil(log2 n)))개를 INT32 하나에 묶어 누적 | 우리 GEMM은 u8×u8, K ≤ 496으로 한도 33,025(= floor((2^31 − 1)/255^2))에 한참 못 미친다. 7비트 조각은 조각 수만 늘어 손해 |
| 같은 저자, SC'25 Workshops (arXiv 2508.03984) §4.1 [aside] | GEMM 출력 축약: y = x − mulhi(x, μ)·p, 이어서 조건부 −p, 조건부 +p. μ = floor(2^32/p − 1) | 상위 곱 1 + 하위 곱 1. 우리 conv의 `cv_mod`(fp32 몫, 상위 곱 없음)가 더 싸다 |
| Uchino 외, "DGEMM Emulation via Ozaki-II with FP8 Quantization", SC26 (arXiv 2603.10634) [aside] | FP8(E4M3) 텐서로 정확한 정수 곱: \|x\| ≤ 256을 x = 16h + l로 쪼개고 256·H + L + 16·(S − H − L) (Karatsuba 3곱). B200 실측: FP8 61~65, INT8 137~138 TFLOP/s | **INT8이 FP8의 2배 이상 빠르다.** FP8 경로로 바꿀 이유 없음 |
| Mazumder, Calotoiu, Hoefler, arXiv 2609.37693 §VIII [aside] | B200에서 E4M3 누산기 2^24까지 정확함을 확인. "No check drove an accumulator to 2^24 ... on ... the RTX PRO 6000" | FP 텐서의 정수 정확성은 우리 GPU에서 검증된 적이 없다. INT8 유지 |
| Matsuoka, "FP8 is All You Need (Part 2)", arXiv 2606.23698 §4.2, §8.3 [aside] | CRT 재구성을 GEMM + carry-save로: C ≡ Σ v_k·u_k (mod M), 바이트 전개 E = Σ_s 256^s Σ_k v_k·u_k^(s). 명령 수는 저자가 "projection"이라고 명시 | 우리 k_crt8이 이미 구현·측정한 형태. 새 정보 없음 |
| CROSS (Tong 외, HPCA 2026, arXiv 2501.07047) [aside] | Google TPU에서 BConv를 uint8 행렬곱으로. 가드: 4·L·255·255 < 2^32 | 같은 원리, 다른 하드웨어 |
| Intel AMX 타일 곱으로 CRT 변환·재구성(2026-10 저자 사전공개, https://www.texmacs.org/joris/amx/amx-v2.html) [미확인: aside가 존재만 보고] | 행렬 엔진으로 CRT를 한 CPU 구현 | 수치 미확인 |
| NVIDIA cuBLAS Ozaki-II 블로그(2026-11-13) | 이미 `papers.md` §2.5 | — |

결론: 범주 c에서 새로 가져올 것은 없다. 우리 변환·재구성은 문헌이 "제안"하는 수준을 이미 구현했다.

---

## 8. 여러 곱을 한꺼번에 처리하는 구조 (범주 d)

문헌의 처리량 지향 설계는 세 가지로 요약된다. (가) 커널 통합이 multi-stream보다 낫다(GIF-FHE §VI-A, HI-CKKS). (나) 단계별 전용 커널을 stream 파이프라인으로 겹친다(BatchZK, CAT: 최대 40%). (다) 상주 커널이 일을 atomic 카운터로 받아 간다(yrrid, AlpinDale 블로그). 이 코드는 (나)에 graph와 PDL을 더한 구조이고, (다)는 megakernel·persistent f2로 시험해 기각했다. 파이프라인 유휴가 2.6%이므로 스케줄 쪽에는 문헌상 남은 것이 없다.
새로 덧붙일 관점은 2.4절 하나다: 여러 커널이 한 SM을 번갈아 쓰면 명령 캐시(64 KiB)를 매번 새로 채운다. 이것은 문헌의 어느 설계에서도 다루지 않았다.

---

## 9. 측정할 가치가 있는 후보 (최대 5개, 기대 효과 순)

공통 주의: 기대치는 모두 2절 모델에서 나온 추정이고, 이 코드는 "명령 수로 예측이 안 된다"는 전력이 있다. 공식 서버 3 seed로만 판정할 것.

### 후보 1. k_i1의 global load가 건드리는 줄 수를 16 → 8로 (배치 변경 없이 lane 배정만)

- 지금: lane l이 열의 32바이트(i1 = 8l..8l+7)를 `LDG.128` 두 번으로 읽는다. 두 lane(2k, 2k+1)이 같은 64바이트 chunk에 있으므로 **명령 하나가 16줄에서 32바이트씩** 가져온다(열당 load wavefront 32개).
- 바꿀 것: 첫 명령에서 lane l이 chunk (l >> 2)의 16·(l & 3)바이트 위치 16바이트를 읽고(i1 = 4l..4l+3), 둘째 명령에서 chunk 8 + (l >> 2)를 읽는다(i1 = 128 + 4l..). **명령 하나가 8줄에서 64바이트씩**(wavefront 16개). thread는 "연속 4개 + 128 떨어진 연속 4개"를 갖게 되므로 단계 묶음을 3+2+3에서 **2+3+3**으로 바꾼다: 레지스터에서 단계 7, 6 → 첫 교환 → 단계 5, 4, 3 → 둘째 교환(현행 그대로) → 단계 2, 1, 0 → store(현행 그대로).
- 세어 본 비용: 버터플라이 수 동일(열·thread당 32), 교환 2회 동일, twiddle 레지스터 동일(지금 7 + 6 + 7개, 변경 후 6 + 7 + 7개), 조건부 뺄셈 동일. 바뀌는 것은 첫 교환의 shared 배치와 twiddle 표 색인뿐이다. 단, 첫 교환을 지금처럼 "16바이트 접근 2개 + scalar 8개"(요청 10개)로 유지할 수 있는지는 배치를 새로 짜 봐야 안다. 못 하면 shared 요청이 늘어 이득이 상쇄된다.
- 기대: 실험 2에서 줄 수 +16/명령이 +0.337 ms였다. 선형이면 −8/명령은 **약 −0.17 ms**, 모델(wavefront 80 → 64, i1 −20%)로는 −0.25 ms. 현실적으로 −0.05~−0.17 ms.
- 선행 조건: 대기 중인 실험 4(`master-i1scr`, 읽기 lane 순서만 섞음). 이것이 손해를 재현하지 못하면 "줄 수가 원인"이라는 전제가 무너지므로 후보 1은 버린다.
- 반증: 실험 4가 master와 0.05 ms 이내이거나, 변경 후 공식 시간이 0.05 ms 이상 줄지 않으면 기각.

### 후보 2. 2입력 덧셈 두 개를 `IADD.64` 하나로 묶기 (k_f2 → k_i1 → k_conv)

- 사실: CUDA 12.8 ptxas는 32비트 2입력 덧셈을 전부 `IADD3 ..., RZ`(ALU Heavy, 2클록)로 낸다. k_f2에서 u + v 형태가 warp당 390개다(2.6절). 64비트 덧셈은 `IADD.64`로 나오며, 실측 노트와 NVIDIA 포럼에 따르면 2입력 IADD는 빠른 쪽(ALU Lite)이다.
- 바꿀 것: 서로 독립인 두 버터플라이의 u + v를 64비트 덧셈 하나로 계산한다. PTX로 `mov.b64 %a, {%u0, %u1}; mov.b64 %b, {%v0, %v1}; add.u64 %s, %a, %b; mov.b64 {%s0, %s1}, %s`. 하위 절반에서 상위로 자리올림이 넘어가면 안 되는데, CT는 u < 2p, v < 2p, GS는 u, v < 2p, i1의 단계 0도 같아서 합이 항상 4p < 2^32이다(p < 2^30). **x − 2p(조건부 뺄셈)에는 쓸 수 없다**: 빌림이 상위 절반을 오염시킨다. 그래서 대상은 390개뿐이고 512개의 x − 2p는 그대로 남는다.
- 세어 본 비용과 이득: k_f2에서 IADD3 390개 → IADD.64 195개. 명령 −195개(3,760의 5.2%), ALU Heavy −780클록/warp(2,704의 29%). 레지스터 읽기 비용은 같다(64비트 피연산자 2개 = 짝 2 + 홀 2 = 2클록, 원래도 1클록 × 2). 범위 관리 연산 추가 없음. 위험: ptxas가 묶고 푸는 `mov.b64`를 MOV 명령으로 남기면(레지스터 쌍 배정 실패) 명령 수가 오히려 는다. 레지스터 쌍이 인접해야 하므로 레지스터 압박(k_f2 124/128)이 커질 수 있다.
- 기대: k_f2가 명령 수에 묶여 있다는 측정을 믿으면 최대 5,150 × 5% = 257 SM-µs = −0.17 ms. FMA Heavy(8클록/버터플라이)가 진짜 한도라면 0에 가깝다. 현실적으로 0~−0.1 ms.
- 순서: `work/mbench.cu`의 버터플라이 처리율(현재 12.7 lane-bf/clk/SM)로 먼저 확인.
- 반증: (가) SASS에서 `IADD.64`가 생기지 않거나 MOV가 묶은 쌍 수 이상 늘면 기각. (나) mbench 처리율이 1% 이상 오르지 않으면 기각. (다) `IADD.64`가 실제로 2클록짜리면(노트는 32비트 IADD만 직접 쟀다 [미확인]) 기각.

### 후보 3. 명령 캐시(64 KiB) 초과 여부를 재고, 넘으면 k_crt8을 줄이기

- 사실: k_crt8 63.4 KiB(무릎 62.5~64 KiB), k_f2 58.8 KiB, 큰 커널 둘의 합은 항상 64 KiB 초과(2.4절).
- 먼저 잴 것: 개발 pod에서 Nsight Compute로 graph 실행 중 `smsp__warps_issue_stalled_no_instruction`, `sm__icc_requests_lookup_miss`를 커널별로. NCU가 pod에서 안 되면 대체 실험: k_crt8에 실행되지 않는 코드를 4~8 KiB 덧붙인 변형(느려지면 캐시가 원인)과, 반대로 warp 역할별로 복제된 코드를 `__noinline__` 공용 함수나 루프로 묶어 8 KiB 이상 줄인 변형.
- 바꿀 것(초과가 확인되면): k_crt8을 56 KiB 이하로. 대상은 warp 역할별로 템플릿 전개된 GEMM(`crt8_gemm<W>`)과 4번 펼친 v 합.
- 기대: 모름(0~−0.1 ms). miss 1개 약 41클록, SM이 커널을 바꿀 때마다 최대 470~507줄. 다만 순차 코드라 미리 가져오기가 숨겨 줄 수 있다.
- 반증: no_instruction stall이 warp 활성 시간의 0.5% 미만이거나, 4~8 KiB 덧붙인 변형이 0.03 ms 이내면 기각. 그 경우에도 "k_f2를 62 KiB 넘게 키우지 말 것"은 규칙으로 남긴다.

### 후보 4. 커널별 "LSU 예산표"를 만들고, 요청 수·줄 수가 가장 큰 곳부터 줄이기 (k_conv 우선)

- 방법: 2.3절 규칙으로 블록 수명 대비 (가) 메모리 요청 수 × 2클록(SM 전체), (나) wavefront 수(SM 전체, 0.5~1개/클록), (다) 주소·데이터 레지스터 수 × 2클록(subcore별)을 센다. HyperDrive가 접근 패턴을 종류별로 세어 설계를 고른 것과 같은 방식이다. NCU가 되면 `l1tex__data_pipe_lsu_wavefronts*`, `smsp__warps_issue_stalled_mio_throttle`, `..._lg_throttle`로 직접 확인.
- 왜 conv인가: conv는 "발행 35%, 텐서 25%만 쓰는 지연 bound"로 진단됐고(6,982 SM-µs, 버터플라이 하한 2,275) shared 교환·barrier·staging이 남은 비용이다. 그 비용이 SM 공용 LSU 대기일 가능성이 있다. warp 20개가 한 통로를 쓰므로 warp를 늘린 실험(16 warp +3.9 ms)이 실패한 것도 설명된다.
- 바꿀 것: 예산표에서 (나)가 큰 접근(간격 32바이트 이상인 16바이트 접근 = 8 wavefront, 여러 줄에 걸친 global store)을 연속 주소로 재배치. (다)가 큰 store(`STG`는 주소 2 + 데이터 1 = 6클록)는 주소를 uniform 기준 + 상수로.
- 기대: 모름. 이것은 기법이라기보다 진단이다. conv에서 LSU 대기가 확인되면 여지가 가장 크다(conv의 5% = 349 SM-µs = 0.24 ms).
- 반증: conv의 mio_throttle stall 비율이 5% 미만이거나, 손으로 센 (가)+(나)가 블록 수명의 40% 미만이면 LSU는 원인이 아니다.

### 후보 5. (없음)

다섯 번째로 올릴 만한 것이 없다. 다음은 **하지 말 것**으로 정리한다.
- fp32 버터플라이, fp32 Shoup 몫: 소수 부족·정밀도 부족(6.3절).
- 불완전 NTT(Maverick): 추가 곱이 절약보다 큼(4절).
- `.L2::256B` 등 prefetch 크기 힌트: L40 측정에서 효과 0(3절).
- warp shuffle 교환(VeloFHE, sppark): LSU 통로를 똑같이 쓰고 값은 1개씩(2.3절).
- 7비트·FP8 텐서 조각(7절), Montgomery·Plantard·Neon식 곱(6.1절).
- k_f2를 62 KiB 넘게 키우는 변경(2.4절).

---

## 10. 확인하지 못한 것

- cicuvc 노트의 수치는 내가 재현하지 않았다. 대부분 RTX 5090 측정이고, PRO 6000 Server Edition에서 확인됐다고 명시된 것은 텐서 16클록, 텐서 피연산자 수집, 파이프 모델뿐이다. 명령 캐시와 LSU 수치는 5090 기준이다(같은 GB202 칩).
- `IADD.64`의 처리율(후보 2의 전제). 32비트 2입력 `IADD`를 CUDA 12.8에서 내게 하는 방법은 찾지 못했다.
- 명령 캐시 miss가 순차 코드에서 얼마나 숨는지(후보 3).
- L1 MSHR(동시에 처리 중인 miss를 기억하는 칸) 개수: 실리콘 수치를 찾지 못했다. FlashGPU-sim의 "L2 slice당 256 sector MSHR"은 시뮬레이터 설정값이다.
- sm_120에서 `L1::no_allocate`, `evict_first`, `discard`의 단독 A/B 수치를 낸 외부 자료는 없다. 우리 기록이 유일하다.
- Peregrine, MNEMOS, UniNTT 본문, AMX CRT 사전공개, BatchZK·GZKP 본문(사본만 봄).
- aside 보고서에 나온 2026년 날짜의 일부 출처(arXiv 2606.22588, 2609.15311, 2609.37693, 2606.23698 등)는 내가 원문을 직접 열어 보지 않았다.

## 부록. 재현 방법

- SASS 통계: `cuobjdump -sass solve.o`를 함수별로 나눠 명령 이름과 피연산자 형태를 센다. k_f2의 2입력 덧셈은 `IADD3 R, PT, PT, R, -UR, RZ`(512), `IADD3 R, PT, PT, R, R, RZ`(390) 형태로 나온다.
- 소수 개수: k = 1..2^(B−17)−1에 대해 k·2^17 + 1의 소수 여부를 시험 나눗셈으로 판정(B = 22, 23, 24).
- 실측 노트: https://github.com/cicuvc/nvidia-sass-document 의 `notes/sm120/gb202_compute_pipelines.md`, `mio_lsu_xu_topology.md`, `icache_topology.md`, `subcore_compute_conflict.md`, `fmaheavy_latency.md`.
