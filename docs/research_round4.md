# 논문 조사 4차 종합: 남은 7일 동안 무엇을 시도하고 무엇을 버리나 (2026-11-21)

> 2026-11-22 후속: AMX 입력 변환을 실제 구현했고, CUDA12.8 드라이버 그래프의 kern/ctx 경로도 헤더 컴파일로 확인했다. 최신 판단은 [6차 조사](research_round6.md)를 우선한다. 아래 비용 모형을 새 방법의 불가능 증명으로 해석하지 않는다.

대상: 정리판 5차 (128곱 배치 11.2 ms, 목표 10.0 ms 미만, 줄여야 할 양 1.2 ms).
조사 갈래 다섯: (1) 텐서 코어와 일반 정수 연산(ALU)을 함께 쓰는 NTT, (2) 영지식 증명(ZK)·메르센 소수 탐색(GIMPS) 쪽 GPU 코드, (3) 동형암호(FHE) GPU 라이브러리, (4) 다른 수학적 변환, (5) CPU 병행·전력·시스템 기법.
아이디어 37개를 우리가 이 GPU에서 잰 처리율로 다시 셌다. 다섯 조사의 수치를 서로 대조하면서 고친 내용은 3절에 있다.

---

## 0. 결론 먼저

1. **배치를 0.15 ms 넘게 줄일 수 있는 새 방법은 하나뿐이고, 규칙 판정을 먼저 받아야 한다.** 바로 CPU 병행(4.2절)이다. 서버 CPU 코어로 곱 2~3개를 직접 계산하고 GPU는 125~126개만 맡는다. 허용되면 0.17~0.26 ms를 줄인다.
2. **논문이 실제로 보태는 것은 이미 진행 중인 k_conv 역할 분리(P1, `kcvs`)의 설계 지침이다.** 역할 분리와 warp 안 파이프라인을 함께 쓰고, `setmaxnreg`로 레지스터를 역할별로 나누라는 것이다. B fragment 수정(`cv-bfrag`) 위에서 더 얻을 기대치는 0.1~0.25 ms다.
3. **수학 쪽은 막혀 있다.** 소수 31개 중 하나를 빼려면 표현 범위가 26.2비트 더 필요하다. 결정적 기법을 모두 합쳐도 7비트밖에 못 줄이고, 정확성을 포기하는 통계적 경계로도 19비트가 모자란다. 연산 수를 줄이는 변환(Schönhage–Strassen, 확장체, Nussbaumer, Z_q 직접 NTT 등)은 이 크기(N = 2^16, 1747비트)에서 모두 일이 1.5~20배 늘어난다.
4. **우리는 공개된 최고의 GPU NTT보다 SM·클럭당 이미 1.6~30배 빠르다.** 따라 할 문헌이 없다는 뜻이다. 남은 여지는 우리 파이프라인 안의 대기다. 배치 시간의 약 57%가 버터플라이가 아닌 일이나 기다림이다.
5. **10 ms까지의 셈:** 진행 중인 세 구조 변경(`cv-bfrag`, `kcvs`, `icrt`)의 중심 추정을 합치면 약 0.55 ms, 결과는 약 10.65 ms다. 셋이 모두 상한에 닿고 CPU 병행까지 허용돼야 약 10.0 ms가 된다(5절).

---

## 1. 용어 풀이 (처음 읽는 사람용)

| 용어 | 뜻 |
|---|---|
| NTT | 정수판 고속 푸리에 변환. 다항식 곱을 "점마다 곱하기"로 바꿔 준다. 길이 65536 NTT 한 번은 버터플라이 524,288개다. |
| 버터플라이 | NTT의 기본 연산. 값 두 개를 받아 하나에 회전인자(twiddle)를 곱하고 더하기·빼기를 한다. 우리 코드는 Shoup 방식이고, 곱셈 3번(상위 곱 1 + 하위 곱 2)이 든다. |
| 소수(RNS) | 1747비트 수를 30비트 소수 31개로 나눈 나머지로 들고 다니는 방식. 소수마다 따로 NTT를 한다. 마지막에 CRT(중국인의 나머지 정리)로 되돌린다. |
| 텐서 코어, MMA | 작은 행렬 곱 전용 장치. 여기서는 INT8(8비트 정수) 행렬 곱 m16n8k32 한 번이 곱셈-덧셈(MAC) 4,096개다. |
| SM, warp | GPU는 SM(연산 블록) 188개로 되어 있다. warp는 함께 움직이는 스레드 32개 묶음이다. |
| lane-bf/clk/SM | SM 하나가 1클록에 끝내는 버터플라이 수(스레드 하나의 버터플라이 하나를 1로 센다). |
| element-stage | 값 하나가 NTT 단계 하나를 지나는 것. 버터플라이 하나 = element-stage 2개. |
| 작업 빼기(knock-out) | 커널에서 일부 작업을 지운 판을 재서 "그 작업이 공짜라면 얼마나 빨라지나"를 보는 진단. 같은 작업을 다른 곳에 숨길 때 얻을 수 있는 이득의 상한이 된다. |
| SM-µs | SM 하나가 1 µs 일한 양. 파이프라인이 쉬지 않고 돌아서(유휴 2.6%) 배치 시간 ≈ 모든 커널의 SM-µs 합 / 188이다. |
| 공동 실행(co-run) | 한 SM 안에서 텐서 코어 warp와 버터플라이 warp를 동시에 돌리는 것. |

---

## 2. 검산에 쓴 측정값

모두 우리 서버(RTX PRO 6000 Blackwell Server Edition, 약 2310 MHz)에서 잰 값이다.

| 항목 | 값 | 출처 |
|---|---|---|
| 버터플라이 처리율 (16 warp, 버터플라이만) | 12.35 lane-bf/clk/SM (8 warp는 11.27) | 원저자 진단 G1 |
| Shoup 버터플라이의 이론 상한 | 16 lane-bf/clk/SM (곱셈 파이프에서 버터플라이 하나에 8클록) | cicuvc sm_120 노트 |
| INT8 MMA 단독 | 0.25 /clk/SM = 1,024 MAC/clk/SM | G1 |
| 공동 실행 | 버터플라이는 단독의 78%(8.76), MMA는 63%(0.157). 합친 처리량 1.41배 | G1 |
| 공동 실행 간섭 | MMA 하나가 버터플라이 16개분의 ALU 시간을 빼앗는다: (11.27 − 8.76) / 0.157 = 16.0 | G1에서 계산 |
| 작업 빼기 (배치 기준) | k_f2 NTT+pointwise −1.39 (pointwise만 −0.51), k_conv GEMM −0.50, k_conv NTT −0.43, k_i1 뼈대 −0.36, k_crt8 뼈대 −0.09 ms | bench-ko1 |
| B fragment 표 | k_conv가 작업마다 읽는 B fragment를 레지스터 값으로 바꾸면 −0.33 ms | G0 t64 |
| 구조 상한 | conv NTT + i1 계산 + crt8 계산을 모두 빼도 −1.44 ms | G0 j36 |
| k_conv 상태 | 명령 발행 사용률 약 35%, 텐서 코어 약 25% → 지연·lockstep에 묶여 있다 | 원저자 r47cv |
| k_conv 한 작업의 시간 구성 | 8,200클록 중 GEMM 2,850, T0 load와 단계 0..3 1,550, 단계 4..7 960, staging 650, store 500, 작업 사이 대기 900 | 원저자 r47cv |
| 단독 실행 (128곱) | k_conv 7.61, GEMM 뺌 7.63 (이미 숨어 있음), NTT 뺌 5.06 ms | diag-mode2 |
| L2 | load+store 합 약 5.9 TB/s, k_i1과 평면 store를 묶는다 | 원저자 기록 |
| 클럭 | 82 ms 쉰 뒤 첫 배치는 2332 MHz로 시작해 2293 MHz로 끝난다(평균 약 2310, 최대 2430) | bench-clk1 |
| 곱 하나당 GPU 시간 | 11.2 ms / 128 = 87.5 µs | |

---

## 3. 교차 검산에서 고친 것

다섯 조사의 수치를 측정값과, 그리고 조사끼리 맞춰 봤다. 결론이 바뀌거나 숫자가 고쳐진 것만 적는다.

| # | 대상 | 조사 원문 | 고친 내용 |
|---|---|---|---|
| 1 | FlashAttention-3(FA3) 비교 | "역할 분리만 +2%, 파이프라인만 0%, 둘 다 +16%" | **잘못 읽었다.** 원문 Table 2를 다시 열어 보니 행이 셋뿐이다. 둘 다 쓴 판 661 TFLOPS(3.538 ms), 파이프라인을 뺀 판 582(4.021 ms), 역할 분리를 뺀 판 570(4.105 ms). "둘 다 없는" 행은 없다. 그래서 FA3는 "하나를 빼면 12~14% 느려진다", 곧 둘을 같이 써야 한다는 근거는 되지만 우리 k_conv(둘 다 없음)의 이득을 추정하는 데는 쓸 수 없다. FA3는 Hopper의 비동기 wgmma에 기대는데 sm_120에는 wgmma가 없다는 점도 옮겨 오기 어려운 이유다. |
| 2 | P1(k_conv 역할 분리) 기대 이득 | 두 조사 모두 0.14~0.15 ms | **0.14는 비관적이고, G0 상한 0.74는 낙관적이다.** 0.14는 "GEMM과 NTT가 각자 장치를 꽉 채운다"고 보고 G1 공동 실행 효율(78%, 63%)을 곱한 값이다. 그런데 k_conv는 발행 35%, 텐서 코어 25%만 쓰고 있어서 꽉 찬 상태에서 잰 간섭이 그대로 걸리지는 않는다. 반대로 G0의 −0.74는 NTT를 아예 지우고 grid까지 다시 맞춘 값이라, 일을 숨기는 것보다 크다. 실제 커널은 보통 상한의 절반쯤 얻으므로 단독 기대치는 약 0.2~0.37 ms다. |
| 3 | P1과 `cv-bfrag`의 겹침 | 따로 계산 | **둘은 같은 시간을 노린다.** k_conv GEMM 구간의 비용(−0.50) 안에 B fragment load(−0.33)가 들어 있다. `cv-bfrag`가 그중 0.2~0.3을 먼저 가져가면 P1이 GEMM 뒤에 숨길 시간은 0.2~0.3만 남는다. 그래서 `cv-bfrag` 다음에 얹는 P1의 증분 기대치는 **0.1~0.25 ms(중심 0.15)**다. 둘을 합쳐 0.3~0.45로 보고, 단순 합 0.5~0.6은 쓰지 않는다. |
| 4 | P4(k_i1 + k_crt8 합친 커널을 SM 약 40개에서) | 40 SM이면 1.8~2.8배 모자람 | 계산은 맞다: i1 + crt8 = 5,628 SM-µs/곱 × 128 = 720 SM-ms, SM 40개 × 10 ms = 400 SM-ms. 여기에 **진행 중인 `icrt`의 관문을 대입했다.** 열 하나가 44k → 32k SM-cycle이 되면 1.375배 효율이다. 1.8배에 못 미치므로 40 SM 정적 분할은 관문을 통과해도 손해다. 정적 분할을 한다면 약 47~52 SM 이상이 필요하다. 분할 없이 일반 스케줄로 돌리면 `icrt`의 효율 이득이 그대로 남는다. P4의 이득은 분할이 아니라 합치기에서 온다. |
| 5 | green context(SM 분할) 시험 | 1일짜리 가능성 시험 | **도구 버전 확인이 먼저다.** NVIDIA 프로그래밍 가이드 4.7절을 다시 열어 보니 런타임 API(`cudaGreenCtxCreate`, 실행 컨텍스트, 노드별 `.ctx`)는 "Starting from CUDA 13.1"이다. 우리 컴파일 환경은 CUDA 12.8.1이라 드라이버 API(`cuGreenCtxCreate`)로만 할 수 있고, 그 경로로 그래프 노드에 컨텍스트를 붙일 수 있는지는 확인하지 못했다. |
| 6 | CPU 병행의 코어 수 | 24코어 | 우리 노트(research_contest_and_github 1.5절)에는 "Intel Xeon 6776P (24코어 할당)"이라고만 적혀 있다. 물리 코어 24개인지, 하이퍼스레드 24개(물리 12개)인지 모른다. 이 차이로 CPU가 맡을 수 있는 곱 수가 3~4개에서 1~2개로 바뀐다. 버터플라이당 약 1클록이라는 전제는 Intel HEXL 논문 Table 1로 다시 확인했다(길이 16384 정방향 NTT 33.1 µs, Xeon 8360Y 2.4 GHz → 버터플라이당 0.69클록, 터보 3.5 GHz 기준 1.0클록). |
| 7 | setmaxnreg | sm_120a 지원 | CCCL 문서를 다시 열어 확인했다: `setmaxnreg.inc/dec.sync.aligned.u32`의 지원 목록에 SM_120a, SM_120f가 있다. |
| 8 | k_f2에 텐서 코어를 넣는 안 | 조사 셋이 각자 계산 | 모형은 서로 다르지만(−1~−3%, +0.10~+0.16 ms, +0.28 ms) **세 결과 모두 손해 쪽**이다. 이 숫자들 중 무엇을 고르든 결론은 같다. |
| 9 | 통계적 경계로 소수 하나 빼기 | 두 조사 각자 계산 | ZK 조사 "6σ ≈ 2^906, 2\|C\|에 907비트", 수학 조사 "6σ + 부호 907.0비트". 서로 맞고, 둘 다 소수 30개의 곱 899.07비트보다 크다. |

---

## 4. 시도할 것 (남은 7일 기준, 이득/일 순)

마감은 2026-11-29 00:00 UTC(한국 시간 09:00)이고, 등록은 11-28 밤으로 정해 두었다. 실제로 일할 수 있는 날은 약 6일이다. 서버 측정은 한 번에 15~25분이고 한 건씩만 돌릴 수 있다.

| 순위 | 이름 | 기대 이득 | 남은 노력 | 이득/일 | 진행 조건 |
|---|---|---|---|---|---|
| 1 | k_conv 역할 분리(`kcvs`)에 두 작업 겹치기와 `setmaxnreg` 더하기 | 0.15 ms (0.1~0.25, `cv-bfrag` 위 증분) | 약 2일 (이미 진행 중) | 약 0.075 ms/일 | 모드 13: 평면이 비트 단위로 같고 단독 20% 이상 빠름. 이어서 채점 조건에서 0.10 ms 이상 |
| 2 | CPU 병행: 곱 2~3개를 서버 CPU가 계산 | 허용되면 0.17~0.26 ms, 위험을 반영하면 약 0.06 ms | 진단 0.5일 + 구현 2.5~3일 | 허용 시 약 0.07, 위험 반영 약 0.02 ms/일 | 주최 측의 서면 답변 + 진단에서 24스레드 합계 110 NTT/ms 이상 |
| 3 | (조건부) green context로 SM 정적 분할 시험 | 직접 이득 0 (P4 판단 자료) | 약 1일 | — | `icrt`가 관문을 통과하고 P4를 정적 분할로 하겠다고 정했을 때만. 먼저 서버 CUDA 버전 확인 |
| 4 | (권하지 않음) G1' 미세측정: k_f2용 텐서 코어 단계 | 0 | 약 1시간 | — | 레지스터 계산만으로 이미 닫힌다(4.4절). 숫자로 닫아야 할 때만 |

### 4.1 k_conv 역할 분리 + 두 작업 겹치기 + setmaxnreg (`kcvs` 보강)

**쉬운 설명:** 지금 k_conv는 warp 16개가 모두 "행렬 곱(GEMM) → 버터플라이(NTT) → 저장"을 같은 박자로 한다. 그래서 GEMM을 하는 동안 정수 연산 장치가 놀고, NTT를 하는 동안 텐서 코어가 논다. 역할 분리는 warp를 "GEMM 담당"과 "NTT 담당"으로 나눠 두 장치를 동시에 일하게 하는 것이다. 논문들은 여기에 더해, 한 warp 안에서도 다음 작업의 GEMM을 지금 작업의 NTT 사이에 끼워 넣어야(두 작업 겹치기) 효과가 크다고 말한다.

**문헌이 보태는 것:**
- WarpDrive(HPCA 2025)는 블록마다 텐서 코어 warp 4개와 CUDA 코어 warp 4개를 두었고, subcore(SM 안의 실행 엔진 4개)마다 두 종류가 다 있게 배치했다. A100에서 융합의 이득은 4~7%였다.
- FA3(2024)에서는 역할 분리와 warp 안 파이프라인 가운데 하나만 빼도 12~14% 느려졌다(3절 1번). 둘을 따로따로 시험하지 말고 같이 만들라는 근거다.
- CUTLASS의 SM120 ping-pong 방식(MMA warp 4개짜리 묶음 둘이 서로 다른 타일을 번갈아 처리)이 barrier 설계의 본보기다.
- `setmaxnreg`(sm_120a 지원 확인)를 쓰면 GEMM warp의 레지스터를 줄이고 그만큼 NTT warp에 더 줄 수 있다. NTT warp가 레지스터 부족으로 느려지지 않게 하는 장치다.

**숫자:**
- 포화 모형: max(0.50/0.63, 0.43/0.78) = 0.79 ms, 직렬 0.93 대비 0.14 ms. k_conv가 장치를 25~35%만 쓰고 있어 비관적인 값이다.
- G0 상한: NTT를 빼고 grid 112로 맞추면 −0.74. 같은 grid 104에서 NTT만 뺀 판은 −0.344, NTT와 GEMM을 둘 다 뺀 판은 −0.317이다. NTT가 없으면 GEMM은 이미 숨어 있다는 뜻이다.
- 단독 실행에서도 GEMM을 빼면 시간이 그대로다(7.61 → 7.63). 그래서 역할 분리로 실제로 숨길 것은 "GEMM 구간에 들어 있는 입력 load와 B fragment load의 대기"다. 바로 이 부분을 `cv-bfrag`가 먼저 줄인다(3절 3번).
- 결론: `cv-bfrag` 위에 얹는 증분은 0.1~0.25 ms, 중심 0.15 ms.

**실험:** `bench`에서 82 ms 쉰 뒤 첫 배치 방식으로 세 판을 비교한다. (i) 지금 설계대로의 `kcvs`(GEMM warp 8 + NTT·store warp 8, mbarrier 우편함). (ii) 여기에 원저자 `k_cvx` 방식의 두 작업 겹치기를 더한 판. (iii) (ii)에 `setmaxnreg.dec`(GEMM warp 64~96)와 `.inc`(NTT warp)를 더한 판. 모두 `cv-bfrag` 위에 얹는다. 가장 좋은 단일 판보다 0.05 ms(흔들림의 2배) 이상 빨라야 채택한다. 원저자의 `k_cvx`는 아직 illegal instruction으로 멈추므로 코드는 참고만 한다.

### 4.2 CPU 병행 (규칙 질문이 먼저)

**쉬운 설명:** 하네스는 `fherma_run`에 a, b의 호스트(CPU 메모리) 사본도 넘겨 준다. 시계가 도는 동안 CPU 코어들이 곱 몇 개를 직접 계산하고, 결과를 복사 엔진으로 GPU 메모리에 올린다. GPU는 남은 곱만 계산한다. a, b를 건드리는 모든 일이 호출 안에 있으므로 "Everything that touches a and b belongs inside the call"은 지킨다.

**숫자:**
- CPU 곱 하나의 비용: 50비트 소수 71개(곱이 2^3511보다 커야 함)로 소수마다 정방향 2번 + 역방향 1번 = NTT 213번. 213 × 524,288 × 0.91~1.0클록 = 1.02~1.12억 클록. 변환(a, b → 나머지)은 IFMA 명령으로 약 0.4~0.6억 클록, CRT는 약 0.2~0.3억 클록, 기타 0.08억 클록. 합계 약 2.0~2.1억 클록이고, 3.0~3.4 GHz에서 코어 하나로 60~69 ms다.
- 쓸 수 있는 시간은 약 10.3 ms다. 물리 코어 24개면 247 core-ms이므로 곱 3.6~4.1개가 들어간다. 안전하게 3개로 잡는다. 물리 12개 + 하이퍼스레드면 약 13.8코어분이라 2.1~2.4개, 곧 2개다. AVX-512 전 코어 클럭이 2.6 GHz까지 내려가면 각각 3.0~3.2개, 1.8개로 준다.
- GPU가 아끼는 시간: 곱 하나에 87.5 µs. k = 1/2/3/4이면 0.09/0.175/0.26/0.35 ms.
- 결과 업로드: 곱 하나에 14.4 MB, 44 GB/s(우리가 잰 h2d 속도)로 0.33 ms이고 GPU 계산과 겹친다. 8조각으로 나누면 마지막 꼬리는 약 0.04 ms다.
- 다른 개선과 거의 그대로 더해진다(GPU가 빨라지면 곱 하나의 몫이 줄어 이득도 조금 준다).

**위험 (이득보다 크다):**
- 대회 이름이 "GPU-accelerated"이고, 위원회가 소스를 검토하며, 주최 측은 계산이 다른 곳으로 옮겨 간 사례가 나올 때마다 규칙을 두 번 조였다(11-15, 11-17).
- 전역 할당자 문의에 대한 공식 답(2026-09-24)이 "we would rather the ranking did not turn on it ... Feel free to ask before you build on it"이었다. 같은 태도라면 허용될 확률은 낮게 봐야 한다. 내 추정으로 약 30%다.
- 위반으로 판정되면 이 항목만이 아니라 구현 전체가 제외될 수 있다.

**진행 순서:**
1. 오스카가 주최 측에 서면으로 묻는다. 엔지니어링 비용은 0이고 오늘 보낼 수 있다.
2. 진단은 다음 bench 실행에 끼워 넣는다. `fherma_init` 안(시간을 재지 않고, a, b와 무관)에서 `nproc`, `sched_getaffinity`, `/sys/fs/cgroup/cpu.max`, `thread_siblings_list`를 읽는다. HEXL(Apache-2.0) 길이 65536·50비트 NTT를 1/12/24 스레드로 각 2초 돌리고, 34×71 IFMA 변환 미세 커널을 잰다. AMX 사용 허가(`arch_prctl`)도 확인한다. 결과는 d2h 예외 note로 받는다. 진행 조건: 24스레드 합계 110 NTT/ms 이상(변환과 CRT를 0.7배 몫으로 쳐서 곱 3개분), 그리고 24스레드에서 NTT 하나가 1스레드보다 1.3배 넘게 느려지지 않을 것.
3. 둘 다 11-24까지 통과하면 컴파일 스위치(기본값 꺼짐) 뒤에 구현한다. CPU가 늦으면 남은 곱을 GPU로 돌리는 대비 경로가 필요하다.
4. 서면 허가 없이는 제출 빌드에 켜지 않는다.

### 4.3 (조건부) green context SM 분할 시험

**쉬운 설명:** GPU의 SM을 두 묶음으로 나눠 앞쪽 커널(k_conv, k_f2)과 뒤쪽 커널(k_i1, k_crt8)이 서로 다른 SM에서만 돌게 하는 기능이다. P4의 전제인 "정적 분할"이 손해인지를 커널을 합치기 전에 싸게 확인하려는 시험이다.

**숫자:** 지금 효율로는 i1 + crt8에 SM 65~72개가 있어야 10 ms 안에 끝난다. `icrt`가 관문(1.375배)을 통과해도 47~52개가 필요하다(3절 4번). P4가 정적 분할을 고집하지 않으면 이 시험은 필요 없다. CUDA 13.1 이전에는 드라이버 API로만 되고, 그래프 노드와 섞어 쓸 수 있는지 확인되지 않았다(3절 5번).

**실험(하게 된다면):** i1·crt8 노드를 SM 40/56/72개짜리 컨텍스트에 둔 그래프를 82 ms 쉰 뒤 첫 배치로 잰다. 모든 크기가 기준보다 0.3 ms 넘게 느리면 정적 분할을 버린다.

### 4.4 (권하지 않음) G1' 미세측정

**쉬운 설명:** k_f2가 도는 동안 노는 텐서 코어에 NTT 일부(radix-16 단계)를 맡기면 빨라지는지를 SM 하나에서 재 보는 것이다.

**닫히는 이유:** 256점 행 하나를 텐서 코어로 하면 MMA 32개가 든다. 간섭(32 × 16 = 512)에 축약과 회전인자 비용(670~790)을 더하면 버터플라이 1,180~1,300개분의 ALU 시간이 든다. 같은 행을 버터플라이로 하면 1,024개다. 축약과 회전인자가 공짜라고 쳐도 상한은 k_f2 NTT 시간의 +20%, 곧 −0.15 ms다. 게다가 텐서 코어 warp에 레지스터가 약 140개 필요해서, SM당 블록 2개에 필요한 한도 128을 넘는다. SM당 1블록으로 줄이면 +1.2 ms라는 측정이 이미 있다. 그래도 숫자로 닫아야 한다면 1시간짜리 측정으로 하고, 진행 조건은 128레지스터 안에서 26 element-stage/clk/SM 이상이다.

---

## 5. 10 ms까지의 셈

| 항목 | 상태 | 중심 | 범위 | 근거 |
|---|---|---|---|---|
| 출발점 (정리판 5차) | | 11.2 ms | 11.2~11.37 (서버 상태에 따라) | 채점 |
| `cv-bfrag` | 진행 중 | −0.20 | −0.1~−0.3 | t64 상한 −0.33 |
| `kcvs` + 4.1절 보강 (`cv-bfrag` 위 증분) | 진행 중 | −0.15 | −0.1~−0.25 | 3절 2·3번 |
| `icrt` (정적 분할 없이) | 진행 중 | −0.20 | 0~−0.4 | o48 상한 −0.81, 심사자 −0.4 |
| CPU 병행 (허용될 때만) | 미착수 | 0 (허용 시 −0.2) | 0~−0.26 | 4.2절 |
| **합계** | | **약 10.65 ms** | 약 9.99~11.0 ms | |

- 구조 변경 셋은 서로 겹치는 시간을 노린다. 그래서 단순 합에 G0 j36(−1.44)의 "실제로는 상한의 절반쯤 얻는다" 규칙을 적용하면 약 −0.72다. 위 중심 합 −0.55와 크기가 비슷하다.
- 10.0 ms 미만은 모든 항목이 상한에 닿고 CPU 병행이 허용될 때만 나온다. 구조 심사자의 추정(약 5%)과 같은 결론이다.

---

## 6. 배제한 것과 이유

### 6.1 텐서 코어로 NTT를 하는 방법들

| 아이디어 | 쉬운 설명 | 숫자 | 판정 |
|---|---|---|---|
| k_f2에 WarpDrive식 혼합 (텐서 코어 warp가 radix-16 행 단계 담당) | 16점 DFT를 8비트 행렬 곱으로 하고 남은 행은 버터플라이로 | 행 하나에 ALU 1,180~1,300 대 1,024. 합친 처리율 23.4~23.7 대 24.0 element-stage/clk(−1~−3%). 이상적 상한 −0.15 ms. 레지스터 약 140 > 128 | 이득 없음 |
| 축약을 다음 GEMM에 접기 (CROSS 방식) | 단계 사이의 나머지 계산을 상수표에 미리 넣어 ALU 일을 없앰 | MAC이 3배(element-stage당 128). 간섭 0.50 + ALU 0.09 = 버터플라이 0.59개분 대 0.50 | 이득 없음 |
| radix-4/8 + 회전인자를 상수에 접기 | 더 작은 행렬로 MAC을 줄임 | 접은 경우에만 +3~11%. 그런데 MMA마다 상수 load가 필요해 LSU를 넘는다(0.157 명령/clk + 기존 교환, 한도 약 0.5). R=8 상수표 96 KB/소수 | 이득 없음 |
| 축약 비용 줄이기 (중복 표현, Proth 소수 Montgomery, fp32 몫) | 행렬 곱 뒤의 나머지 계산을 더 싸게 | 어떤 방식이든 원소당 패스마다 약 6명령. 최선의 조합도 +2.4%(약 0.02 ms) | 이득 없음 |
| 4×4 자릿수 pointwise나 불완전 NTT의 끝을 텐서 코어로 (F-STORM, Maverick) | 점별 곱을 작은 행렬 곱으로 | 두 피연산자가 모두 데이터라 재사용이 4 이하. 텐서 코어 시간 3.8~7.6 ms를 들여 최대 0.7 ms를 아낌 | 이득 없음 |
| FP64 텐서 코어 NTT (Neo, HyperDrive) | 53비트 부동소수 행렬 곱으로 조각 수를 줄임 | 이 GPU의 FP64는 FP32의 1/64 속도. 약 0.25 대 24 element-stage/clk | 해당 없음 |
| DFT-256 통째 GEMM (CROSS의 TPU 방식) | 변환 전체를 큰 행렬 곱 하나로 | 텐서 코어 시간 28.7 ms (우리 MAC:IMAD 비는 16, TPU는 58~100) | 이득 없음 |
| MMA를 전치(transpose) 장치로만 쓰기 | 데이터 교환을 행렬 곱의 부수 효과로 | 원소당 명령이 지금 stmatrix/ldmatrix 교환의 약 200배 | 이득 없음 |

### 6.2 ZK·GIMPS 쪽 기법

| 아이디어 | 쉬운 설명 | 숫자 | 판정 |
|---|---|---|---|
| FP32 FFT 채널 + 정수 나머지 (PRPLL 혼합형) | 싼 부동소수 FFT가 근삿값을, NTT가 정확한 나머지를 줌 | FP32가 주는 범위는 통계적으로 약 21비트, 엄밀하게 약 16비트. 소수 하나를 빼려면 27비트 필요. 채널 비용 약 +0.15 ms | 이득 없음 |
| 메르센 소수 GF(p²) 채널 (M31/M61) | 나머지 계산에 곱셈이 필요 없는 소수 | 쓸 수 있는 소수가 2개(92비트, 필요 925비트). 같은 곱셈 시간에 발행 슬롯 +79% | 불가 |
| ZK식 특수형 소수 (BabyBear/KoalaBear형) | 곱셈을 시프트·덧셈으로 바꿈 | 920비트를 덮으려면 4항 소수만 가능. 병목이 곱셈 파이프 8클록에서 ALU 10클록으로 옮겨 감(약 +0.2 ms) | 이득 없음 |
| 텐서 코어 NTT를 최적 radix로 다시 계산 (TensorZKP) | 6.1과 같은 생각, radix-4 | radix-4에서도 ALU 축약이 바꿔 주는 버터플라이 일과 같다. +12~18% 느림 | 이미 시도 |
| 2층 즉석 회전인자를 k_conv에 | 큰 표 대신 작은 표 둘의 곱 | k_f2는 이미 이렇게 한다. k_conv에서는 곱셈이 약 2배(90 대 96 IMAD)가 되는데 표 load는 이미 coalesce됨 | 이득 없음 |
| 0 평균 자릿수와 통계적 경계 (PRPLL) | 부호 있는 자릿수 + 최악이 아닌 관측치로 범위 결정 | 최악 경우 약 2비트, 통계적으로 6σ 2^906이 필요해 899.07을 넘음. q−1 극단 입력에서 깨짐 | 이득 없음 |
| 순열·배치 계약 (ICICLE 자릿수 반전 병목) | 메모리 접근 순서 최적화 | 우리는 비트 반전 패스가 없다. lane 순서 실험은 이미 함(±0.1~0.29 ms) | 이미 시도 |

### 6.3 FHE GPU 라이브러리 기법

| 아이디어 | 쉬운 설명 | 숫자 | 판정 |
|---|---|---|---|
| 비대칭 역방향 분할 (k_f2 6단계 / k_i1 10단계) | 병목 커널의 일을 다음 커널로 옮김 | k_f2 −0.073, k_i1 +0.07~+0.10. 순 −0.07~+0.05, 중심 +0.02 | 이득 없음 |
| k_f2에 텐서 코어 단계 | 6.1과 같음 | 7.6 대 6.33 SM-clk/점, 약 +0.28 ms | 이득 없음 |
| 즉석 회전인자 생성 OT/EOT (Cheddar) | 회전인자 표를 읽지 않고 계산 | k_f2의 global I/O는 이미 숨어 있다(−0.024). Shoup 짝을 만들 수 없어 Montgomery로 가야 하고, 그러면 곱셈 파이프 +25% | 이득 없음 |
| 불완전 NTT로 패스 합치기 (cuTraNTT) | 마지막 몇 단계를 생략하고 작은 다항식 곱으로 보상 | 1단계 생략: NTT −0.10, pointwise 약 2배(+0.5). 순 약 +0.4 ms | 이득 없음 |
| L2를 고려한 배치, 상보적 파이프라인, CUDA Graphs (Theodosian) | 커널 묶기와 실행 순서 | 이미 다 있다. 유휴 2.6%, 순서와 grid는 최적에서 0.03 ms 이내 | 이미 시도 |
| 30비트 나머지 압축 저장 | 16값을 15워드에 | L2 바이트 1/16 = 0.35 ms 몫이지만 L2 병목 구간에서만 실현돼 최대 0.05~0.1. 16 B 정렬이 깨지는 위험(lane 순서 효과 최대 0.29 ms) | 이득 없음 |
| 소수 선택 묘수 (Cheddar 부호 Montgomery 등) | 더 싼 범위 관리 | 31비트 소수 30개 +0.8 ms, p<2^29 +0.1 ms (둘 다 측정). 부호 Montgomery는 곱셈 파이프 +25% | 이미 시도 |

### 6.4 다른 수학적 변환

| 아이디어 | 쉬운 설명 | 숫자 | 판정 |
|---|---|---|---|
| 범위 깎아 31번째 소수 빼기 | 결과가 들어갈 구간을 더 정확히 계산 | 필요 26.2비트. 여유 0, 위치별 구간, 균형 자릿수를 다 합쳐 918.31비트(19.2비트 부족). 빼더라도 이득은 약 0.07 ms | 이득 없음 |
| 고속 곱셈 이론 (Fürer, Harvey–van der Hoeven, 잘린 곱) | 점근적으로 빠른 알고리즘 | O(n log n) 알고리즘은 n ≥ 2^(1729^12)부터 작동. 이 크기에서는 Kronecker + 워드 소수가 최선(HvdH 2017) | 해당 없음 |
| 확장체 GF(p²) DGT, 원(circle) FFT | 복소수처럼 두 값을 한 점에 | 곱셈 최대 6% 감소, 덧셈 +31%. 싸게 축약되는 채널은 M31 하나 | 이미 시도(같은 거래를 Winograd에서 측정, 손해) |
| Nussbaumer/Schönhage 합성 근 | 곱셈 없는 외부 변환 | 2배 패딩 때문에 167N 대 110N bf-eq (1.52배) | 이득 없음 |
| Schönhage–Strassen(Fermat 링) | 회전인자가 시프트 | 변환 발행 −23%, 그러나 점별 큰 수 곱 때문에 전체 2.4배, 데이터 2배 | 이득 없음 |
| 일반화 Fermat 소수 (Covanov–Thomé) | 큰 채널, 근 곱이 자리 회전 | CRT 비트당 비용 3.4배 | 이득 없음 |
| θ-표현 (HvdH 2018, PMNS) | cY 접기를 −1로 바꿔 소수 하나 절약 | 소수 1개 절약(−0.07 ms), 입력 변환 21배(약 +10 ms) | 이득 없음 |
| Z_q 위 직접 NTT | q ≡ 1 mod 2^18이라 변환 부피 절반 | 회전인자가 1747비트로 빽빽함(최소 NAF 무게 530). 텐서 코어 시간 21.9 ms | 이득 없음 |

### 6.5 시스템 기법

| 아이디어 | 쉬운 설명 | 숫자 | 판정 |
|---|---|---|---|
| 전력·클럭 | 에너지를 줄이거나 순서를 바꿔 클럭 유지 | 상한: 2310 → 2332 MHz 유지, −0.94% = −0.105 ms. 정직한 에너지 절감은 곧 일 절감이라 다른 항목에서 이미 센다 | 소진 |
| TMA, cp.async.bulk, 복사 엔진 | 데이터 이동을 전용 장치로 | f2 TMA load +0.17~0.20, TMA c store +0.087 (측정). sm_120에는 multicast가 없음. 상한 약 0.1 | 이미 시도 |
| CPU가 소수 하나 또는 변환만 맡기 | 곱 전체 대신 일부분을 CPU로 | 소수 하나: PCIe 384 MB = 8.7 ms(링크 포화), 이득 0.07. 변환: 곱당 65 MB 전송 | 이득 없음 |

---

## 7. 우리 위치 (공개된 최고 기록과 비교)

버터플라이/클록/SM으로 맞춰 비교한다. 길이 2^16 NTT 하나 = 버터플라이 524,288개. A100은 SM 108개 × 1.41 GHz, 우리 GPU는 188개 × 2.31 GHz.

| 구현 | GPU | 처리량 (2^16 NTT/s) | bf/clk/SM | 출처 |
|---|---|---|---|---|
| 우리, 호출 전체 (변환·pointwise·CRT 포함) | RTX PRO 6000 | 4.25 M (11.2 ms에 47,616개) | 5.1 | 측정 |
| 우리, k_f2 버터플라이 핵심만 | RTX PRO 6000 | — | 12 | 측정 |
| HyperDrive (FP64 텐서 코어) | A100 | 932.6 K | 3.2 | ISCA 2026 Table VI |
| WarpDrive (INT8 텐서 + CUDA 코어) | A100 | 468 K | 1.6 | HPCA 2025 Table VII |
| Athena (64비트) | RTX 4090 | 813.5 K | — | ESORICS 2025 Table 4 |
| Neo | A100 | 95.3 K | 0.33 | ISCA 2025 Table 7 |
| TensorFHE | A100 | 48.3 K | 0.17 | WarpDrive Table VII |
| ICICLE v4.0 BabyBear 2^22 | RTX 5070 | — | 약 1.5 (메모리 bound) | pscamillo 2026 |
| GIMPS PRPLL M31+M61 (같은 GPU) | RTX PRO 6000 | 4.70e12 모듈러스-비트·점/s | — | NVIDIA 포럼 2026 (우리 8.35e12, 1.78배) |

- 공개된 텐서 코어 NTT의 이득(WarpDrive: 자기 버터플라이 대비 4~10%)은 A100에서, 메모리 대기에 묶인 버터플라이(약 1.6 bf/clk/SM)와 비교한 값이다. A100의 INT8:IMAD 비는 32로 우리(16)의 2배다. 발행에 묶인 32비트 Shoup 버터플라이를 텐서 코어가 이긴 사례는 없다.
- 남은 여지는 우리 안에 있다. 버터플라이 2.5e10개를 k_f2 속도로 하면 4.8 ms이고, 배치의 약 57%는 버터플라이가 아닌 일이나 대기다.

---

## 8. 출처

표시: [재확인] = 이 종합에서 2026-11-21에 원문을 다시 열어 수치를 확인함. 나머지는 4차 조사 담당자가 연 것이다(괄호 안은 연 방식).

### 텐서 코어·FHE
- Fan G., Zhang M., Zheng F., Fan S., Zhou T., Deng X., Tang W., Kong L., Song Y., Yan S., "WarpDrive: GPU-Based Fully Homomorphic Encryption Acceleration Leveraging Tensor and CUDA Cores", HPCA 2025. https://zhengfangyu.github.io/assets/papers/HPCA2025.pdf (전문)
- Fan X. 외, "TensorFHE: Achieving Practical Computation on Encrypted Data Using GPGPU", HPCA 2023. https://arxiv.org/pdf/2212.14191 (전문)
- Fan G., Chen Y., Chen L., Kong L., Niu C., Jiao D., Zhu Y., Yang G., Fan S., Deng X., Zheng F., Weng J., Li M., Chang Y., Yan S., Zhang M., "HyperDrive: Hierarchical Exploitation of Memory Efficiency for GPU-Based FHE Acceleration", ISCA 2026. https://zhengfangyu.github.io/assets/papers/ISCA2026-HyperDrive.pdf (전문)
- Tong J. 외, "Leveraging ASIC AI Chips for Homomorphic Encryption" (CROSS), HPCA 2026. https://arxiv.org/pdf/2501.07047 (전문, v4)
- Alexakis G., Schoinianakis D., Dimitrakopoulos G., "Low-Cost Multi-Precision Systolic Arrays for Accelerating FHE NTTs on AI ASICs", arXiv 2606.19866, 2026. https://arxiv.org/pdf/2606.19866 (전문)
- Sugizaki Y., Takahashi D., "Improved Implementation of Number Theoretic Transform on NVIDIA GPU with Tensor Cores", SCA/HPCAsia 2026. https://dl.acm.org/doi/10.1145/3773656.3773673 (전문은 Aside 브라우저로, 초록은 Semantic Scholar API로)
- Bian Y., Zheng F. 외, "F-STORM: Spinning NTT-Unfriendly Lattices on Tensor Cores via Negacyclic Tensorization", IEEE TIFS 2026. https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TIFS.2026.3750740 (초록만)
- Jiao D. 외, "Neo: Towards Efficient Fully Homomorphic Encryption Acceleration using Tensor Core", ISCA 2025. https://dl.acm.org/doi/10.1145/3695053.3731408 (전문, Aside)
- Sun Y. 외, "TensorFHE+: Fully Homomorphic Encryption Acceleration Based on Linear Algebra", IEEE TC 2026, DOI 10.1109/TC.2025.3629614 (초록만, Semantic Scholar 경유)
- Choi W., Yu H., Kim J., Ji H., Park J., Ahn J. H., "Theodosian: A Deep Dive into Memory-Hierarchy-Centric FHE Acceleration", ISPASS 2026, arXiv 2512.18345. https://arxiv.org/pdf/2512.18345 (전문)
- Daksha L. 외, "FHECore: Rethinking GPU Microarchitecture for Fully Homomorphic Encryption", arXiv 2602.22229, 2026. https://arxiv.org/pdf/2602.22229 (전문)
- Agulló-Domingo C., Vera-López Ó., Guzelhan S., Daksha L., El Jerari A., Shivdikar K., Agrawal R., Kaeli D., Joshi A., Abellán J. L., "FIDESlib: A Fully-Fledged Open-Source FHE Library for Efficient CKKS on GPUs", ISPASS 2025, arXiv 2507.04775. https://arxiv.org/pdf/2507.04775 (전문)
- Yang Y., Zhang K., Xu P., Lu Z., Wang W., Wang W., Liang K., "Athena: Accelerating KeySwitch and Bootstrapping for Fully Homomorphic Encryption on CUDA GPU", ESORICS 2025. https://repository.tudelft.nl/file/File_7215872e-08cb-4663-a82e-989aeddbeddc (전문)
- Wang Z., He H., Zhao L., Li P., Li Z., Meng D., Hou R., "Chameleon: An Efficient FHE Scheme Switching Acceleration on GPUs", arXiv 2410.05934, 2024. https://arxiv.org/pdf/2410.05934 (전문)
- Choi W., Kim J., Ahn J. H., "Cheddar: A Swift Fully Homomorphic Encryption Library Designed for GPU Architectures", ASPLOS 2026, arXiv 2407.13055v2. https://arxiv.org/pdf/2407.13055v2 (전문)
- Kim S., Jung W., Park J., Ahn J. H., "Accelerating Number Theoretic Transformations for Bootstrappable Homomorphic Encryption on GPUs", IISWC 2020. https://arxiv.org/pdf/2012.01968 (전문)
- Adhikary S., Lee W. K., Karmakar A., Lee Y., Hwang S. O., Achar R., "cuTraNTT: A Novel Transposed Number Theoretic Transform Targeting Low Latency Homomorphic Encryption for IoT Applications", IACR ePrint 2024/1729. https://eprint.iacr.org/2024/1729 (초록 페이지)
- Chen F., Dong J., Hu X., Dong Z., Dai W., "HI-CKKS: Is High-Throughput Neglected? Reimagining CKKS Efficiency with Parallelism", IACR ePrint 2024/1976. https://eprint.iacr.org/2024/1976 (초록 페이지)
- lightbulb128, troy-nova (src/fgk/ntt_cooperative.cu). https://github.com/lightbulb128/troy-nova (코드)

### ZK·GIMPS
- wfgarnett3 (G. Woltman 팀 글 인용), "PRPLL NTT now supports both CUDA and OpenCL", NVIDIA Developer Forums, 2026. https://forums.developer.nvidia.com/t/prpll-ntt-now-supports-both-cuda-and-opencl/367918
- Preda M., Woltman G. 외, gpuowl/PRPLL 소스 (src/FFTConfig.h, src/fftbpw.h, src/cl/carryinc.cl, src/cl/math.cl), 2026. https://github.com/gwoltman/gpuowl
- Matter Labs, zksync-airbender gpu_prover (native/field.cuh, ntt/ntt.cuh), 2025~2026. https://github.com/matter-labs/zksync-airbender
- Succinct Labs, SP1 sp1-gpu (kb31_t.cuh, ntt/nvidia.cuh), 2025~2026. https://github.com/succinctlabs/sp1
- pscamillo, "ICICLE NTT on consumer Blackwell (RTX 5070, sm_120)", 2026. https://github.com/pscamillo/icicle-blackwell-ntt ; ICICLE issue #1046 https://github.com/ingonyama-zk/icicle/issues/1046
- uulong950, "Qingming-g64-ntt-cuda: RTX4090-24G results for native Goldilocks/G64 STARK-LDE NTT", ethresear.ch, 2026. https://ethresear.ch/t/qingming-g64-ntt-cuda-rtx4090-24g-results-for-native-goldilocks-g64-stark-lde-ntt/25373
- Xia Y., Xu W., Wang T., "Infrastructure for Verifiable AI: Where Proof Costs Go and How Hardware Can Help", arXiv 2611.17042, 2026. https://arxiv.org/html/2611.17042

### 수학
- Gaudry P., Kruppa A., Zimmermann P., "A GMP-based implementation of Schönhage-Strassen's large integer multiplication algorithm", ISSAC 2007. https://members.loria.fr/PZimmermann/papers/fft.pdf
- Harvey D., van der Hoeven J., "Integer multiplication in time O(n log n)", Annals of Mathematics 2021. https://www.texmacs.org/joris/nlogn/nlogn.pdf
- Harvey D., van der Hoeven J., Lecerf G., "Faster polynomial multiplication over finite fields", 2014. https://arxiv.org/pdf/1407.3361
- Harvey D., van der Hoeven J., "Faster integer and polynomial multiplication using cyclotomic coefficient rings", 2017. https://arxiv.org/pdf/1712.03693
- Harvey D., van der Hoeven J., "Faster integer multiplication using short lattice vectors", ANTS XIII 2018. https://arxiv.org/pdf/1802.07932
- Harvey D., van der Hoeven J., "Faster integer multiplication using plain vanilla FFT primes", Math. Comp. 2019. https://arxiv.org/pdf/1611.07144
- Harvey D., "Faster truncated integer multiplication", 2017. https://arxiv.org/abs/1703.00640
- Haböck U., Levit D., Papini S., "Circle STARKs", IACR ePrint 2024/278. https://eprint.iacr.org/2024/278 (초록 페이지)
- Alves P. G. M. R., Ortiz J. N., Aranha D. F., "Faster Homomorphic Encryption over GPGPUs via hierarchical DGT", FC 2021 / ePrint 2020/861. https://eprint.iacr.org/2020/861
- Alves P. G. M. R., Ortiz J. N., Aranha D. F., "Performance of Hierarchical Transforms in Homomorphic Encryption: A case study on Logistic Regression inference", ePrint 2022/099. https://eprint.iacr.org/2022/099
- Hafiz S., Yildiz B., Simplicio M., Paiva T., Ogawa H., De Micheli G., Cominetti E., "Incompleteness in Number-Theoretic Transforms: New Tradeoffs and Faster Lattice-Based Cryptographic Applications", Euro S&P 2025 / ePrint 2025/768. https://eprint.iacr.org/2025/768 (초록)
- Oku, Kudo, "Explicit cost analysis of Toom-4 multiplication for incomplete NTT in lattice-based cryptography", ePrint 2026/971. https://eprint.iacr.org/2026/971 (초록)
- FLINT team (W. Hart), "fft" 모듈 문서. https://flintlib.org/doc/fft/index.html ; "fft_small" 모듈 문서. https://flintlib.org/doc/fft_small/index.html
- Covanov S., Thomé E., "Fast integer multiplication using generalized Fermat primes", Math. Comp. 2019. https://arxiv.org/pdf/1502.02800
- Bajard J.-C., Imbert L., "A Full RNS Implementation of RSA", IEEE Trans. Computers 2004. https://webusers.imj-prg.fr/~jean-claude.bajard/MesPublis/IEEEtc2004.pdf
- Bajard J.-C., Eynard J., Hasan M. A., Zucca V., "A Full RNS Variant of FV like Somewhat Homomorphic Encryption Schemes", SAC 2016 / ePrint 2016/510. https://eprint.iacr.org/2016/510 (초록)
- 계산 스크립트: research4-math/scripts/qfacts.py, costs.py; research4-zkgpu/primes_special.py (스크래치패드)

### CPU 병행·시스템
- Boemer F., Kim S., Seifu G., de Souza F. D. M., Gopal V., "Intel HEXL: Accelerating Homomorphic Encryption with Intel AVX512-IFMA52", WAHC 2021. https://arxiv.org/pdf/2103.16400 [재확인: Table 1, N=16384 정방향 IFMA 33.1 µs, Table 2 역방향 32.4 µs]
- van der Hoeven J., Lecerf G., "Implementing number theoretic transforms", 예비판 2024-12-16. https://www.texmacs.org/joris/ntt/ntt.pdf
- van der Hoeven J., Mezzarobba M., "Multi-limb integer matrix multiplication using AMX and AVX512-IFMA instructions", 예비판 2026-09-25. https://www.texmacs.org/joris/amx/amx-v2.pdf
- Intel, "Intel Xeon 6776P Processor specifications", 2025. https://www.intel.com/content/www/us/en/products/sku/243691/intel-xeon-6776p-processor-336m-cache-2-30-ghz/specifications.html
- Fu, Zhang, Franchetti, "Accelerating High-Precision NTTs using Intel AVX-512", PACT 2024. https://spiral.ece.cmu.edu/pub-spiral/pubfile/PACT_2024_AVX_371.pdf
- Shah J., Bikshandi G., Zhang Y., Thakkar V., Ramani P., Dao T., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision", 2024. https://arxiv.org/pdf/2407.08608 [재확인: HTML v2 https://arxiv.org/html/2407.08608v2 의 Table 2와 3.1절 ping-pong 570 → 620~640 TFLOPS]
- NVIDIA CCCL 문서, "setmaxnreg", 2026. https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/setmaxnreg.html [재확인: SM_120a, SM_120f 지원]
- NVIDIA CUTLASS 문서, "Blackwell SM120 GEMMs", 2025~2026. https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html
- NVIDIA, CUDA Programming Guide 4.7 "Green Contexts", 2026. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html [재확인: 런타임 API는 CUDA 13.1부터, CC 9.0 최소 8 SM·8의 배수, ignore-coscheduling 플래그로 2의 배수, 노드별 컨텍스트는 `cudaGraphAddNode` + `.ctx`]
- NVIDIA, CUDA Programming Guide 4.13 "Asynchronous Data Copies", 2026. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html
- NVIDIA, "RTX PRO 6000 Blackwell Server Edition datasheet", 2025. https://www.akamai.com/site/en/documents/corporate/nvidia-rtx-pro-6000-blackwell-server-edition-datasheet.pdf
- He H., "Strangely, Matrix Multiplications on GPUs Run Faster When Given Predictable Data!", 2024. https://www.thonking.ai/p/strangely-matrix-multiplications
- Yang, Adamek, Armour, "Part-time Power Measurements: nvidia-smi's Lack of Attention", arXiv 2312.02741v2, 2024. https://arxiv.org/pdf/2312.02741v2

### 우리 쪽 기록
- `docs/experiment_log.md` (G0, bench-ko1, diag-mode2, bench-clk1, G1/G2), `docs/ideas.md` (원저자 기록: r47cv, SM-µs 분해, 이미 해 본 것), `docs/research_gpu_ntt_2024_2026.md` 2절 (sm_120 파이프 처리율, cicuvc 노트), `docs/research_contest_and_github.md` 1절 (규칙, 서버 사양).
