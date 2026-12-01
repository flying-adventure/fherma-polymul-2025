# 대회 공개 자료와 GitHub 조사 (2026-11-20 기준)

대상: FHERMA "Build the Fastest GPU-Accelerated Polynomial Multiplication with NVIDIA cuPQC" (polynomial-multiplication-2025).
조사 방법: 대회 페이지의 Overview / Rules & harness / Leaderboard / Discussions(스레드 10개, 글 39개 전부)를 브라우저에서 원문으로 읽었고, 공개 실행 기록(run page) 11개, FHERMA 문서, GitHub(`gh` 검색·저장소 열람), 일반 웹 검색을 했다. 로그인·글쓰기·제출은 하지 않았다.

표기: **[확인]** 은 원문을 직접 읽은 것, **[추정]** 은 숫자나 정황으로 짐작한 것, **[미확인]** 은 2차 보고만 있고 원문을 직접 못 본 것이다. 시각은 모두 UTC.

## 요약

1. 가장 큰 발견은 알고리즘이 아니라 **GPU 예열 상태**다. 채점 서버에서는 호출 사이에 약 10초 동안 GPU가 쉬고, 쉰 뒤의 호출은 5~9% 느리다고 참가자(@ivan-i)가 공개했다(17.3 ms 대 18.2~18.9 ms). 그는 호출 사이에 가짜 배치를 돌리는 스레드로 18.24 ms → 17.34 ms를 얻었다. 우리 코드에는 이 장치가 없고, 1위와의 차이는 3%다. 다만 이 방식의 허용 여부는 **아직 공식 판정이 없다**.
2. 규칙상 `fherma_h2d` / `fherma_d2h`는 바이트 그대로의 복사만 허용되고, 커널 실행·연산·재배치는 금지다. `fherma_run`은 장치 작업을 모두 끝낸 뒤 돌아와야 한다. 위반 시 실격될 수 있고, 이 함수를 쓰는 구현은 소스 검토 대상이다.
3. 주최 측은 실행 간 편차를 "약 2~5%"라고 밝혔다. 선두권이 "사실상 같다"고 판단되면 보조 지점(N=32,768 단일 곱)으로 비교하거나 N=131,072 지점을 새로 넣을 수 있다고 했다. 우승 전에는 추가 시드 재측정과 위원회의 소스 검토가 있다.
4. 상위 10명의 코드는 공개된 것이 없다. 공개된 정보는 3위의 한 줄 설명("RNS NTT, tensor-core CRT")과 실행 기록의 전력·메모리 수치뿐이다.
5. GitHub에서 이 대회용 공개 저장소 7개를 찾았다. 모두 우리보다 느리다(가장 빠른 batched 구현이 약 35 ms). 우리 코드에 없는 수학적 아이디어는 하나, 자릿수 방향을 4차 근에서 평가해 점별 곱 16번을 4번으로 줄이는 방법이다.

## 1. 중요한 규칙과 공식 답변

### 1.1 규칙 본문 (Rules & harness 탭, [확인])

| 주제 | 원문 인용 | 우리에게 주는 의미 |
|---|---|---|
| 준비 단계 | "Any precomputation depending solely on these fixed parameters is permitted, including NTT roots and twiddle factors, Montgomery or Barrett constants, lookup tables, or GPU-resident constant data. Setup must not depend on the operands a and b or other per-run input data." | `fherma_init`에서 표·그래프·버퍼를 만드는 것은 허용 |
| 전송 함수 | "fherma_h2d may only copy the inputs a and b, byte for byte as the harness passes them, from host memory to the device, into buffers prepared in fherma_init." / "fherma_d2h may only copy the result that fherma_run left on the device, byte for byte, into the host output." | 복사 외에는 아무것도 못 함 |
| 전송 함수 금지 사항 | "Neither may launch a kernel, perform any arithmetic, or change the layout or representation of the data (no NTT, RNS, Montgomery or limb conversion, no repacking, no reordering). All of that belongs in fherma_run." | 입력을 바이트 평면으로 미리 재배치하는 것도 금지 |
| run 종료 조건 | "fherma_run must return only after all of its device work has finished (for example, after cudaStreamSynchronize or cudaDeviceSynchronize)." | 동기화 후 반환 필수 |
| 전송 시간 한도 | "fherma_h2d at most 0.45 s and fherma_d2h at most 0.25 s ... A case over either limit produces no result" | 우리 실행은 h2d 368 ms, d2h 70 ms로 통과. h2d는 한도까지 여유가 82 ms뿐 |
| 소스 검토 | "FHERMA may review the source of any implementation that uses these functions, and may invalidate its results or disqualify it." | 전송 함수를 쓰면 소스 검토 대상 |
| 측정 | "Each original point is measured on 20 seeds and the batched point on 3, drawn for that run rather than on a fixed set ... Warm-up cases are run before the clock starts and are never scored." | 시드는 실행마다 새로 뽑힘. 예열 케이스는 채점 제외 |
| 순위 지표 | "The ranking metric is the median wall-clock execution time of one complete timed operation — one call computing 128 products at the batched point" | 128개 전체 한 번 호출의 중앙값 |
| 재측정 | "FHERMA may rerun any submission at any time to validate correctness, performance, or reproducibility." | 언제든 다시 잴 수 있음 |
| 최종 순위표 | "submissions are re-tested in the background on more seeds and additional points, and a submission that fails is removed. The final leaderboard is frozen when the challenge closes." | 추가 시드에서 틀리면 삭제됨 |
| 특화 허용 | "Optimization or specialization for the publicly defined specification, benchmark point, or supported hardware is allowed." | 채점 지점·하드웨어 전용 최적화는 허용 |
| 매개변수 | "N, W, L and q are parameters, not constants: an implementation that refuses the values it was not written for produces no result at that point, and is placed accordingly." | 다른 지점이 추가되면 결과가 없는 것으로 처리 |
| 다중 계정 | 금지 목록: "using multiple accounts or identities to evade challenge rules or enforcement." | 규칙 회피 목적의 다중 계정 금지 |
| 다중 제출 | "A participant may submit multiple implementations and revisions during the challenge period." (Overview: "Each participant retains a single leaderboard row, determined by their best qualifying implementation.") | 구현 여러 개 가능, 순위표에는 한 줄 |
| 팀 | "The challenge is open to individuals and teams who are legally permitted to participate." | 팀 참가 가능. 코드 공유에 대한 별도 조항은 없음 |
| 저작권·라이선스 | "ownership and licensing of submitted implementations are governed by the FHERMA Terms & Conditions ... Participants must have the necessary rights to submit and execute all code, libraries, dependencies ... and must disclose third-party components and licenses where required." | 남의 코드를 넣으면 권리와 라이선스 고지가 필요 |
| 상금 | "$5,000 ... A leaderboard result does not by itself create an unconditional right to receive the prize ... The winning implementation may be rerun and reviewed before the award is confirmed." | 지급 전 재실행·검토·신원 확인(KYC) |
| 공개 여부 | Overview: "Private implementations may participate — publishing source code is not required unless stated elsewhere in the challenge rules." | 비공개 참가 가능 |
| 마감 | 페이지 머리말: "closes 29 Nov 2026 00:00" | 시간대 표기 없음 [미확인] |

규칙 변경 이력(같은 탭): 2026-09-28 N=65,536 지점 추가, 2026-11-11 batched 지점이 순위 결정, 2026-11-13 전송 함수 도입, 2026-11-15 전송 시간 한도 추가.

### 1.2 Discussions의 공식 답변 ([확인], 스레드 10개 전부 읽음)

| 날짜 | 답변자 | 원문 인용 | 의미 |
|---|---|---|---|
| 2026-09-24 | Gurgen Arakelov (FHERMA) | "Is cuPQC required? No. ... your own NTT and CRT in plain CUDA is a legitimate entry and is measured exactly the same way." | cuPQC 미사용 허용 |
| 2026-09-24 | 같음 | "What is fine in setup? Anything that depends only on N, W, L and q, and nothing on a and b: device buffers, twiddle and root tables, Montgomery or Barrett constants, streams, memory pools, and your own page-locked staging buffers." | 준비 단계 허용 범위 |
| 2026-09-24 | 같음 | "Between calls? Threads you started in setup that keep the device warm are fine. Starting the next call's work early is not ... Everything that touches a and b belongs inside the call." | 예열 스레드는 일반론으로 허용 |
| 2026-09-24 | 같음 | "(If by "allocator settings" you mean replacing the process-wide allocator ...: that is not something the rules speak to today. Feel free to ask before you build on it — we would rather the ranking did not turn on it" | 전역 할당자 교체는 미정. 먼저 물어보라고 함 |
| 2026-09-24 | Yarkin Doroz (NVIDIA) | "In the current version we do not take advantage of hardware specific optimizations. ... Current speed difference should be mostly coming from difference in clock + SM count + mem b/w." | cuPQC는 Blackwell 전용 최적화가 없음 |
| 2026-10-18 | Gurgen Arakelov | "We don't use a fixed percentage threshold or compare rounded values displayed on the leaderboard. ... Even the same implementation can show differences of approximately 2–5% between runs." | 동률 판단 기준은 고정 수치가 아님. 편차 2~5% |
| 2026-10-18 | 같음 | "If implementations remain effectively indistinguishable at the primary point after extended evaluation, we compare their results at the secondary point. If both points are no longer sufficient ... we may introduce a larger point at N = 131,072." | 동률이면 보조 지점, 그래도 안 되면 더 큰 지점 |
| 2026-10-18 | 같음 | "Final evaluation (at least 1,000 seeds): Before selecting a winner, the leading implementations undergo extended evaluation ... Committee verification: Finally, a member of the challenge committee independently reviews the implementation and verifies the results before the winner is confirmed." | 최종 평가와 소스 검토. batched 지점 도입 전의 설명이라 시드 수는 달라졌을 수 있음 |
| 2026-10-18 | 같음 | "The final ranking is based on the extended evaluation, not any single 20-seed run." | 한 번의 좋은 측정으로는 결정되지 않음 |
| 2026-10-18 | 같음 | "No need to include N = 131,072 in your coverage for now. If we decide to introduce this additional benchmark point, we will announce the full parameters in advance and give all participants enough time" | 새 지점은 사전 공지 |
| 2026-10-30 | Yarkin Doroz | "We've discussed this internally, but there are a few points we'd like to clarify before making a decision. Could you point us to the section of your code that implements the keep-warm thread?" | 예열 스레드의 구체적 형태는 판정 보류 |
| 2026-11-11 | Gurgen Arakelov | (서버 전원 상태를 고정하자는 제안에) "We'll take a closer look and see if we can incorporate it into the benchmark setup." | 서버 설정 변경 검토 중, 적용 여부 미정 |
| 2026-11-15 | Gurgen Arakelov | "Solutions that do not follow these rules may be excluded from the ranking, or their ranking time may be adjusted to include the time spent in fherma_h2d and fherma_d2h." | 전송 함수 위반 시 제외 또는 시간 합산 |
| 2026-11-17 | Gurgen Arakelov | "Some solutions moved part of the computation into these functions, which the rules don't allow. ... Every honest solution we've measured stays well within them." | 실제로 위반 사례가 있었고 한도로 막았음 |
| 2026-09-23, 10-29 | Gurgen Arakelov | "we never publish implementations without explicit confirmation." | 동의 없이 코드 공개 안 함 |

### 1.3 예열(keep-warm) 논쟁 — 판정이 나지 않은 상태 ([확인])

- 2026-10-23, Joshua Stapleton: 호출 사이에 작은 가짜 복사를 계속 보내는 스레드를 쓴다고 공개. "we measured the first transfer after an idle pause of 20 ms or more running at about 0.62× of the warm rate".
- 2026-11-10, Eda Straus: "A keep-warm thread between calls changed our per-call time by about 200 µs in the same process." 그리고 "whole-run GPU utilisation ranges from about 6 % to 100 % among entries with similar kernels." 서버에 `nvidia-smi -pm 1`, 클럭 고정, PCIe 절전 해제를 제안.
- 2026-11-20 07:22, Ivan I (@ivan-i): batched 지점에 대한 공개. "the same 128-product batch takes about 17.3 ms when the card has been running the same kind of work, about 18.2 ms after roughly 100 ms of load, and about 18.9 ms after 6 s of idle. A no-op kernel is not enough to reach the fast state; several real batches in a row are. The scored calls come after about 10 s of idle each". 그의 구현은 `fherma_init`에서 만든 스레드가 호출 사이에 0으로 채운 다항식 8쌍으로 자기 커널을 돌리고, `fherma_h2d` 첫 줄에서 멈춘다. "Its effect on our score is 18.24 ms -> 17.34 ms."
- 이 공개 글에 대한 공식 답변은 조사 시점까지 없다. 9월 24일의 "keep the device warm are fine"이 이 무거운 형태까지 포함하는지는 정해지지 않았다.

### 1.4 하네스 동작 (FHERMA 문서 "Data on a device", [확인])

- "A GPU call returns once its work is queued, so the loop waits for the device before it stops this clock and each transfer's ... on every primary CUDA context in use, whichever thread or stream queued the work". 하네스가 시계를 멈추기 전에 CUDA 컨텍스트 전체를 기다린다. 다른 스레드가 남겨 둔 GPU 작업도 그 호출 시간에 들어간다. 예열 스레드를 쓴다면 `fherma_h2d` 전에 완전히 끝내야 한다.
- "While the solution runs it samples nvidia-smi every 0.15 s". 기록 항목에 `gpu_sm_clock_mhz`, `gpu_power_w`가 있다. 실행 기록 화면의 전력·사용률 그래프가 이 값이다.
- `fherma_metrics`라는 선택 함수가 있다. 케이스마다 구현이 원하는 숫자를 이름과 함께 돌려주면 실행 기록에 실린다. 채점에는 들어가지 않는다.
- "Warm-up cases are not held to the limits." 예열 케이스는 전송 한도 적용 제외.

### 1.5 채점 서버 ([확인])

Intel Xeon 6776P(24코어 할당), 메모리 214 GB(실행당 200 GB), NVIDIA RTX PRO 6000 Blackwell Server Edition 97,887 MiB, 리눅스 6.11.0-1016-nvidia, 이미지 `fherma/cupqc@sha256:17b7ae72…`. 러너 페이지에 "ACTIVE INSTANCES 4 — identical machines of this type"라고 적혀 있다. 같은 종류의 기계 4대 중 하나에서 측정된다는 뜻이라 기계 간 차이가 편차의 한 원인일 수 있다 [추정].

## 2. 상위권 구현에 대해 공개된 것

코드를 공개한 상위 10위 참가자는 없다. 실행 기록에는 "SHARED RESULT · THE IMPLEMENTATION IS PRIVATE"라고 나온다. 아래 표는 순위표와 공개 실행 기록에서 읽은 수치다([확인], 2026-11-20 조회).

| 순위 | 참가자 | 시간 | 순위표 설명 | init | h2d / d2h | VRAM 최대 | 전력 최대 / 사용률 최대 |
|---|---|---|---|---|---|---|---|
| 1 | @alakazam | 11.8 ms | 없음 | 4.71 s | 376 / 160 ms | 33.31 GB | 307 W / 53% |
| 2 | 원저자 | 12.2 ms | CUDA | 6.76 s | 368 / 69.9 ms | 5.82 GB | 110 W / 54% |
| 3 | @gershon-bialer | 13.2 ms | CUDA (RNS NTT, tensor-core CRT), batched | 4.79 s | 108 / 154 ms | 5.93 GB | 130 W / 69% |
| 4 | @artemiy-altamare | 15.8 ms | 없음 | 17.9 s | 72.6 / 36.4 ms | 17.66 GB | 610 W / 100% |
| 5 | @eda-straus | 16.7 ms | 없음 | 1.64 s | 112 / 70 ms | 6.13 GB | 612 W / 100% |
| 6 | @ivan-i | 16.7 ms | 없음 | 2.68 s | 392 / 32.8 ms | 10.73 GB | 518 W / 99% |
| 7 | @mrtigger | 17.8 ms | CUDA | 3.84 s | 84.3 / 42.1 ms | 5.82 GB | 103 W / 100% |
| 8 | @haozhe-sun | 24.5 ms | CUDA | 1.35 min | 205 / 77.9 ms | 8.20 GB | 610 W / 100% |
| 9 | @user-6 | 27.8 ms | CUDA | 2.66 s | 65.7 / 32.7 ms | 5.83 GB | 108 W / 100% |
| 10 | @requant | 30.7 ms | 없음 | 2.48 s | 399 / 161 ms | 6.02 GB | 111 W / 57% |
| 11 | @orion-07 | 34.8 ms | 없음 | 1.52 s | 391 / 89.2 ms | 5.81 GB | 107 W / 100% |

순위표에는 제출 117건, 순위 30건이 있다. 2위 행의 수치(12.2 ms, VRAM 5.82 GB)는 우리 저장소 기록과 같다.

표에서 읽을 수 있는 것:

- 전력 최대값이 500~610 W인 항목(4, 5, 6, 8위)은 실행 내내 GPU를 돌리고 있다는 뜻이다. 0.15초 간격 표본으로는 12 ms짜리 계산 한 번이 잘 잡히지 않으므로, 높은 전력은 호출 사이에도 부하를 걸고 있음을 시사한다 [추정]. @ivan-i는 실제로 그렇게 한다고 스스로 밝혔다 [확인].
- 2위(우리) 기록은 110 W다. 예열 없이 차가운 상태에서 재고 있을 가능성이 높다 [추정].
- 1위는 307 W / 53%로 중간이다. VRAM 33.31 GB는 우리의 5.7배다. 128개 곱의 중간 데이터를 한꺼번에 장치에 올려 두거나 큰 표를 쓴다는 뜻일 수 있으나 근거는 이 숫자뿐이다 [추정]. 빌드 시간도 3.87분으로 우리(16초)보다 훨씬 길다.
- 1위 @alakazam이 직접 쓴 글은 2026-09-23~24의 두 건뿐이고 기법 언급은 없다. "The competition should focus on kernel performance, not on data movement optimization via harness workarounds."라고 썼다.
- 3위는 순위표 설명에서 RNS NTT와 텐서 코어 CRT를 쓴다고만 밝혔다. 우리와 같은 계열이다.

참가자가 공개한 측정·전략 관련 발언:

| 출처 | 내용 | 확실성 |
|---|---|---|
| Ivan Isaev, LinkedIn 2026-11-04 | 같은 GPU의 다른 서버에서 20 µs 빨라진 변경이 공식 서버에서는 150 µs 느렸다. "only official-runner numbers count"라는 결론 | [미확인] 브라우저 에이전트의 인용. 이 사람이 @ivan-i인지도 미확인 |
| 같은 사람, 2026-11-07 | 같은 바이너리를 두 번 쟀더니 1,148 µs와 1,115 µs. "With only 2–3 samples per version, any gap under ~35 µs means nothing." | [미확인] 단일 곱 지점 이야기 |
| 같은 사람, 2026-11-13 | 출력 버퍼 33개를 미리 만들어 뒀더니 34번째 호출부터 0.5 ms씩 느려짐. 호출 사이에 다시 채워 해결 | [미확인] |
| pokymono 저장소의 공식 서버 진단 실행 | 20 ms 쉰 뒤의 호출은 1.00 ms → 1.09~1.44 ms | [확인] 저장소의 결과 파일. 단일 곱, 전송 포함 |
| NVIDIA 개발자 포럼 2026-11-05 (aritomas3123) | "Diagnosing 4.6 ms CUDA RNS/NTT latency on RTX PRO 6000 Blackwell". 단일 곱 4.46 ms | [미확인] 에이전트 보고. 저장소는 직접 확인 |

과거 FHERMA 대회의 풀이 글은 FHE 회로 문제(ReLU, 행렬 곱 등)에 관한 것이라 이번 과제와는 관련이 없다.

## 3. 관련 저장소

두 예제 저장소(`fherma-ai/polynomial-mult-cupqc-example`, `fherma-ai/negacyclic-batched-python`)는 GitHub 포크가 0개다. 참가자들은 포크하지 않고 따로 저장소를 만들었다. 아래에서 "라이선스 없음"은 LICENSE 파일이 없다는 뜻이고, 이 경우 저작권자가 모든 권리를 갖는다. **읽고 배우는 것은 되지만 코드를 가져다 쓸 수는 없다.**

### 3.1 이 대회용 저장소

| 저장소 | 최종 푸시 | 라이선스 | 대상 | 방식 | 공개된 시간 | 순위표 대응 |
|---|---|---|---|---|---|---|
| [noname9006/polynomial-multiplication-negacyclic-batched](https://github.com/noname9006/polynomial-multiplication-negacyclic-batched) | 2026-11-20 | **없음** | batched | 31비트 소수 114개 RNS NTT, INT8 텐서 코어 변환과 CRT, 커널 4종(encode+정방향 하위, 상위+점별 곱+역방향 상위, 역방향 하위, CRT). 커밋 156개에 실험별 측정값 기록 | 34.5~38 ms (커밋 메시지) | @orion-07 34.8 ms와 수치가 맞음 [추정] |
| [blucca/fherma-bytecrt](https://github.com/blucca/fherma-bytecrt) | 2026-11-20 | Apache-2.0 | 단일 + batched | 소수 114개, cuPQC 단계형 NTT, 바이트 행렬 CRT("ByteCRT"), fp32 보정값 | batched 89.65 ms, 단일 1.674 ms / 0.522 ms | @bens-licka와 수치 일치 [추정] |
| [pokymono/fherma-polynomial-cuda](https://github.com/pokymono/fherma-polynomial-cuda) | 2026-11-11 | **없음** | 단일 | 31비트 소수, INT8 텐서 코어 변환과 CRT, 정수 고정소수점 몫, Shoup NTT, 전송과 계산을 겹치는 파이프라인. 후보 19개와 진단 37개의 공식 서버 결과 파일 | 1.071 ms / 0.375 ms | @pokymono [확인] |
| [ilyausmanov2015/fherma-polymul-baseline](https://github.com/ilyausmanov2015/fherma-polymul-baseline) | 2026-09-20 | **없음** | 단일 (N=32,768) | 계수를 217비트 자릿수 4개로 나누고 Y^4 = δ의 **근 4개에서 평가**, 소수 16개. 러시아어 실험 기록 | 362.9 µs | @ilya-usmanov 378 µs [추정] |
| [Akram275/fherma-polymult](https://github.com/Akram275/fherma-polymult) | 2026-10-14 | **없음** | 단일 | 소수 115개 RNS NTT, fp64 보정 CRT, HMM으로 호출자 메모리 직접 접근 | 자체 장비 702.9 µs (N=32,768) | 불명 |
| [aritomas3123-boop/fherma-gpu-polymul](https://github.com/aritomas3123-boop/fherma-gpu-polymul) | 2026-11-11 | **없음** | 단일 | RNS NTT, 중심화 CRT, 텐서 코어 변환 | 4.46 ms (포럼 글) | @ari [추정] |
| [engelstands-hue/engel-cuda-negacyclic-multiply](https://github.com/engelstands-hue/engel-cuda-negacyclic-multiply) | 2026-09-23 | **없음** | 단일 (N=32,768) | 62비트 소수 RNS NTT, Garner 복원 | 기록 없음 | @engelailabs 1.27 ms [추정] |

### 3.2 주최 측 저장소

| 저장소 | 최종 푸시 | 라이선스 | 내용 |
|---|---|---|---|
| [fherma-ai/polynomial-mult-cupqc-example](https://github.com/fherma-ai/polynomial-mult-cupqc-example) | 2026-09-13 | **없음** (LICENSE 파일 없음. blucca의 README는 Apache-2.0이라고 적었으나 미확인) | cuPQC BigInt로 짠 O(N²) 기준 구현. L40S에서 1.066 s |
| [fherma-ai/negacyclic-batched-python](https://github.com/fherma-ai/negacyclic-batched-python) | 2026-11-11 | **없음** | batched 명세의 파이썬 기준 구현 (1.95분) |
| fherma-ai/polymult_schoolbok, polymult_karatsuba | 2026-09-10 | MIT | CPU 파이썬 기준 구현 |
| Fherma-challenges/fherma2-polynomial-mult-schoolbook, -karatsuba | 2026-08-21 | 없음 | 같은 내용의 초기판 |
| [NVIDIA/cuPQC](https://github.com/NVIDIA/cuPQC) | 2026-09-03 | Apache-2.0 | 예제(bigint, ntt, staged ntt)와 문서. 라이브러리 본체는 이미지에 들어 있음 |
| fairmath/polycircuit, fairmath/fherma-challenges | 2025-07, 2026-02 | Apache-2.0 / 없음 | 과거 FHE 회로 대회 자료. 다항식 곱셈 관련 내용 없음 |

### 3.3 대회와 무관하지만 기법이 가까운 저장소

| 저장소 | 라이선스 | 내용 |
|---|---|---|
| Terminus-IMRC/tensor-core-ntt | GitHub 표시상 없음 (다른 문서는 Apache-2.0이라 적음, 미확인) | 텐서 코어로 NTT 자체를 계산. 64비트 전용 소수 |
| GoldenPotato137/TC-Mult-Code | GPL-3.0 (커널은 바이너리만) | 큰 정수 곱을 텐서 코어 GEMM으로 |
| TabNahida/TensorPi | GPL-3.0 | 바이트 합성곱을 `m16n8k32` u8 MMA로 |
| AllogeneSSRD/ECM-ELF | GPL-3.0 | Goldilocks 체 텐서 NTT 수식 정리 |

GPL-3.0 코드는 가져다 쓰면 우리 코드도 GPL로 공개해야 하므로 쓸 수 없다고 보면 된다.

### 3.4 순위표 아이디의 GitHub 계정

| 아이디 | 결과 |
|---|---|
| alakazam | 같은 이름의 계정이 있으나 2017년 이후 활동이 없고 무관해 보임 |
| gershon-bialer | 계정 없음. 이름으로 찾은 `gersh`는 Lean 증명 저장소만 있음 |
| ivan-i, mrtigger, requant | 계정은 있으나 공개 저장소가 없거나 무관 |
| artemiy-altamare, eda-straus, haozhe-sun | 해당 계정 없음 |
| 원저자 | 계정 없음. 우리 쪽 항목으로 보임 |

## 4. 우리 코드에 없는 아이디어

우리 방식(437비트 자릿수 4개, 30비트 소수 31개, INT8 텐서 코어 변환·CRT, 커널 4개, CUDA 그래프, L2 상주 평면)과 대조했다. 아래는 모두 **아이디어**만 적은 것이고 코드는 옮기지 않았다.

### 4.1 호출 사이 GPU 예열 스레드

- 출처: 대회 Discussions "Ranking procedure" 스레드. @ivan-i(2026-11-20), Eda Straus(2026-11-10), Joshua Stapleton(2026-10-23).
- 내용: `fherma_init`에서 만든 스레드가 채점 호출 사이의 대기 시간(약 10초)에 가짜 데이터로 실제 커널을 계속 돌려 GPU가 저전력 상태로 떨어지지 않게 한다. `fherma_h2d` 시작 시 멈추고 끝나기를 기다린다.
- 기대 효과: @ivan-i의 수치로 4.9%(18.24 → 17.34 ms). 우리와 1위의 차이는 3.0%(12.217 대 11.846 ms)다.
- 우리 상태: `solve.cu`에 호출 사이 예열이 없다. `fherma_run` 안의 예열 호출과 `fherma_init`의 예열만 있다. 실행 기록의 전력 최대값 110 W도 이와 맞는다.
- 확실성: 효과 수치는 다른 참가자가 같은 서버에서 잰 값이고 우리 커널에서 같은 비율이 나온다는 보장은 없다. "빈 커널로는 부족하고 실제 배치를 여러 번 돌려야 한다"는 것도 그의 관찰이다.
- 위험: (1) 공식 판정이 없다. 금지되면 빼야 하고, 주최 측이 서버 클럭을 고정하면 효과가 사라진다(그 경우 예열을 쓰던 경쟁자들의 시간도 같이 변한다). (2) 하네스가 시계를 멈추기 전에 모든 CUDA 컨텍스트를 기다리므로, 예열 작업이 남아 있으면 `fherma_run` 시간이 늘어난다. (3) 가짜 데이터가 L2 캐시의 상주 평면을 밀어낼 수 있다.
- 권장: 먼저 주최 측에 허용 여부를 묻거나, 공개 글처럼 방식을 밝히고 쓰는 것이 안전하다.

### 4.2 `fherma_metrics`로 공식 서버에서 내부 수치 받기

- 출처: FHERMA 문서 "Data on a device", noname9006 커밋 "Instrument per-stage GPU timings via fherma_metrics".
- 내용: 선택 함수 `fherma_metrics`가 케이스마다 이름 붙은 숫자를 돌려주면 실행 기록에 실린다. 채점과 무관하다.
- 쓸모: 커널별 시간, 호출 직전 쉬었던 시간 등을 공식 서버에서 직접 받을 수 있다. 실행 기록의 `gpu_sm_clock_mhz`와 함께 보면 4.1의 가설(쉰 뒤 느려짐)을 우리 코드로 확인할 수 있다.
- 확실성: 문서에 명시된 기능 [확인]. 우리 `solve.cu`와 `main.cpp`에는 이 이름이 없다. 계측 코드가 `fherma_run` 시간을 늘리지 않게 해야 한다.

### 4.3 자릿수 방향을 4차 근에서 평가 (점별 곱 16번 → 4번)

- 출처: ilyausmanov2015/fherma-polymul-baseline의 `research/QUARTIC_RNS_RU.md` (라이선스 없음, 아이디어만 참고).
- 내용: 우리는 자릿수 4개를 Y의 다항식으로 보고, 주파수 영역에서 4×4 = 16개의 곱과 cY 곱으로 Y^4 ≡ cY 합성곱을 계산한다. 대신 소수 p마다 r^4 ≡ cY (mod p)인 r을 잡고, 자릿수 다항식을 네 근 r, r·i, −r, −r·i (i² = −1)에서 평가해 두면 곱이 근별로 4번이면 된다. 곱한 뒤 4점 역변환으로 자릿수별 결과를 되찾는다. NTT 횟수(정방향 8, 역방향 4)는 그대로다.
- 조건: cY가 p에 대해 4제곱수여야 한다. 직접 계산해 보니 2^29~2^30 사이에서 p ≡ 1 (mod 2^17)인 소수 395개 중 93개가 조건을 만족한다. 큰 것부터 31개의 곱은 2^926.73이고, 실험 기록에 적힌 요구치 2^903.04를 넘는다. 소수 30개로는 2^896.97이라 부족하다. 즉 **소수 31개를 유지할 수 있다** [확인: 스크래치패드의 `quartic_check.py`로 계산].
- 기대 효과: 계수·소수당 점별 단계의 곱셈 명령이 대략 32개에서 24개 안팎으로 줄어든다(추정: 현재 64비트 곱 16 + cY Shoup 4회 + REDC 4회, 변경 후 정방향 4점 변환 2회 + 곱 4회 + 역변환과 자릿수별 r^-k 보정 4회). 정방향의 r^d 곱은 변환 표에 접어 넣을 수 있다. NTT 전체 곱셈까지 합치면 3~4% 수준이다.
- 확실성: 수학은 맞고 소수 공급도 확인했다. 그러나 원저자는 자기 환경(단일 곱, 전송이 지배)에서 "뚜렷한 이득이 없다"고 적었다. 우리 실험 기록의 교훈대로 명령 수 감소가 시간 감소로 이어진다는 보장은 없다. 또 가장 작은 소수가 0.85·2^30까지 내려가므로 지연 감축 경계(예: `4p < 2^32` 외에 `p`가 2^30에 가깝다는 가정)를 다시 확인해야 하고, 자릿수별 보정 곱이 3개 늘어 `k_i1`이나 `k_f2`의 레지스터 한도에 걸릴 수 있다.

### 4.4 CRT 보정 몫을 GEMM의 남는 열에서 계산

- 출처: pokymono 저장소 `diagnostics/tensor-quotient`, `candidates/pipelined-direct-crt/EXACTNESS.md` (라이선스 없음).
- 내용: 보정값 v = round(Σ y_i / p_i)를 부동소수점으로 따로 구하지 않고, CRT 행렬 곱의 빈 열 2개에 floor(2^64 / p_i)의 바이트를 넣어 같은 GEMM에서 정수로 얻는다.
- 우리와의 차이: 우리는 v를 앞 커널에서 구해 34번째 슬롯으로 넘긴다. 이 방식이면 v 평면(자릿수당 1개, 전체 136개 중 4개)의 쓰기·읽기가 없어지지만, v를 GEMM 뒤에 알게 되므로 v·F 보정을 뒷단에서 여러 limb 곱으로 따로 해야 한다.
- 확실성: 원저자의 공식 서버 측정은 1.004 → 1.002 ms로 0.2% 수준이다. 우리 구조에서 이득일지는 불확실하고, 우선순위는 낮다.

### 4.5 같은 서버에서 남들이 실패한 실험 (우리가 시간을 아낄 수 있는 것)

| 실험 | 결과 | 출처 |
|---|---|---|
| 스레드 블록 클러스터와 DSMEM으로 역 NTT와 CRT 융합 | 37.2~78 ms 대 기준 12.8 ms(해당 구간). 다른 구현에서는 0.6% 이득 | noname9006 커밋 TC26·TC27·R8, pokymono `cluster-inverse` |
| 상주(persistent) 커널과 L2 링 버퍼 | 34.9~55.8 ms로 손해 | noname9006 TC36 |
| 곱 단위로 나눠 두 스트림에 흘려 L2에 머물게 하기 | +2.1 ms 손해 | noname9006 TC17·TC25. 우리 구조와는 다르므로 참고만 |
| `cp.async` 이중 버퍼 | 손해 또는 오답 | noname9006 OC34, Akram275 HANDOVER |
| `ldmatrix`로 A 조각 적재 | 되돌림 | noname9006 OC23 |
| 표 기반 Shoup 회전인자 (Montgomery 대비) | +1.0 ms | noname9006 TC21 |
| 30비트 지연 감축 NTT 커널 | 커널 단독은 63.6 → 54.6 µs, 전체 호출은 이득 없음 | pokymono `research.json` |
| 호출마다 `cudaHostRegister` | 1.7 → 2.8 ms로 손해 | blucca C17 |
| cuPQC NTT 링크 | 장치 링크 600초 시간 초과, 링크 오류 | noname9006 `ntt_cupqc_notes.md`, pokymono |

모두 각 저장소 작성자의 기록이고 우리가 재현한 것은 아니다.

### 4.6 개발·측정 요령

- AWS `g7e.2xlarge`에 같은 GPU(RTX PRO 6000 Blackwell Server Edition)가 있다(pokymono `research.json`). 커널 프로파일링에는 쓸 수 있으나 호스트가 달라 공식 서버와 결과가 어긋난 사례가 있다(2장 표의 LinkedIn 글, 미확인).
- 주최 측이 밝힌 편차는 2~5%, 우리 3회 측정의 범위는 0.1% 이내다. 실행 간(기계 간) 편차와 실행 내 편차를 구분해서 봐야 한다. 같은 커밋을 다른 시간대에 다시 재서 기준선의 흔들림을 먼저 아는 것이 좋다.
- 1위와의 3% 차이는 주최 측이 말한 편차 범위 안이다. "사실상 같음"으로 판정되면 보조 지점으로 넘어가는데, batched 전용 구현에는 단일 곱 지점 결과가 없다(순위표에 1위와 2위 모두 "—"). 이 경우 어떻게 비교하는지는 공개된 답이 없다. 주최 측에 물어볼 가치가 있다.

## 5. 찾아봤지만 없었던 것

| 찾은 곳 | 결과 |
|---|---|
| 상위 10위 참가자의 공개 코드·풀이 글 | 없음. 모든 실행 기록이 비공개 구현 |
| 두 예제 저장소의 포크 | 0개 |
| GitHub 코드 검색: `fherma_run`, `fherma_init`, `fherma.toml`, `negacyclic-batched`, `polynomial-multiplication-2025`, `cupqc`+`negacyclic`, `cupqc`+`bigint`+`ntt`, `mma.sync`+`u8.u8`+NTT, `mma.sync`+negacyclic, tensor core+RNS+CRT, `1747`+`9699327` | 3.1의 저장소와 우리 저장소 외에는 관련 결과 없음 |
| GitHub 저장소 검색: fherma, cupqc, negacyclic cuda, polymul cuda rns, fherma gpu/cuda/ntt 등 19개 조합 | 3장에 적은 것이 전부 |
| GitHub gist | 검색 수단 제한으로 확인 못 함 [미확인] |
| FHERMA 블로그 (글 24개) | 대회 소개 글 2건(2026-08-31)뿐. 풀이·사후 분석 글 없음 |
| NVIDIA 블로그·포럼 | cuPQC 0.6 소개 글과 참가자 질문 글 1건. 상위권 기법 언급 없음 [미확인: 에이전트 보고] |
| X(@FairMath) | 대회 시작(2026-09-14)과 전송 함수 공지(2026-11-16)만 [미확인: 에이전트 보고] |
| Hacker News (hn.algolia.com) | FHERMA, cuPQC, "Fair Math" 검색 결과 0건 [미확인: 에이전트 보고] |
| Reddit (r/crypto, r/cryptography, r/CUDA, r/FHE) | 색인된 글 없음. 직접 검색은 403으로 막혀서 "없다"고 단정할 수는 없음 [미확인] |
| Zhihu, Medium, Substack, dev.to, FHE.org, Telegram | 관련 글 없음. Zhihu는 로그인 화면으로 넘어가 직접 검색 불가 [미확인] |
| fairmath.xyz 블로그 | 이 대회를 다룬 글 없음 [미확인] |
| @gershon-bialer, @mrtigger, @haozhe-sun의 공개 발언 | 없음. Discussions에도 글을 쓰지 않음 |
| Discord (Fair Math) | 초대 링크는 공개지만 내용은 가입해야 보여서 읽지 않음 |
| 유튜브 | Duality 웨비나(2026-09-17)에서 주최 측이 당시 최고 기록 "around 260" µs를 언급한 것 외에 없음 [미확인] |
| 논문 | 주최 측 공저 조사 논문 "Efficient Large-Integer Arithmetic for FHE" (ePrint 2026/1608)가 배경 자료로 있음. 참가자 풀이는 아님 [미확인] |
| 공유 코드·다중 계정에 대한 구체적 판정 사례 | 규칙 문구(1.1) 외에 공개된 사례 없음 |
| 마감 시각의 시간대 | 어디에도 적혀 있지 않음 |

## 부록: 확인하지 못했거나 조심할 점

- 웹 전반 검색은 브라우저 에이전트가 수행했다. LinkedIn·X·NVIDIA 포럼·유튜브 항목은 에이전트가 인용한 문장을 그대로 옮긴 것이고 원문을 직접 열어 보지 않았으므로 [미확인]으로 표시했다. 에이전트의 결론은 "선두 batched 구현의 알고리즘을 공개한 자료는 없다"였다.
- 브라우저 에이전트 세 개 중 순위표·프로필 담당 하나는 도중에 오류로 끝났다. 그 범위(순위표, 실행 기록, 구현 목록)는 브라우저에서 직접 읽어 채웠다. 참가자 프로필 페이지는 실행 기록에 링크가 없어 확인하지 못했다.
- 순위표 아이디와 GitHub 저장소의 대응은 대부분 시간 수치가 일치한다는 정황에 따른 [추정]이다.
- 1.2의 2026-10-18 답변(시드 20개 → 100개 → 1,000개 이상)은 batched 지점 도입 전의 설명이다. 지금 batched 지점의 첫 측정은 시드 3개이고, 최종 평가의 시드 수는 새로 공지된 것이 없다.
- 순위표와 실행 기록 수치는 2026-11-20 조회 시점의 값이다.

## 부록: 2026-11-22 확인 — 예열 공식 승인, 순위 결정 절차, 측정 서버 설정 제안

출처: 대회 Discussions의 "Ranking procedure: tie threshold, pre-award re-run and re-tests" 스레드(글 13개, https://www.fherma.io/kernels/polynomial-multiplication/discussions/6ad2305beb1f4723711fb71d). 2026-11-22 02:30 KST에 Aside로 원문을 다시 읽어 확인했다. 시각은 페이지에 들어 있는 UTC 값이다.

| 날짜 (UTC) | 글쓴이 | 내용 | 뜻 |
|---|---|---|---|
| 2026-11-10 13:24 | Eda Straus | 호출 사이에 GPU와 PCIe가 쉬는 상태로 떨어져 순위가 "호출 사이에 얼마나 일을 시키느냐"에 좌우된다. 측정 서버를 고정 고성능 상태로 두자고 제안(`nvidia-smi -pm 1`, `-lgc <max>,<max>`로 클럭 고정, PCIe 절전 끔). "This would make keep-warm threads unnecessary" | 예열이 필요 없게 만들자는 제안 |
| 2026-11-11 21:00 | Gurgen Arakelov (FHERMA) | "Eda, thanks for the suggestion! We'll take a closer look and see if we can incorporate it into the benchmark setup." | **주최 측이 서버 설정 변경을 검토 중.** 클럭이 고정되면 예열의 이득이 사라지고 커널 효율만 남는다 |
| 2026-11-20 07:22 | Ivan I | batched 지점의 예열을 공개 설명: `fherma_init`에서 만든 스레드가 호출 사이에 자기 버퍼의 0으로 채운 8쌍으로 파이프라인 커널을 돌린다. `fherma_d2h`가 끝난 뒤 시작하고 `fherma_h2d` 첫 문장에서 멈춰 기다린다. 효과 18.24 → 17.34 ms. 허용되지 않으면 빼겠다고 함 | 우리 예열과 같은 형태 |
| 2026-11-20 19:42 | Yarkin Doroz (NVIDIA, "Yarkin & FHERMA Team") | "Thanks for the detailed disclosure. We're OK with this approach, so you may proceed." | **예열 공식 승인** (10-30의 "코드를 보여 달라" 이후 보류 상태였던 것이 풀림) |

우리에게 뜻하는 것:

1. 우리 예열은 승인된 형태와 같다(자기 버퍼의 8곱 배치, `fherma_h2d` 시작에서 멈춤, `fherma_d2h` 뒤 재개). 다른 점은 GPU 온도를 NVML로 읽어 세기를 조절한다는 것 하나다. 이 점까지 확실히 하려면 Ivan처럼 알리면 된다(공개 글 또는 support 메일). 알릴지는 오스카의 결정이다.
2. 승인이 공개 글이라 2위(alakazam)도 예열을 쓸 수 있다는 것을 안다. 쓰면 10.6~10.8 ms로 추정된다(추정).
3. 주최 측이 클럭 고정을 받아들이면 예열의 이득(약 6%)이 모두에게 돌아가 사라진다. 그때는 커널 효율이 4% 앞선 쪽이 이긴다. 순위표의 0.124 ms 차이는 안전하지 않다.
4. 최종 순위는 순위표 숫자가 아니라 추가 평가로 정해진다(2026-10-18 답변: 최종 평가 1,000시드 이상, 차이를 가릴 수 없으면 보조 지점 비교, 위원회의 소스 검토). batched 지점이 생긴 뒤의 시드 수와 보조 지점은 공개된 답이 없다. 우리 구현은 batched 지점만 지원한다(alakazam과 친구도 같다. 4위 gershon-bialer는 단일 곱 지점 기록이 있다).

