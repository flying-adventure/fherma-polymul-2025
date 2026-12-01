# 6차 조사: 원문에서 코드와 검증 관문까지 (2026-11-22)

사용자 요청은 순위와 이미 아는 사실의 반복이 아니라, 경쟁자와의 차이를 출발점으로 실제 적용 가능한 연구·구현을 계속하는 것이다. 목표는 공식 정답 실행 10 ms 미만이며 아직 달성하지 못했다. 순위표 등록은 하지 않는다.

## 이번에 달라진 것

| 조사 대상 | 기존 상태와 새 근거 | 실제 조치 | 다음 판단 |
|---|---|---|---|
| CPU AMX 정수 행렬 장치 | 기존 MD에는 논문 제목만 있었고 CPU 엔진은 IFMA만 사용. 변환 프로필 19.8 core-ms | 219비트→10소수 변환을 AMX로 구현, 정확성·컴파일 검증. 후보 `cpu-amx-conv/d949030`, 비교 `bench-cpu-amx/c805ee1` | 같은 입력 IFMA/AMX 벽시계·GPU 정답 비교. 두 곱 10.5 ms 아래일 때 CPU_K=2 통합 |
| CPU 물리 코어·NUMA | affinity 24만 확인한 뒤 물리 12코어라고 단정한 기록이 있었음 | 해당 단정을 정정. AMX 진단에 실제 package/core ID, CPU NUMA 및 GPU PCI NUMA 추가 | 스레드 수만 줄인 실패를 반복하지 않고 실제 배치에 따른 affinity/first-touch 설계 |
| GPU 영역 분리와 그래프 | 4차 조사에서 CUDA12.8 그래프의 context 지정 가능 여부가 미확인 | CUDA12.8 공식 문서와 설치 헤더에서 `kern/ctx`, `cuCtxFromGreenCtx`, `cuGraphAddKernelNode` 확인. `work/tools/check_green12.cpp`를 실제 12.8 헤더로 컴파일 통과 | 작은 독립 그래프의 실행·동시성·진행 보장부터 진단. 실운영 그래프는 아직 바꾸지 않음 |
| GPU L1/shared 설정 | conv가 큰 shared 공간을 쓰고 뒤의 작은 커널과 설정이 다름. 오래된 co14 실패는 자원 조건도 잘못됨 | 공식 carveout 설명과 기존 감사표를 대조 | 호스트 hint만 바꿔 단독 SASS를 유지하는 중복 대조 설계. 추가 측정은 아직 없음 |

## 1. AMX 논문을 우리 계산에 적용한 부분

van der Hoeven·Mezzarobba, *Multi-limb integer matrix multiplication using AMX and AVX512-IFMA instructions*, **2026-10-09 예비판**의 §6.1–6.4, §7–8과 관련 표를 읽었다. 기존 MD의 9월 날짜보다 새 판이다. 바이트 행렬 곱의 앞뒤에 있는 포장·복원 비용이 중요하며, 큰 정사각 행렬의 가속률은 우리 작은 내부 차원의 변환에 그대로 적용할 수 없다. 상수 행렬을 왼쪽에 놓으면 후처리할 결과가 연속 벡터가 되는 원리를 가져왔다. [저자 PDF](https://www.texmacs.org/joris/amx/amx-v2.pdf)

우리 구현은 입력 16계수와 소수 둘을 한 묶음으로 삼는다. 219비트 자리의 원래 바이트를 마스크하고, `2^(8b-shift) mod p`를 바이트 7행으로 나눠 `(14×32)×(32×16)` unsigned 행렬 곱을 한다. 한 번 포장한 입력을 소수 10개가 공유한다. 결과를 64비트 정수로 합친 뒤 기존 IFMA 축약으로 `[0,4p)` 범위에 둔다. 논문 구현을 복사하지 않고 이 수식으로 별도 작성했다.

범위는 AMX 누적 `<2^21`, 복원 합 `<2^63`. 실험 브랜치의 `work/notes/amx-conv.md`에 수식·입력 경계·상수 표 크기와 반례 검사를 기록했다. 중요한 실패 가능성은 AMX 결과를 메모리에 내렸다가 읽는 비용과 7행 복원 명령이다. 이 비용이 IFMA 곱 절약보다 클 수 있으므로 예상 배율이나 예상 ms를 확정하지 않는다.

검증 결과:

- 독립 비트별 모듈러 계산과 153,600개 나머지 일치. 1,752개 모든 비트 위치, 0·전부1·무작위, 출력 범위, 훼손 상수 검출을 포함했다.
- Python 큰 정수 교과서식 곱과 N=16..1024의 70종 일치. 단일/비동기 호출을 교대했다.
- N=65536, 8곱, 12스레드 비동기 결과 115,343,360바이트가 기존 검증된 CPU 엔진 결과와 일치. 기존 단일·비동기 참고 파일이 서로 같은 것을 먼저 확인했다. 새 공식 오라클을 전체 크기로 다시 계산한 것은 아니다.
- 위 테스트는 ASan/UBSan을 켰다. native AMX는 이 맥에서 실행할 수 없으므로 모형 결과와 구별한다.
- 서버 환경 GCC13/CUDA12.8.1로 운영 후보와 비교판 모두 CMake 빌드·링크. GPU 5개 커널은 D1a와 동일한 기계어, 전부 stack/local 0. CPU에는 실제 unsigned AMX 명령이 들어간다.

Linux의 AMX는 CPU 명령 지원뿐 아니라 프로세스 사용 허가와 스레드별 첫 사용 준비가 필요하다. 구현은 CPUID와 XSTATE를 검사하고 허가 실패 시 IFMA로 돌아간다. 각 워커의 첫 사용은 초기화에서 끝낸다. [Linux XSTATE 문서](https://kernel.org/doc/html/v6.15/arch/x86/xstate.html), [Intel 명령·타일 설명](https://www.intel.cn/content/www/cn/zh/developer/articles/code-sample/advanced-matrix-extensions-intrinsics-functions.html)

비교판 `c805ee1517aec58bfc253a5082f32ca0e87e45f6`은 `bench-hyb-d1a` 뒤에 대기 중이다. 실제 입력 계산은 run 안에서만 수행한다. `A1 c0 g0`(AMX 실제 사용·CPU 서로 일치·GPU와 일치), 정상 두 시드 정답이 우선이다. 시간 note 단위는 us, 두 곱의 관문은 `max(a2,b2) < min(r2,s2) - max(abs(r2-s2),abs(a2-b2))`. CPU 두 곱으로 확대하려면 여기에 10,500 us 미만도 필요하다. 논문을 읽은 것만으로 새 조합이나 공식 채점을 추가하지 않는다.

## 2. GPU 원문에서 다시 연 경로

*GC-MoE on SM120*의 §4.2–4.3, §4.6–4.8, §5.1–5.4를 확인했다. 역할별 SM 분리, 실제 자원으로 상주 가능성을 검사하는 절차, 반복 그래프의 카운터 관리, 곱의 피연산자 방향을 바꾸어 주변 비용을 줄이는 설계를 다룬다. 대상은 CUDA13.2의 FP8/FP4 다중 GPU 추론이다. 정수 정확성이 필요한 우리 계산에 정밀도·수치 알고리즘이나 보고 가속률을 옮기지 않는다. [원문](https://arxiv.org/html/2611.16219v1)

이것을 계기로 기존 4차 조사에서 남긴 CUDA12.8 API 공백을 확인했다. **12.8에도** 라이브러리 커널용 그래프 노드의 `kern`과 `ctx`가 있고, `func`를 쓰면 `ctx`는 무시된다. green context를 일반 CUcontext로 변환하는 API도 있다. 설치된 12.8 헤더로 이 경로의 형식 검사를 통과했다. 이는 컴파일 가능성 확인이며 서버 실행 성공을 뜻하지 않는다. [12.8 그래프 노드 구조](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v2.html)

영역 분리만으로 동시 실행이나 진행이 보장되는 것은 아니다. NVIDIA는 하드웨어 연결 자원 등의 의존 때문에 그럴 수 있다고 명시한다. 실제 반환된 SM 수, 상주 블록 수, 생산자·소비자의 유한 대기와 별도 대조군이 필요하다. [12.8 Green Context 문서](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)

우리 쪽의 중요한 제약: conv는 **18 warp·동적 shared 96 KiB**다. SASS 요약의 정적 shared 1056바이트만 보거나 256스레드 커널로 가정하면 틀린 자원 계산이 된다. `docs/conv_wait_audit.md`의 SMSP별 레지스터와 전체 shared 조건을 사용해야 한다. 영역 분리의 질문은 conv 옆에 다른 커널을 억지로 넣는 것이 아니라, 이미 서로 다른 SM을 쓰는 단계가 전환 과정에서 불필요하게 기다리는지다. 분리로 유휴 SM을 회수하지 못하면 손해일 수도 있다.

또한 NVIDIA는 shared 공간이 작은 커널이 큰 carveout을 요청하면 이후 큰 커널과의 동시 실행에 도움이 될 수 있다고 설명한다. 드라이버는 기본적으로 자동 선택하며 hint를 무시할 수도 있다. 따라서 현재 직렬화가 발생한다고 단정하지 않는다. `cudaFuncSetCacheConfig`의 강제 설정과 `PreferredSharedMemoryCarveout`의 힌트도 구별한다. [CUDA12.8.1 Programming Guide §16.6.4](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#shared-memory-7-x)

후속 설계: D1a 기준의 별도 namespace 네 벌에 기본/작은 커널만 MaxShared/전체 MaxShared/기본을 넣는다. 전부 독립 CUDA 파일로 단독 SASS를 보존해야 한다. 두 상태에 같은 커널 함수를 공유하면 초기화 시 설정이 서로 덮이므로 잘못된 비교가 된다. 설정 변경의 출력 차이 0과 중복 대조보다 큰 차이가 있어야 채점 후보가 된다. 아직 코드·서버 실험은 만들지 않았다.

## 3. CPU와 GPU 사이: 무엇을 나눌 것인가

경쟁자의 전송 개선과 계산 개선을 한 원인으로 묶을 근거는 없다. 이미 우리에 있는 pinned staging·병렬 복사를 다시 연구 성과로 세지 않는다. 현재 새 실험은 CPU가 완성된 곱 전체를 맡도록 유지한다. GPU 중간 잔여를 CPU로 가져와 되돌리는 방식은 PCIe 왕복과 동기화가 추가된다. 기존 측정·바이트 계산을 넘어설 구체적인 배치가 없으면 재실험하지 않는다.

AMX는 CPU 전체 곱의 내부 변환 비용을 줄여 GPU에서 떼어 낼 곱 수를 늘리는 경로다. 현재 CPU_K=1과 GPU D1a 조합도 별도 검증 대기 중이므로 AMX와 CPU_K=2를 동시에 섞어 원인을 흐리지 않는다. CPU 등록은 주최 측 허락을 받기 전에는 안 하며, 허락과 별개로 사용자가 금지한 순위표 등록은 계속 금지다.

실제 코어·NUMA는 결과가 나온 뒤 판단한다. `cpu.max=max`, affinity 24, 스레드 12→23의 성능 변화만으로 물리 코어 수나 병목을 확정할 수 없다. Intel의 클라우드 NUMA 설명도 호스트 구조와 인스턴스 노출 구조를 구별한다. [Intel NUMA 자료](https://intel.github.io/optimization-zone/hardware/NUMA/cloud_instances/)

## 4. 원문 확인 범위와 남은 공백

- 위 AMX·GC-MoE 절과 NVIDIA·Linux·Intel 공식 문서는 본문을 확인했다. 원문 전부를 읽었다거나 적용 효과를 검증했다고 쓰지 않는다.
- *Dissecting SM120* 공개 자료는 저자 검토 없는 AI 생성이라고 자체 명시한다. 수치를 하드웨어 사실로 인용하지 않고 별도 실제 코드 검증의 단서로만 남긴다.
- IACR 2026/2469 Blackwell Pollard-rho는 현재 메타데이터·초록만 확인했다. carryless GF(2) 산술을 우리 정수 소수체에 그대로 적용할 수 없다. PDF 원문을 읽었다고 기록하지 않는다.
- 기존 문서의 “0.15 ms 넘는 새 방법은 하나뿐”, “수학 쪽은 막힘”은 당시 비용 모형의 결론이지 가능한 모든 방법의 불가능 증명이 아니다. 새 논문·자원·정확성 근거로 후보가 생기면 다시 검토한다.

준비 원자료: `docs/data/amx_preparation_20261122.json`. 다음에는 좁은 CRT 상수의 burst 결과를 반영하고, GPU 영역 분리의 실행 가능성·carveout 비교를 구체화한다. 준비된 AMX 측정이 실패하면 변환 비용의 세부 원인부터 좁힌다.

## 16:39 후속 구현

GPU carveout 비교와 Green Context 실행 진단을 `bench-carveout/c2178a4`로 제작해 대기열에 넣었다. 위 표와 본문의 “아직 미제작”은 이 상태로 대체한다. 독립 CUDA 함수 여섯 벌의 계산 커널 30개가 D1a와 같은 기계어임을 확인했다. Green 진단은 속도 비교 뒤에만 실행하며 primary/분리 context를 교대로 띄워 실제 SM 집합과 모든 블록의 공통 생존 구간을 기록한다. 각 블록은 200 us에 종료하므로 무한 대기를 이용하지 않는다. 원자료는 `docs/data/carveout_preparation_20261122.json`이며 GPU 실행·속도는 아직 미검증이다.

## 16:58 후속 연구·구현

좁은 CRT 표2가 동일 실행에서 D1a 대비 68~75 us 개선했다(중복 흔들림7 us, 모든 출력 일치). 표0/1은 느려 버리고 표2만 운영 6시드로 진행했다. `docs/data/narrowv_burst_20261122.json`.

HyperDrive §IV-C/D의 본문·알고리즘 2/3을 다시 확인했다. 행 배치와 연산 간 차원이 융합 자원을 늘리는 문제, 중간 결과를 shared에 남기는 방식, 합쳐진 레지스터 수를 함께 보았다. 여기서 보고한 FP64 행렬 NTT나 성능 배율은 우리 SM120 INT8 CRT에 적용하지 않는다. [저자 PDF](https://zhengfangyu.github.io/assets/papers/ISCA2026-HyperDrive.pdf)

실제 미러 행 배치를 분석하니 기존 f2 안에서 역변환 두 단계를 끝낼 수 있었다. 남은 문제를 64점씩 나눠 CRT까지 합친 시제품은 127레지스터·47,616 B dynamic shared로 컴파일됐다. 기존의 가로 512 분할과 다르다. 독립 단계·주소·CRT 연결 모형을 통과했지만, 새 입력 gather의 sector 요청이 유효 바이트의 8배여서 속도 실패 가능성이 크다. 이것을 실제 DRAM 트래픽 배수로 해석하지 않는다. 정답 시험 한 건만 준비·추가했으며 측정 전 이득을 주장하지 않는다. 설계·관문·실제 커밋은 `docs/inverse64_fusion.md`에 있다.

## 17:19 CPU 8자리 변환 후속 연구

**17:19 KST CPU 연구·제작:** 8자리 접힌 합성곱의 64개 중심 곱을 8점 NTT의 8개 중심 곱으로 바꾸는 `cpu-digit-ntt / 9bdfd20c1dc82853533563b08b8d03abc9eebb8d`를 제작·mine에 저장했다. `theta^8=32*9699327`인 50비트 소수10개를 새로 고르고 입력 배율은 변환 상수, 역배율은 기존 CRT 상수에 접었다. 기존 GPU 4자리 DFT 실패와 같은 수학 계열이지만 CPU 8자리의 비용을 별도로 계산했다. Brent·Zimmermann 원문 §2.3.1–2.3.2의 인쇄면50–54쪽을 확인하고 실제 코드를 작성했다.

새 소수의 CRT 용량은 필요 범위보다14.45비트 여유다. 입력153,600나머지·전1,752basis bit, 점별266,240나머지, 독립 작은곱70종, 전체N65536의8곱(115,343,360 B)이 검증을 통과했다. ASan/UBSan 사용, 전체크기는 기존 검증 CPU 출력과 대조했으며 새 공식 오라클 재실행은 아니다. native IFMA 컴파일·전체 CMake native+PTX 링크 통과. GPU5커널은 hybrid-D1a와 같은 기계어, conv96 및 전커널stack/local0.

속도는 미확인이다. N4096의 전체 IFMA−5.5%지만 정수ALU+16.6%, set1제외 전체 벡터연산+5.1%다. 점별 함수의 실제 IFMA는181→93이고 정적ZMM stack피연산자는14→3이다. **명령 수를 속도 이득으로 환산하지 않고 서버 큐에 추가하지 않았다.** 기존 AMX 결과를 먼저 본 뒤 입력 변환과의 결합·독립 비교를 결정한다. GPU 검증 기준은 표2 6/6,11.004364 ms를 유지한다. 설명은 브랜치 `work/notes/digit-ntt.md`, 원자료 `docs/data/cpu_digit_ntt_preparation_20261122.json`. 등록 없음,10 ms 목표 미달성.

[Brent·Zimmermann 원문](https://members.loria.fr/PZimmermann/mca/mca-cup-0.5.9.pdf)의 유한체 변환·정규화·8점 나비를 검토했다. 우리 적용은 `A_k→theta^k A_k`, `B_k→theta^k B_k`, 무정규화 역변환 뒤 `1/(8theta^k)`이며 그 역배율을 CRT의 기존 N^-1·M_i^-1 곱에 합친다. 종전 CPU 엔진의 자리 복원 경계는 이 배율을 제거한 뒤에 그대로 성립한다. 이 자료는 속도 보장이 아니며 새 구현의 성능은 별도 관문을 거쳐야 한다.
