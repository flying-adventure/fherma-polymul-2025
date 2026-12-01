# 문헌 조사: 넓은 모듈러스(~1747-bit) negacyclic 다항식 곱셈의 GPU 가속 (B=128, N=2^16)

> 2026-11-23 정리: 이 문서는 초기 조사 기록이다. 아래의 순위·예상 효과·기각 판단은 당시 비교 대상과 구현에 한정한다. 현재 적용 여부는 [원문 검토 목록](gpu_literature_catalog_20261123.md), [알고리즘별 실제 검증 범위](algorithm_coverage_20261122.md), [실행 계획](optimization_plan_20261123.md)을 우선한다. 특정 FP64 구현의 불리함을 정확한 저정밀 분해 전체의 불가능으로 확대하지 않는다.

목표: FHERMA `negacyclic-batched@1.0.0`, 측정점 `b128-n65536-w1747`. 계산할 것은 c_j = a_j·b_j mod (X^N+1, q), N=65536, q는 1747-bit 소수(q ≡ 1 mod 2N), 계수당 L=55개의 u32 limb, 메모리 배치 B×N×L이다. 대상 GPU는 RTX PRO 6000 Blackwell Server Edition(sm_120, 188 SM)이며, 이 초기 조사 당시 1위 기록은 22.4 ms("RNS NTT, tensor-core CRT")였다.

표기 규칙
- 수치는 원문에서 직접 확인한 값만 적었다. 원문 값으로부터 내가 유도한 추정치는 **[INFERENCE]**로 표시했다.
- "적용성" 항목은 우리 문제(B=128, N=2^16, W=1747, sm_120)에 대한 판단이다.
- 대상 GPU의 핵심 수치는 §4에 정리했다. INT8 TC ≈ 935 TOPS dense(@2.43 GHz), IMAD 64/clk/SM ≈ 29.2 T instr/s, FP64는 FP32의 1/64, DRAM 1597 GB/s, L2 128 MB, smem 99 KiB/CTA.

---

## 1. GPU NTT와 FHE 라이브러리

### 1.1 Accelerating Number Theoretic Transformations for Bootstrappable HE on GPUs (Kim, Jung, Park, Ahn)
- **출처**: IISWC 2020 — https://arxiv.org/abs/2012.01968
- **핵심 아이디어**: 큰 HE 파라미터에서 GPU NTT는 DRAM 대역폭에 묶인다는 점을 분석했다. 이를 해결하려고 twiddle을 `W^k = W^{lo}·W^{hi}`로 실행 중에 생성하는 on-the-fly twiddling(OT)을 제안했다. 커널 구조는 계층형 2-kernel NTT다.
- **수치**: baseline radix-2 대비 4.2× 가속. 이 OT를 Cheddar는 EOT로, 100x는 기반 NTT로 이어받았다.
- **적용성**: 높음. N=2^16을 256×256 4-step으로 나누면 단계 사이의 twiddle(65536개/소수)이 메모리 부담이 되는데, OT/EOT로 이를 없앨 수 있다.

### 1.2 Over 100x Faster Bootstrapping in FHE through Memory-centric Optimization with GPUs (Jung et al.)
- **출처**: TCHES 2021(4) — https://eprint.iacr.org/2021/508 (PDF: https://d-nb.info/1246458438/34)
- **핵심 아이디어**: 64-bit(double-word) RNS 소수를 쓴다. NTT는 [KJPA20]의 계층형 구현으로, 스레드당 8개 원소를 레지스터에 두고 radix-256/512 커널 2개를 순차 실행한다. 이 경우 N-point NTT의 전역 메모리 접근은 2N회다. ModMul은 Barrett(곱셈 4회) 대신 Shoup(곱셈 3회)을 택했다. 커널 융합을 집중적으로 썼고, ModUp/ModDown의 상수 곱을 NTT에 흡수했다.
- **수치**: V100 기준 부트스트래핑이 CPU 대비 100× 이상 빠르다. 모든 주요 커널이 DRAM-bound라는 roofline 분석을 제시했다.
- **적용성**: 2-kernel NTT, Shoup twiddle, 상수 융합은 그대로 쓸 수 있다. 64-bit 워드는 sm_120에서 불리하다(§5.2).

### 1.3 TensorFHE: Achieving Practical Computation on Encrypted Data Using GPGPU (Fan et al.)
- **출처**: HPCA 2023 — https://arxiv.org/abs/2212.14191
- **핵심 아이디어**: NTT를 행렬 곱 2개와 원소별 곱 하나(W1 GEMM → Hadamard(W2) → W3 GEMM)로 바꾼다. u32 원소를 u8 4조각으로 나누어 **INT8 GEMM 16개**로 계산하고, CUDA 코어에서 조각을 합친 뒤 mod를 취한다. 여러 연산을 한데 묶는 operation-level batching을 쓰고, 데이터 배치는 (B,L,N)이다.
- **수치**: A100에서 NTT 913 KOPS, HMULT 88 KOPS. 당시 GPU SOTA 대비 2.61×.
- **적용성**: 낮다. WarpDrive 표 VII에서 N=2^16(SET-E) 처리량은 48.3 KOPS로, WarpDrive의 1/9.7 수준이다. sm_120에서는 INT8:IMAD 비율이 A100의 절반이라(§4.3) 더 불리하다.

### 1.4 TensorFHE+: FHE Acceleration Based on Linear Algebra
- **출처**: IEEE Trans. Computers 75(2), 2026 — https://www.computer.org/csdl/journal/tc/2026/02/11230299/2boU7WU428E
- **핵심 아이디어**: CKKS 커널을 벡터/행렬 연산으로 분해하고, 모듈러 산술을 벡터화하며, 데이터 배치를 최적화해 TC NTT를 개선했다.
- **수치**: 초록은 A100에서 TensorFHE 대비 평균1.44×·ResNet-20 최대1.69×라고 보고한다. 그러나 확보한 원문의 p.623/Table XII에서 동일 A100의 ResNet-20은94.9→70.8초로 약1.34×이고, LR은14.1→8.3초로 약1.70×다. dnum=3의 ResNet-20은62.1초다. 초록과 표의 불일치를 해소하지 못했으므로 ‘ResNet-20 1.69배’를 검증된 비교값으로 사용하지 않는다. [확인한 원문](https://doi.org/10.1109/TC.2025.3629614)
- **적용성**: 낮다. 설계는 여전히 A100의 INT8 TC를 전제로 한다.

### 1.5 WarpDrive: GPU-Based FHE Acceleration Leveraging Tensor and CUDA Cores (Fan et al.)
- **출처**: HPCA 2025 — https://zhengfangyu.github.io/assets/papers/HPCA2025.pdf
- **핵심 아이디어**
  - TC NTT를 kernel 수준이 아니라 warp 수준에서 배정하고, split/GEMM/merge를 한 커널 안에서 smem과 레지스터로 연결한다.
  - N=2^16에는 2단계 분해(최내곽 radix-16)를 써서, twiddle 행렬을 smem에 넣고 곱셈량을 1/8로 줄인다.
  - CUDA 코어와 TC를 같은 SM에서 동시에 쓴다(WD-FUSE).
  - NTT에는 Montgomery를 쓰는데 Barrett보다 약 10% 빠르다. 그 밖의 연산은 Barrett이다. 4-term Karatsuba는 곱셈을 16→9로 줄이지만 이득이 없어 채택하지 않았다.
- **수치**: A100에서 NTT 1218 KOPS, HMULT 305 KOPS. N=2^16, l=34(SET-E)에서 NTT 468 KOPS, TensorFHE의 48.3 대비 9.7×. TC 단독은 CUDA 단독보다 12–28% 빠르고, 동시 사용(FUSE)은 여기에 4–7%를 더한다.
- **적용성**: 중간. 핵심 교훈은 "TC와 IMAD를 동시에 돌리면 이득"이라는 점이다. A100의 468 KOPS는 소수 limb 하나짜리 2^16 NTT 기준으로 해석된다 [INFERENCE: 34-limb 다항식 기준이면 DRAM 대역폭을 초과하므로]. 우리는 43,776개 NTT(§5)가 필요하다.

### 1.6 Neo: Towards Efficient FHE Acceleration using Tensor Core (Hou, Wang et al.)
- **출처**: ISCA 2025 — https://dl.acm.org/doi/10.1145/3695053.3731408
- **핵심 아이디어**: BConv와 inner product 같은 스칼라·원소별 연산을 GEMM으로 재구성하고, 데이터를 재배치해 재사용률을 높였다. INT8 대신 **TC의 FP64 경로**(53-bit 가수)를 써서 큰 정수의 조각 수를 줄였다. KLSS key-switching을 사용한다.
- **수치**: A100에서 TensorFHE 대비 3.28×. 개별 연산자는 최대 3.7×. FP64 경로로 1.65× 처리량.
- **적용성**: BConv/CRT의 행렬 표현은 참고할 수 있지만 해당 FP64 Tensor Core 경로를 이 SM120 작업에 직접 이식하지 않는다. 일반 FP64 처리량과 Tensor Core 명령 지원은 다른 조건이다. ‘FP64 TC가 최소한의 수량만 탑재됐다’는 초기 서술은 삭제한다. 현재 도구·아키텍처의 적용 경계는 [원문 검토 목록의 공식 명세](gpu_literature_catalog_20261123.md#공식-명세--논문-수에-넣지-않음)를 따른다.

### 1.7 Cheddar: A Swift FHE Library Designed for GPU Architectures (Choi, Kim et al.)
- **출처**: ASPLOS 2026 — https://arxiv.org/abs/2407.13055
- **핵심 아이디어**
  - "25-30 prime system"으로 **32-bit RNS**를 체계적으로 구성한다.
  - signed Montgomery reduction(SMR)을 쓴다. `mullo32`+`mulhi32`+sub로, Barrett과 일반 Montgomery보다 명령 수가 적다.
  - NTT는 radix-2 CT를 소수의 phase로 나누고, 한 phase의 모든 stage twiddle을 실행 중에 생성하는 EOT를 쓴다.
  - BConv는 블록 행렬곱에 lazy reduction을 적용한다(곱 8개까지 int64에 누적).
  - Montgomery 변환 상수, N^{-1}, BConv 상수를 인접 INTT/BConv 커널에 접어 넣어 변환 비용을 0으로 만든다.
- **수치**
  - RTX 4090, N=2^16에서 HMult 222 µs, HRot 191 µs(24 limbs, α=12). 같은 조건의 Phantom은 380/336 µs, HEonGPU는 825/740 µs.
  - 32-bit 정수 피크(백서 기준): RTX 5090 104.8 TOPS, H100 25.6 TOPS. 이 차이로 RTX 5090 ResNet 추론이 0.72 s로, H100보다 빠르다.
  - RTX 5090 부트스트래핑 22.1 ms.
- **적용성**: **매우 높다**. 32-bit 소수, SMR/Shoup, EOT, 상수 접기는 우리 NTT와 pointwise 단계의 표준 레시피다.

### 1.8 Theodosian: A Deep Dive into Memory-Hierarchy-Centric FHE Acceleration (Choi, Yu, Kim et al.)
- **출처**: arXiv 2512.18345 (ISPASS 2026) — https://arxiv.org/abs/2512.18345
- **핵심 아이디어**
  - RTX 5090에서 Cheddar의 NTT와 BConv는 DRAM이 아니라 **L2(SM→L2 쓰기 NoC)에 묶인다**.
  - limb 하나가 256 KB인데 smem은 블록당 100 KB이므로, N=2^16 NTT는 커널 2개(NTT1/NTT2)로 나눌 수밖에 없다.
  - 행 단위 병렬(NTT)과 열 단위 병렬(BConv)은 융합하기 어렵다.
  - BConv 상수표를 `Σ_j T[i][j]·Q_j < 2^64`가 되도록 고르면 중간 reduction이 필요 없다.
- **수치**: RTX 5090의 L2는 98 MB이고, L2 대역폭은 DRAM의 2.1–4.0×(약 6 TB/s 대 1.8 TB/s)에 그친다. BConv 1.50×, 부트스트래핑 22.1 → 15.2 → 12.8 ms.
- **적용성**: **매우 높다**. RNS 중간 상태를 L2에 상주시키는 설계(§5.4)의 근거이자, 동시에 L2 대역폭 상한(~23 GB 트래픽)의 근거다.

### 1.9 Phantom: A CUDA-Accelerated Word-Wise HE Library (Yang et al.)
- **출처**: IEEE TDSC 2024 — https://eprint.iacr.org/2023/049 / https://github.com/encryptorion-lab/phantom-fhe
- **핵심 아이디어**: BGV/BFV/CKKS를 64-bit RNS로 구현했다. hybrid key-switching을 개선했고, 여러 커널 융합 전략을 썼으며, 사전계산과 RNS 기저를 관리한다.
- **수치**: RTX 4090, 12 limbs/α=6에서 HMult 380 µs, Rescale 68 µs(Cheddar 표 7). 64-bit 환경의 강한 baseline이다.
- **적용성**: 중간. 64-bit 레퍼런스 구현으로 정확성 비교에 쓸 수 있다.

### 1.10 HEonGPU: a GPU-based FHE Library 1.0 (Özcan, Savaş)
- **출처**: eprint 2024/1543 — https://eprint.iacr.org/2024/1543 / https://github.com/Alisah-Ozcan/HEonGPU
- **핵심 아이디어**: multi-stream 구조로 여러 연산을 동시 실행하고 host↔device 전송을 숨긴다. 64-bit RNS와 Barrett을 쓴다.
- **수치**: RTX 4090에서 HMult 825 µs(12 limbs, Cheddar 표 7).
- **적용성**: 낮다. 다만 B=128 독립 곱을 stream으로 겹쳐 실행한다는 발상은 참고할 만하다.

### 1.11 Two Algorithms for Fast GPU Implementation of NTT / GPU-NTT (Özcan, Savaş)
- **출처**: eprint 2023/1410 — https://eprint.iacr.org/2023/1410 / https://github.com/Alisah-Ozcan/GPU-NTT
- **핵심 아이디어**: merge NTT와 4-step NTT를 비교했다. 커널 수, 블록 크기, 블록 모양에 따른 성능 레시피를 2^12–2^28 전 범위에 대해 제시한다. 32-bit와 64-bit 모두 지원한다.
- **수치**: 최적 파라미터를 고르면 기존 SOTA와 동등하거나 그 이상(원문 표 참조).
- **적용성**: 중간. 2^16 = 256×256 분할과 블록 모양 튜닝의 출발점이다.

### 1.12 Accelerating Polynomial Multiplication for HE on GPUs (Shivdikar et al.)
- **출처**: SEED 2022 — https://arxiv.org/abs/2209.01290
- **핵심 아이디어**: 64-bit Barrett 변형(1.8×), 2D mixed-radix multi-block NTT(1.85×), smem 재사용(1.2×), Hadamard 곱을 인접 NTT stage에 융합(twiddle footprint −50%).
- **수치**: 이전 GPU NTT 대비 2.37×, CPU 대비 123×.
- **적용성**: 중간. pointwise 곱을 forward 마지막과 inverse 첫 stage에 융합하는 것은 그대로 채택한다.

### 1.13 FIDESlib: A Fully-Fledged Open-Source FHE Library for Efficient CKKS on GPUs
- **출처**: ISPASS 2025 — https://arxiv.org/abs/2507.04775 / https://github.com/CAPS-UMU/FIDESlib
- **핵심 아이디어**: OpenFHE와 상호운용되는 서버측 CKKS GPU 라이브러리로, 부트스트래핑까지 포함해 모든 primitive를 최적화했다.
- **수치**: 부트스트래핑이 AVX OpenFHE 대비 70× 이상. Phantom보다 우수.
- **적용성**: 낮다(구조 참고용).

### 1.14 GME: GPU-based Microarchitectural Extensions to Accelerate HE (Shivdikar et al.)
- **출처**: MICRO 2023 — https://arxiv.org/abs/2309.11001
- **핵심 아이디어**: AMD MI100에 CU 간 상호연결, MOD-unit, 64-bit WMAC, locality-aware block scheduler(LABS)를 추가하는 하드웨어 제안이다.
- **수치**: V100 대비 14.2×, CPU 대비 796×.
- **적용성**: 없음(하드웨어 제안). "모듈러 감축과 cross-kernel 재사용이 병목"이라는 진단만 유효하다.

### 1.15 FHECore: Rethinking GPU Microarchitecture for FHE
- **출처**: arXiv 2602.22229 — https://arxiv.org/abs/2602.22229
- **핵심 아이디어**: TC NTT의 Split/Mid/Merge 커널(INT32 → INT8×4 → 재조립 → mod) 오버헤드를 정량화하고, INT32 모듈러 MMA 유닛을 제안한다.
- **수치**: split/merge가 TC NTT 지연의 최대 약 40%를 차지한다. 제안 하드웨어는 primitive 기준 1.57×, 워크로드 기준 2.12×, 면적 +2.4%.
- **적용성**: 간접적. **sm_120에서 TC NTT를 피해야 할 근거**가 된다.

### 1.16 Improved Implementation of NTT on NVIDIA GPU with Tensor Cores
- **출처**: SCA/HPCAsia 2026 — https://dl.acm.org/doi/10.1145/3773656.3773673
- **핵심 아이디어**: 레지스터 안 NTT에 필요한 전치를 TC 입력 피연산자 순서만 바꿔 공짜로 처리한다. 8-bit 조각 곱을 누적한 뒤, 모듈러스의 성질을 이용해 효율적으로 감축한다.
- **수치**: 감축 단계에서 "32-bit digit당 32-bit 곱 3.5회 → 1회"(초록). 일부 파라미터에서 기존 구현보다 빠르다.
- **적용성**: 낮음~중간. 이 감축 기법은 우리 decompose/CRT GEMM의 epilogue(바이트 부분합 결합)에도 응용할 수 있다.

### 1.17 cuPQC 0.6: BigInt + NTT (NVIDIA)
- **출처**: NVIDIA 2026 — https://nvidia.github.io/cuPQC/releases/v0.6 / BigInt 문서 https://docs.nvidia.com/cuda/cupqc/libraries/cupqc_bigint/cupqc_bigint_usage.html
- **핵심 아이디어**
  - cuPQC-BigInt: 32-bit LE limb, 최대 4096-bit 산술(곱은 8192-bit), Thread/Warp(`TPI<N>`) 실행 모델, Barrett/Montgomery 경로.
  - cuPQC-NTT: **cyclic** 정·역변환을 Montgomery domain에서 수행한다. 소수는 최대 62-bit, 길이는 최대 2^24. standard 모드는 전체를 smem에 두는 단일 커널(약 2^12까지), staged 모드는 `SubSize<M>`으로 두 pass를 도는 2-kernel 방식이다.
- **수치**: L40S에서 BigInt 곱 45.3 Gop/s(256-bit) ~ 300 Mop/s(4096-bit). NTT는 28코어 CPU 대비 12–42×.
- **적용성**: 챌린지 이름 자체가 "with cuPQC"이고 데이터 배치도 cuPQC BigInt와 같다. 다만 NTT가 cyclic이므로 negacyclic에는 ψ-twist를 따로 넣어야 한다. 2^16은 staged(2-pass)로만 가능하다. 직접 큰 소수(1747-bit) NTT는 비경쟁적이다(§5.2). 커스텀 융합 커널을 주력으로 하고, cuPQC는 정확성 레퍼런스나 BigInt 최종 감축 보조로 쓰는 것이 현실적이다.

### 1.18 cuFHE / nuFHE (TFHE GPU 구현)
- **출처**: https://github.com/vernamlab/cuFHE , https://github.com/nucypher/nufhe (구현 노트: https://nufhe.readthedocs.io/en/latest/implementation_details.html)
- **핵심 아이디어**: TFHE의 작은 N(약 1024) negacyclic 곱을 GPU에서 처리한다. cuFHE는 NTT 기반이다. nuFHE는 FFT(부동소수)와 NTT(64-bit 특수 소수 2^64−2^32+1) 두 백엔드가 있고, negacyclic은 twist로 처리한다.
- **수치**: N이 작아 블록 하나에서 완결되며, 우리 규모와 직접 비교하기 어렵다.
- **적용성**: 낮다. 부동소수 FFT는 계수 폭이 3500-bit인 출력에는 쓸 수 없다. negacyclic twist 기법만 공통이다.

---

## 2. RNS 기저 변환과 CRT 재구성(GEMM, tensor core, 정확한 보정항)

### 2.1 A Full RNS Variant of FV-like SHE Schemes — BEHZ (Bajard, Eynard, Hasan, Zucca)
- **출처**: SAC 2016 — https://eprint.iacr.org/2016/510
- **핵심 아이디어**: FastBConv `Σ_i [x_i·(Q/q_i)^{-1}]_{q_i}·(Q/q_i) mod p`는 정답 + αQ(α < k) 꼴의 근사값이다. α는 보조 모듈러스 m_sk를 이용한 **Shenoy–Kumaresan 보정**으로 정수 연산만으로 정확히 제거한다.
- **수치**: N=2^11–2^15에서 복호 5–20×, 곱셈 2–4× 가속.
- **적용성**: 대안 경로로 의미가 있다. 여분의 소수 채널(NTT 1개 추가, +0.9% 비용)로 v를 정확히 구할 수 있지만, 아래 HPS의 고정소수점 방식이 더 싸다.

### 2.2 An Improved RNS Variant of the BFV Scheme — HPS (Halevi, Polyakov, Shoup)
- **출처**: CT-RSA 2019 — https://eprint.iacr.org/2018/117 (PDF https://www.shoup.net/papers/rns-bfv.pdf)
- **핵심 아이디어**: CRT 보정항 `v = round(Σ_i y_i/q_i)`를 **부동소수(또는 고정소수점)로 근사**해, `X = Σ y_i·Q_i − v·Q`를 정확히 복원한다. OpenFHE DCRTPoly의 표준 알고리즘이기도 하다(https://openfhe-development.readthedocs.io/en/latest/api/classlbcrypto_1_1DCRTPolyInterface.html).
- **수치**: 근사 오차가 1/2에서 충분히 떨어져 있도록 M에 여유 비트를 두면 오류가 없다.
- **적용성**: **핵심**. y_i·⌊2^56/p_i⌉의 64-bit 누적으로 v를 구하면 계수당 IMAD.WIDE 114회이고, 오차는 2^-19 미만이다(§5.3 Stage 5).

### 2.3 Ozaki Scheme II: GEMM-oriented emulation using an integer modular technique (Ozaki, Uchino, Imamura)
- **출처**: arXiv 2504.08009 (IJHPCA 2026) — https://arxiv.org/abs/2504.08009
- **핵심 아이디어**: 정확한 정수 행렬곱을 작은 모듈러스(≤256: 256, 255, 253, …)별 **INT8 GEMM**으로 나누고 CRT로 재조립한다. GEMM 수는 모듈러스 수에 선형이다(Ozaki-I은 조각 수의 제곱).
- **수치**: FP64 에뮬레이션 성능이 RTX 4090에서 7.4–9.8 TFLOPS, GH200에서 56.6–80.2 TFLOPS. 모두 네이티브 FP64를 능가한다.
- **적용성**: 중간. "작은 모듈러스 RNS + INT8 GEMM"은 우리 decompose/CRT GEMM과 같은 계열이다. 다만 우리 GEMM은 K가 55 limb로 작아서, Ozaki-II식 재조립 비용(출력당 약 30 IMAD × 114)이 byte-split보다 크다. 그래서 **byte-split(u8×u8, K=224/457)이 유리**하다 [INFERENCE].

### 2.4 High-Performance and Power-Efficient Emulation of Matrix Multiplication using INT8 Matrix Engines (Uchino, Ozaki, Imamura)
- **출처**: SC'25 Workshops — https://dl.acm.org/doi/10.1145/3731599.3767539
- **핵심 아이디어**: Ozaki-II 기반 DGEMM/SGEMM을 INT8 엔진으로 에뮬레이션한다.
- **수치**: RTX 5080에서 OS II-fast-N(N=6–8)이 n=12288 SGEMM과 BF16x9보다 빠르다.
- **적용성**: **소비자 Blackwell(sm_120)에서 INT8 TC GEMM이 실제로 피크에 가깝게 나온다는 실측 근거**다.

### 2.5 Faster Scientific Simulations with New FP64 Algorithms in cuBLAS (NVIDIA Technical Blog)
- **출처**: 2026-11-13 — https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/
- **핵심 아이디어**: CUDA 13.4.2 cuBLAS에 Ozaki-II(CRT 기반, 모듈러스당 정수 GEMM 1회)가 들어갔다. residue 쌍을 GEMM 직후 버리는 memory-parsimonious tiling을 적용한다.
- **수치**: **RTX PRO 6000 Blackwell SE에서 Ozaki-II DGEMM 최대 37 TFLOPS**. 네이티브 FP64 대비 10–23×. GB200은 147 TFLOPS(3.9×).
- **적용성**: 대상 GPU에서 "INT8 TC + CRT"가 FP64의 수십 배라는 공식 수치다. 64-bit 소수나 FP64 기반 설계를 배제하는 근거가 된다.

### 2.6 Neo의 BConv-as-GEMM / Cheddar의 lazy BConv / Theodosian의 overflow-free 상수표
- 각각 §1.6, §1.7, §1.8 참조. 공통된 결론: **CRT/BConv는 (계수 × 소수) 행렬과 상수 행렬의 곱**이고, 누적 범위를 미리 설계해 중간 감축을 없애는 것이 핵심이다.
- **적용성**: 우리 CRT는 출력이 작은 소수의 residue가 아니라 **1747-bit 정수 mod q**라는 점이 다르다. 그래서 상수 행렬의 열을 "q 미만 상수 C_i의 바이트"로 둔다(§5.3).

---

## 3. 큰 정수 다항식 곱셈 접근(SSA, Kronecker, multi-modular, FP FFT, big-int 라이브러리)

### 3.1 Fast and Error-Free Negacyclic Integer Convolution using Extended Fourier Transform (Klemsa)
- **출처**: CSCML 2021 — https://eprint.iacr.org/2021/480
- **핵심 아이디어**: negacyclic 정수 convolution을 N/2-point complex FFT(FFNT)로 계산하고, 부동소수 오차의 상한으로 무오류 조건을 도출한다.
- **수치**: TFHE 규모(작은 계수)에서 무오류 영역을 제시한다.
- **적용성**: **불가**. 출력 계수가 3511-bit이므로 FP64로도 수백 개 조각이 필요하고, sm_120의 FP64는 1/64 rate다.

### 3.2 Parallel Integer Polynomial Multiplication (Chen, Covanov, Mansouri, Moreno Maza, Xie, Xie)
- **출처**: arXiv 1612.05778 — https://arxiv.org/abs/1612.05778
- **핵심 아이디어**: Z[y]의 다항식 곱을 계수를 limb 다항식으로 쪼개(2D/Kronecker) **작은 소수체 위의 다차원 FFT**로 환원한다.
- **수치**: 멀티코어에서 FLINT/Maple보다 빠르다(원문 표).
- **적용성**: 대안 설계(§5.2-D)로서 의미가 있다. 32-bit limb 2D 방식은 소수 3개로 충분해 decompose가 거의 공짜지만, NTT 점수가 3.4배(Y축 zero-padding)이고 stage도 23 대 16으로 늘어 IMAD 병목이 된다.

### 3.3 Big Prime Field FFT on GPUs / FFT over Prime Fields of Large Characteristic (Mohajerani; Chen, Covanov, Mansouri, Moreno Maza 등)
- **출처**: 박사논문 2016 — https://hgpu.org/?p=16959 ; 관련 ISSAC 2017
- **핵심 아이디어**: 일반화 Fermat 소수 p = r^k + 1에서는 r이 2k차 단위근이므로 twiddle 곱이 shift로 끝난다. 이를 이용해 큰 체 위의 FFT를 GPU에서 벡터화한다.
- **수치**: GTX 760M 실험(원문).
- **적용성**: 낮다. q는 문제에서 고정(최대 소수 < 2^1747, q ≡ 1 mod 2N)되어 있어 GF 소수 구조를 쓸 수 없다. N=2^16에 맞추려면 k가 너무 커진다.

### 3.4 Putting Fürer Algorithm into Practice with the BPAS Library (Covanov, Mohajerani, Moreno Maza, Wang)
- **출처**: arXiv 1811.01490 — https://arxiv.org/abs/1811.01490
- **핵심 아이디어**: 일반화 Fermat 소수 위의 Fürer식 FFT를 실용화했다.
- **수치**: 원문 벤치마크(CPU).
- **적용성**: 낮다(위와 같은 이유). SSA/Fürer 계열은 비용이 multi-modular RNS와 같은 O(비트×log) 등급이지만, 고정된 q mod 감축을 추가로 요구한다.

### 3.5 CGBN: CUDA Accelerated Multiple Precision Arithmetic using Cooperative Groups (NVlabs, XMP 2.0)
- **출처**: https://github.com/NVlabs/CGBN
- **핵심 아이디어**: 4/8/16/32 스레드 그룹이 큰 정수 하나(32–32K bit)를 나눠 맡는다. 고정 크기의 곱, Montgomery, modexp를 제공한다.
- **수치**: V100 대 Xeon E5-2698v4(20코어, GMP) speed-up 표가 README에 있다(128–8192 bit).
- **적용성**: 최종 mod q 감축(55-limb)에 참고할 수 있다. 다만 우리 최종 감축은 몫이 18-bit이고 연산이 계수당 300 IMAD 수준이라 직접 구현하는 편이 낫다.

### 3.6 IMCompiler: A Compiler-Like Framework for Optimizing Cryptographic Big Integer Multiplication on GPUs
- **출처**: MICRO 2024 — https://www.computer.org/csdl/proceedings-article/micro/2024/505700a380/22niyxTgJsQ
- **핵심 아이디어**: segmented 정수곱 IR을 쓰고, 2D 병렬화, 캐싱, index transposing, lazy carrying으로 GPU 큰 정수곱 커널을 자동 생성한다.
- **수치**: 널리 쓰이는 baseline 대비 4.47×, NVIDIA 공식 라이브러리 대비 1.42×.
- **적용성**: 중간. lazy carrying과 2D 병렬화는 CRT GEMM 출력(224개 int32 열)의 carry 전파 설계에 참고할 만하다.

### 3.7 Optimizing Modular Multiplication for NVIDIA's Maxwell GPUs (Emmart, Weems)
- **출처**: ARITH 2016 — http://www.acsel-lab.com/arithmetic/arith23/data/1616a047.pdf
- **핵심 아이디어**: XMP(CGBN의 전신)다. IMAD/XMAD 기반의 큰 정수 Montgomery 곱을 GPU 명령 수준에서 최적화했다.
- **수치**: 원문 표(Maxwell).
- **적용성**: 낮다(구세대). 단 "IMAD 처리량이 큰 정수 산술의 상한"이라는 관점은 sm_120에서도 유효하다.

### 3.8 GZKP: A GPU Accelerated Zero-Knowledge Proof System (Ma et al.)
- **출처**: ASPLOS 2023 — https://dl.acm.org/doi/10.1145/3575693.3575711
- **핵심 아이디어**: 큰 유한체(256/381-bit) NTT에서 캐시 친화적 접근 패턴으로 external shuffle을 제거한다. MSM 병렬화도 다룬다.
- **수치**: 표준 벤치에서 최대 48.1×, 실제 워크로드에서 17.6×.
- **적용성**: 낮다. 단일 큰 체 NTT는 우리 q(1747-bit)에서 비경쟁적이다(§5.2-C). shuffle 없는 NTT 패턴만 참고한다.

### 3.9 PipeZK: Accelerating ZKP with a Pipelined Architecture (Zhang et al.)
- **출처**: ISCA 2021 — http://people.iiis.tsinghua.edu.cn/~gaomy/pubs/pipezk.isca21.pdf
- **핵심 아이디어**: 큰 NTT를 대역폭 효율적인 작은 하드웨어 모듈로 분해하는 dataflow를 제안했다(ASIC).
- **수치**: ASIC 결과(원문).
- **적용성**: 없음(ASIC). 4-step 분해 원리만 공통이다.

### 3.10 cuZK: Accelerating ZKP with a Faster Parallel MSM Algorithm on GPUs (Lu et al.)
- **출처**: TCHES 2023(3) — https://eprint.iacr.org/2022/1321
- **핵심 아이디어**: 병렬 MSM, MUL 병렬화, CPU-GPU 전송 중첩. NTT는 기존 기법을 쓴다.
- **수치**: MSM 2.08–2.94×, end-to-end 2.65–4.86×.
- **적용성**: 낮다.

### 3.11 TensorZKP: Repurposing GPU Tensor Cores for High-Performance ZKP (Lu, Zhang et al.)
- **출처**: USENIX Security 2026 — https://www.usenix.org/system/files/usenixsecurity26-lu-tao.pdf
- **핵심 아이디어**: 체 원소를 radix-2^8 **UINT8 limb 행렬**로 표현하고, 체 곱셈을 구조화된 convolution 행렬과의 GEMM으로 바꾼다. producer/consumer warp-specialized 비동기 파이프라인을 쓴다.
- **수치**: H100에서 CPU 대비 955×, GPU SOTA 대비 36.2×. sum-check 88×.
- **적용성**: 높다(기법). "큰 정수를 u8 행렬 행으로 보고 상수 행렬과 GEMM"은 우리 decompose/CRT GEMM과 같은 원리다. warp-specialization 패턴도 그대로 쓸 수 있다.

### 3.12 ICICLE (Ingonyama) / sppark (Supranational)
- **출처**: https://github.com/ingonyama-zk/icicle , https://github.com/supranational/sppark
- **핵심 아이디어**
  - ICICLE: 여러 체(BN254, BLS12-381 등)의 NTT/MSM/다항식 연산을 CUDA로 제공하는 범용 ZK 가속 라이브러리.
  - sppark: `mont_t`(다중 limb Montgomery 템플릿), `mont32_t`, `gl64_t`(Goldilocks) 체와 CT/GS mixed-radix narrow/wide NTT 커널을 가진 CUDA 템플릿.
- **수치**: README에는 공식 수치가 없다(PoC 벤치를 사용자가 직접 실행).
- **적용성**: 중간. `mont32_t`와 mixed-radix NTT 커널 구조는 32-bit 소수 NTT 구현 참고로 좋다. 다중 limb 체 NTT는 우리 문제에 비경쟁적이다.

---

## 4. Blackwell(sm_120)과 Hopper 특유 사항

### 4.1 NVIDIA RTX Blackwell PRO GPU Architecture whitepaper v1.1
- **출처**: https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf
- **핵심 수치**(RTX PRO 6000 Workstation, 188 SM, 2617 MHz)
  - INT8 Tensor 1007.6/2015.2 TOPS(dense/sparse), FP8 1007.6, FP16 503.8, TF32 251.9.
  - INT32(non-tensor) 126 TOPS(IMAD를 2 ops로 집계).
  - L2 128 MB, SM당 L1/smem 128 KB, RF 48 MB.
  - **FP64는 FP32의 1/64**(SM당 FP64 코어 2개, FP64 tensor는 정확성 보장용 최소 수량).
  - v1.1 추가 문구: INT32/FP32 통합 코어는 "많은" 정수 명령만 2×가 된다.
- **적용성**: 기본 전제. INT8 TC는 SM당 clk당 2048 ops = **1024 int8 MAC/clk/SM**이다.

### 4.2 RTX PRO 6000 Blackwell Server Edition 데이터시트 / TechPowerUp
- **출처**: https://dam-cdn.nvd.orangelogic.com/AssetLink/707m1632ypg4du1fj3ci1jo3h4w1k78j.pdf , https://www.techpowerup.com/gpu-specs/rtx-pro-6000-blackwell-server.c4274
- **수치**: 24,064 CUDA 코어, 752 TC, FP32 120 TFLOPS, **메모리 대역폭 1597 GB/s**(GDDR7 ECC, 512-bit), 최대 600 W, 부스트 2430 MHz(TPU).
- **적용성**: Server Edition 수치를 클럭 비율로 환산하면 INT8 ≈ 935 TOPS dense, IMAD ≈ 188×64×2.43G = **29.2 T instr/s**다 [INFERENCE: 클럭 비례 환산]. DRAM 하한은 입력 3.69 GB + 출력 1.85 GB에 대해 **3.47 ms**다.

### 4.3 NVIDIA Developer Forum "Blackwell Integer" (NVIDIA 직원 답변 포함)
- **출처**: https://forums.developer.nvidia.com/t/blackwell-integer/320578?page=7 (및 page 3, 6, 8)
- **핵심 내용**: NVIDIA 문서팀(mjoux)에 따르면 **cc 12.0에서 IMAD, LOP3, PRMT, IADD3 처리량은 개선되지 않았다**. 2×가 되는 것은 IADD(2-operand), IMNMX, ISETP/FSETP뿐이다.
- **수치**: 실측 IMAD는 RTX 5080(84 SM)에서 1.54e13/s, RTX 5090에서 약 31.5 T/s다. 둘 다 **64 IMAD/clk/SM**에 해당한다.
- **적용성**: **결정적**. 백서의 "INT32 126 TOPS"는 모듈러 곱 처리량이 아니다. 실효 IMAD 처리량은 약 29 T/s이고, int8 TC MAC과의 비율은 **16×**다. A100은 312T MAC/s 대 9.7T IMAD/s로 32×였다. 그래서 TC로 NTT를 하는 방식(TensorFHE/WarpDrive)은 sm_120에서 이득이 줄고, **TC는 GEMM 형태의 decompose/CRT에 쓰는 것이 맞다**.

### 4.4 "RTX 5090 Tensor Core Unlock" 측정(ai.rs)
- **출처**: https://ai.rs/ai-developer/rtx-5090-tensor-core-unlock-blackwell
- **수치**: RTX 5090 raw issue-rate 측정에서 INT8 910.5 TOPS dense(공칭 838의 1.09배). FP16→FP32 accumulate는 224 TFLOPS로 FP16-acc의 51%(GeForce fuse 제한). INT8과 FP8→FP16은 제한이 없다.
- **적용성**: INT8 `mma.sync`(s32 누적)가 sm_120 GeForce 계열에서도 **full rate**임을 확인해 준다. PRO 6000은 FP32-acc 제한도 없는 것으로 공시되어 있다(백서 표).

### 4.5 SM100 vs SM120 (blackwell-gpu-wiki)
- **출처**: https://github.com/0xSero/blackwell-gpu-wiki/blob/main/docs/blackwell/sm100-vs-sm120.md
- **핵심 내용**
  - sm_120에는 `tcgen05.*`와 TMEM이 **없다**. 따라서 tensor 연산은 `mma.sync`(예: `m16n8k32 .u8.u8.s32`)로 한다.
  - smem은 블록당 **99 KiB**다(sm_100은 228 KiB).
  - cluster는 portable 최대 8 CTA이며, cluster shared memory와 cluster.sync가 동작한다.
  - TMA는 single-CTA만 하드웨어 가속되고, multicast는 PTX로 받아들여지지만 가속되지 않는다.
- **주의**: 이 위키는 sm_120에서 `wgmma.async`를 "✓(lower throughput)"로 표기했다. PTX ISA상 wgmma는 sm_90a 전용이므로 **신뢰하지 말 것**(직접 검증 필요).
- **적용성**: 커널 설계 제약을 그대로 준다. 256-coef×114-prime 타일(116 KB)은 한 CTA에 들어가지 않으므로 2-CTA cluster+DSMEM으로 나누거나 소수를 절반씩 처리해야 한다.

### 4.6 RTX 5000에서 추가된 Thread Block Cluster 해설(zenn)
- **출처**: https://zenn.dev/toropippi/articles/52bb42d2212794
- **핵심 내용**: sm_120(RTX 5090)에서 cluster와 DSMEM(`cluster.map_shared_rank`, 원격 atomic)이 실제로 동작함을 예제로 확인했다. `cudaFuncAttributeNonPortableClusterSizeAllowed`를 켜면 8을 넘는 크기(9 CTA)도 동작했다. GB202는 GPC당 SM이 최대 16개다.
- **적용성**: 4-CTA cluster에 각 64 KB를 두면 소수 limb 하나(2^16×4 B = 256 KB)를 DSMEM에 통째로 올릴 수 있다. 이 경우 NTT 하나를 전역 메모리 왕복 없이 끝낼 수 있다. DSMEM 대역폭은 미확인이므로 실험 항목이다.

### 4.7 NVIDIA Blackwell Tuning Guide
- **출처**: https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html
- **핵심 내용**: SM당 최대 동시 warp 수, cluster occupancy 계산(`cudaOccupancyMaxActiveClusters`) 등 점유율 지침.
- **적용성**: K2(IMAD 위주)와 K1/K3(TC 위주)를 공존시킬 때 점유율을 설계하는 데 쓴다.

---

## 5. Recommended design for B=128,N=2^16,W=1747 on RTX PRO 6000

### 5.0 전제와 하드웨어 예산(Server Edition, 2.43 GHz)

| 자원 | 값 | 근거 |
|---|---|---|
| INT8 TC (`mma.sync` u8×u8→s32) | 1024 MAC/clk/SM → **467.8 T MAC/s**(935 TOPS) | §4.1, §4.4 |
| IMAD 파이프(mul.lo/mul.hi/mad) | 64/clk/SM → **29.2 T instr/s** | §4.3 |
| 곱셈 용량(bit²/clk/SM) | TC 65,536 대 IMAD(32×32 완전곱 = IMAD 2개) 32,768 → **TC ≈ 2× IMAD** | 유도 |
| DRAM | 1597 GB/s, 필수 트래픽 5.54 GB → **하한 3.47 ms** | §4.2 |
| L2 | 128 MB. 대역폭은 미공개이며 RTX 5090 측정치로 미루어 약 6 TB/s대 [INFERENCE] | §1.8 |
| FP64 | FP32의 1/64 → 사용 금지 | §4.1 |

문제 크기: 피연산자당 계수 수 B·N = 8,388,608(8.39M). 두 입력은 16.78M 계수 × 220 B = 3.69 GB, 출력은 1.85 GB.

정확 복원 조건: 부호가 있는 negacyclic 곱의 계수는 |c| < N·q² 이므로 M > 2^{1+16+3494} = 2^{3511}이다. HPS 보정 여유 약 6 bit를 더하면 log2 M ≈ 3517이다.

### 5.1 소수 크기 선택: ~31-bit(K≈114, 30-bit이면 118) **채택**, 62-bit(K=57) 기각

| 항목 | 31-bit(K=114) | 62-bit(K=57) |
|---|---|---|
| butterfly당 IMAD | Shoup 3(+ALU 3–4) | 64×64→128 곱과 Shoup/Barrett 상위부를 32-bit IMAD로 에뮬레이션해 약 19–20 slot |
| NTT 총 IMAD 시간 | 7.7e10 → **2.65 ms** | 약 **8.8 ms** [INFERENCE] |
| decompose/CRT TC 작업 | 비트² 보존이라 **동일**(K×4 B = 456 열 대 K×8 B = 456 열) | 동일 |
| 메모리 바이트 | 동일(3.83 GB/피연산자, RNS) | 동일 |
| FP64·64-bit 트릭(Neo FP64 TC 등) | — | sm_120 FP64 1/64 rate로 불가 |
| 소수 공급 | p = k·2^17+1 < 2^31: 후보 16,384개 중 약 1,500개가 소수 [INFERENCE: 밀도 추정]. 114–118개는 충분 | 충분 |

결론: 소비자급 Blackwell은 정수 곱셈기가 32-bit IMAD(64/clk/SM)뿐이고 FP64는 사실상 없다. 64-bit 모듈러 곱은 3배 이상 비싸지만 개수는 절반으로만 준다. Cheddar(§1.7)가 RTX 4090/5090에서 32-bit RNS로 64-bit 라이브러리보다 1.5–2× 빨랐던 것과 같은 결론이다.

- **p < 2^30(K=118)**: Harvey lazy butterfly의 [0,4p) 범위가 32-bit에 들어가 보정 명령이 줄어든다.
- **p < 2^31(K=114)**: Cheddar식 signed Montgomery(SMR)를 쓰고 소수가 3.5% 적다.

둘 다 허용 범위다. 기본값은 K=114(SMR/Shoup 혼용)로 하고, ALU가 병목이면 K=118 lazy로 바꾼다.

### 5.2 기각한 대안(수치 근거)
- **A. Tensor-core NTT(TensorFHE/WarpDrive식)**: radix-16 stage 하나를 u8 4분할 GEMM으로 하면 원소당 int8 MAC이 256개다. Shoup butterfly로는 원소당 IMAD 6개다. TC:IMAD MAC 비율이 16×이므로 TC 쪽이 **약 2.7배 비싸다**. split/merge 오버헤드(최대 40%, §1.15)를 더하면 더 나쁘다. NTT는 IMAD에 둔다.
- **B. FP64 FFT / FP64 TC(Neo, Klemsa)**: 당시 FP64 전체 경로의 비용 추정은 불리했고, 외부 GPU의 FP64 Tensor Core 경로도 직접 이식하지 않는다. 이것은 정확한 FP16 분해나 정수 나머지로 보정하는 FP32 안내 방식 전체의 불가능 증명이 아니다. 그 후속의 수식·구현·실측 상태는 [검증 범위](algorithm_coverage_20261122.md)를 따른다.
- **C. q 위에서 직접 NTT(q ≡ 1 mod 2N이므로 가능)**: butterfly 2.0e8개가 각각 1747-bit 모듈러 곱이다. IMAD로는 약 1.2만 slot씩이라 **약 83 ms**, TC u8 limb GEMM으로도 **약 41 ms**(피크 기준)다. RNS보다 약 10× 나쁘다.
- **D. limb 분할 2D/Kronecker(§3.2)**: 32-bit limb에 소수 3개를 쓰면 decompose는 공짜다. 하지만 NTT 점수가 3·128·3 대 114·3으로 **3.4×**이고 stage도 23 대 16이다. IMAD 시간이 약 12 ms로 늘어 기각한다. 어떤 limb 크기를 고르든 Y축 2배 패딩 때문에 NTT 작업이 RNS-direct의 2× 이상이다.
- **E. CUDA-core decompose(1위 팀이 이렇게 했을 가능성 [INFERENCE])**: 55×114 IMAD.WIDE(2 slot)/계수 → 2.1e11 slot → **7.2 ms**. TC GEMM(3.7–5.2 ms)보다 느리고, NTT와 같은 IMAD 파이프를 놓고 경쟁한다.

### 5.3 단계별 비용(K=114, B=128, 피크 기준 / TC는 70% 효율 병기)

| Stage | 방법 | 연산량 | 바이트(DRAM / L2) | 추정 시간 |
|---|---|---|---|---|
| 1. RNS decompose(a, b) | **INT8 TC GEMM**: A = 입력을 그대로 둔 [16.78M × 224 B](55 limb = 220 B의 LE 바이트가 곧 행 → **재배치 0**), B = 상수 [224 × 456](열 = 소수 i의 `(2^{8k}·s_i) mod p_i` 4바이트). 누적 상한 224·255² < 2^24로 int32 안전. epilogue에서 4개 부분합을 `Σ T_b·2^{8b}`로 합치고 Montgomery/Barrett 감축 | 1.71e12 MAC + epilogue IMAD 약 1.5e10 | DRAM 읽기 3.69 GB / L2 쓰기 7.65 GB | TC **3.7 ms**(70%: 5.2) + IMAD 0.5 ms(중첩) |
| 2. forward NTT | 4-step 256×256, 스레드당 radix-16 레지스터 블로킹, Shoup twiddle(256-pt 표는 smem), 단계 간 twiddle은 EOT. ψ-twist는 첫 stage twiddle에 흡수. 2·128·114 = 29,184개 NTT | 1.53e10 butterfly × 3 IMAD × 1.125 = 5.2e10 IMAD | L2 R/W 7.65 GB 2회(pass 사이) | **1.77 ms** |
| 3. pointwise | â·b̂를 SMR(4 IMAD)로. forward pass-2 직후·inverse pass-1 직전에 같은 smem 타일에서 융합 | 9.6e8 곱 → 3.8e9 IMAD | 0(융합) | 0.13 ms |
| 4. inverse NTT | 동일 구조. 14,592개 NTT. N^{-1}·(M/p_i)^{-1}·Montgomery R은 **b의 decompose 상수 s_i에 미리 접어 넣음** → 추가 곱 0 | 7.65e9 butterfly → 2.6e10 IMAD | L2 R/W 3.83 GB 2회 | **0.88 ms** |
| 5. CRT 재구성 + mod q | (a) HPS 보정: v = (Σ y_i·⌊2^56/p_i⌉ + 2^55) >> 56. IMAD.WIDE 114개/계수, 오차 < 2^-19. (b) **INT8 TC GEMM**: A = [8.39M × 457](y_i의 4바이트 456개 + v 1개), B = [457 × 224](행 (i,b)는 `E_{i,b} = 2^{8b}·(M/p_i mod q) mod q`의 바이트, 마지막 행은 `(q − M mod q)`의 바이트). 누적 상한 457·255² < 2^25. (c) 224개 int32 열의 carry 전파로 r < 2^17·q를 얻은 뒤, 상위 64-bit × 1/q로 몫 t(≤18 bit)를 추정하고 r − t·q(55 IMAD.WIDE)와 조건부 감산 1–2회 | 8.6e11 MAC + IMAD 약 6e9 | L2 읽기 3.83 GB / DRAM 쓰기 1.85 GB | TC **1.84 ms**(70%: 2.6) + IMAD 0.2 ms |
| **합계** | | TC 2.57e12 MAC, IMAD 약 1.0e11 | DRAM 5.54 GB, L2 약 23 GB | TC **5.5 ms**(70%: 7.9), IMAD **3.5 ms**, DRAM **3.47 ms**, L2 약 3–4 ms [INFERENCE] |

**목표치**: 파이프 간 중첩이 이상적이면 하한은 max(TC, IMAD, DRAM, L2) ≈ **5.5–8 ms**다. 현실적인 구현 손실을 감안하면 **9–12 ms**로, 1위 22.4 ms 대비 약 2× 여유가 있다 [INFERENCE].

정확성 체크리스트(설계 불변식)
- 두 GEMM의 int32 누적 상한: 1.46e7 < 2^31, 2.97e7 < 2^31.
- M ≥ 2^{3511+6}이어야 v 반올림 여유가 확보된다.
- 출력 직전에 r ∈ [0, q)인지 확인해 canonical 표현을 보장한다.
- 입력은 [0,q)로 받는다. 중심화 표현을 쓰면 2 bit를 절약할 수 있다(선택).

### 5.4 커널과 실행 구조(product-wave L2 상주)
1. **K1 (TC 위주)**: 열 타일(stride 256인 계수 256개 = 입력 56 KB)마다 decompose GEMM을 수행한 뒤, 그 타일의 소수 57개(절반)에 대해 256-pt 열 NTT(pass-1)와 단계 간 twiddle을 smem에서 처리하고 L2에 쓴다. 소수 114개를 한 번에 하면 출력 116 KB > 99 KB이므로, 소수 절반씩 2-CTA cluster(DSMEM 입력 공유)로 처리하거나 입력을 L2에서 두 번 읽는다.
2. **K2 (IMAD 위주)**: 행 타일 단위로 a, b의 pass-2 NTT → pointwise → inverse pass-1을 수행하고 ĉ를 L2에 쓴다.
3. **K3 (TC 위주)**: inverse pass-2(열)를 마친 뒤 결과를 smem에 [coef][prime] 전치로 저장한다. 이렇게 하면 y의 바이트가 연속이 되어 `mma.sync` A가 row-major로 들어간다. 이어서 HPS v, CRT GEMM, carry, mod q를 수행하고 DRAM에 쓴다. 256-coef×114-prime 타일(116 KB)은 2-CTA cluster로 나눈다.
4. **Wave**: product 하나의 RNS 상태는 a, b, ĉ를 합쳐 **89.7 MB < 128 MB L2**다. 128개 wave를 2–3개 stream에 엇갈려 배치하면 TC 위주 K1/K3와 IMAD 위주 K2가 동시에 돈다(WarpDrive의 동시 사용 교훈). wave 두 개가 겹치면 L2를 초과하므로 `cudaAccessPolicyWindow`(persisting L2)와 wave 순서로 조절한다. 384회 launch는 **CUDA Graph** 또는 persistent kernel로 오버헤드를 없앤다.
5. **sm_120 명령 선택**
   - TC: `mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32`, A/B는 `ldmatrix` 또는 `cp.async`/single-CTA TMA로 공급.
   - tcgen05/wgmma 금지.
   - smem은 CTA당 99 KiB 이하.
   - IMAD 위주 코드는 issue slot을 0.5/clk만 쓰므로, 같은 SM에 mma 발행(1/16 clk)이 끼어들 여지가 있다 [INFERENCE].

### 5.5 우선순위별 기법 목록(효과 큰 순)
1. **32-bit RNS(K≈114) + 4-step 2-pass NTT + Shoup/SMR + EOT + ψ-twist 흡수**. NTT 전체가 IMAD 2.65 ms다(§1.1, §1.7).
2. **INT8 TC decompose GEMM, 입력 배치를 A 행렬로 바로 사용**. CUDA-core 7.2 ms에서 3.7–5.2 ms로 줄고 IMAD 파이프가 비어 NTT와 겹칠 수 있다(§2.3, §3.11).
3. **INT8 TC CRT GEMM + HPS 고정소수점 v + 상수에 mod q 미리 반영**. 최종 감축이 18-bit 몫 한 번으로 끝난다(§2.2, §1.6).
4. **상수 접기**(N^{-1}, CRT 역원, Montgomery R, ψ)로 원소별 추가 pass를 없앤다(§1.7).
5. **product-wave L2 상주 + 다중 stream으로 TC/IMAD 중첩 + CUDA Graph**(§1.8, §1.5).
6. **2-CTA cluster/DSMEM**으로 116 KB 타일을 처리하거나, 실험적으로 4-CTA cluster로 소수 limb 하나의 NTT를 단일 커널에서 끝낸다(§4.5, §4.6).
7. (선택) 부하 재균형: decompose의 약 20%를 IMAD로 옮기면 연산 하한이 약 4.6 ms가 된다 [INFERENCE].
8. (비권장) TC NTT, 64-bit 소수, FP64 경로, q 위 직접 NTT, 2D Kronecker(§5.2).
