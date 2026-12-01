# GPU 최적화 문헌 원문 확인 목록

2026-11-23. 방법·실험 절을 확인한 연구 원문은 중복 제거 후46편, 별도 공식 문서는4종이다. 적용 순서와 현재 코드 대조는 [연구 결론](gpu_literature_review_20261123.md)에 둔다. 아래의 ‘본문 확인’은 **방법·실험의 명시한 절을 원문으로 확인했다**는 뜻이다. 모든 페이지를 정독하거나 모든 논문을 조사했다는 뜻이 아니다. 초록·검색 결과만 본 항목은 따로 표시한다. 논문·프리프린트·공식 명세를 구분하며 같은 논문의 출판판과 arXiv를 중복 계산하지 않는다.

2026-11-23 후속: 이46편의 본문·검토 절·방법14군을 [증거 감사](literature_coverage_audit_20261123.md)에서 대사했다. 실제 실패와 미시도 조건은 [코드 연결](literature_method_to_code_20261123.md), 현재 순서는 [실행 계획](optimization_plan_20261123.md)을 우선한다. 이후 [원문 접근 보완](literature_access_followup_20261123.md)은 별도 범위이며46을 프로젝트 전체 문헌 수로 확대하지 않는다.

대학 도서관 로그인 세션을 사용한 것은 사용자의 명시적 허용에 따른다. IEEE에서 기관 접근 표시와 실제 PDF 다운로드를 확인했다. 인증 URL·쿠키·개인 정보·구독 PDF 원본은 저장소에 넣지 않는다. 아래에는 공개 서지 링크와 요약만 남긴다.

## A. 모듈러 산술·변환 횟수·다항식 곱

|ID·서지와 원문|실제로 확인한 절|현재 작업에 대한 판단|
|---|---|---|
|A01 David Harvey, **Faster arithmetic for number-theoretic transforms**, 2014; [arXiv v2, 2013](https://arxiv.org/html/1205.2926v2)|§§2–4, Algorithms 2–5 및 증명; §5/Table 1|지연 축소의 범위 계약이 핵심이다. 현재 Shoup 방식의 근거이며 새로 발견한 가속이 아니다. CPU N=2048 결과를 GPU로 환산하지 않는다.|
|A02 Erdem Alkım 외, **Compact and Simple RLWE Based Key Encapsulation Mechanism**, LATINCRYPT 2019, [DOI](https://doi.org/10.1007/978-3-030-30530-7_12)|§§2.3–3, pp.241–248/Algorithms 3–5; §§4–5/Table 6|불완전 NTT는 생략한 변환 대신 작은 다항식 곱을 요구한다. Skylake의 전체 KEM 비교에는 법·샘플링 변경도 들어 있다.|
|A03 Fabian Boemer 외, **Intel HEXL: Accelerating Homomorphic Encryption with Intel AVX512-IFMA52**, WAHC 2021, [원문](https://arxiv.org/html/2103.16400v3)|§4.1/Algorithms 6–7; §6/Tables 1–4|IFMA는 곱의 선택한 절반을 64비트 누산기에 더한다. 104비트 누산기나 CUDA 명령으로 취급하지 않는다. 50비트 소수·N≤16384의 단일 CPU 코어 평가다.|
|A04 Kaustubh Shivdikar 외, **Accelerating Polynomial Multiplication for Homomorphic Encryption on GPUs**, SEED 2022, [저자 원고](https://arxiv.org/pdf/2209.01290v1)|§III.B/Eqs.3–4/Algorithms 7–8; 구현 및 §VI.B|마지막 정방향·점별곱·첫 역방향 융합은 이미 있다. V100 국소 8.5→6.5µs와 N65536 전체 2.4%를 구분한다.|
|A05 Junhao Huang 외, **Improved Plantard Arithmetic for Lattice-based Cryptography**, TCHES 2022(4), [수정 저자 원고](https://junhaohuang.github.io/assets/paper/TCHES2022.pdf)|§§3–4/Algorithms 10–11/Theorem 1; Table 1; 2026-02 정정|Cortex-M4 반워드 명령에 맞춘 산술이다. 부호 범위·합동값과 정규화된 나머지의 차이를 증명해야 한다. 현재 30비트 GPU Shoup를 곧바로 대체할 근거는 없다.|
|A06 Guang Fan 외, **Towards Faster Fully Homomorphic Encryption Implementation with Integer and Floating-point Computing Power of GPUs**, IPDPS 2023, [저자 PDF](https://zhengfangyu.github.io/assets/papers/IPDPS2023.pdf)|§§III–V, pp.800–807/Eqs.3–5/Algorithms 1–2/Tables II–IV|정수·FP64·4단계 재귀 NTT 비교. P100/A100에서의 선택이 FP64 처리량이 낮은 SM120에서도 같다는 증거는 없다.|
|A07 Neal Livesay 외, **Accelerating Finite Field Arithmetic for Homomorphic Encryption on GPUs**, IEEE Micro 2023, [저자 원고](https://bu-icsg.github.io/publications/2023/livesay_micro_2023.pdf)|pp.3–5/Algorithms 2–5/Eqs.2–3; pp.6–9/Figs.4–6|BetterBarrett·소수 선택·지연 축소. 정규화된 두 피연산자의 증명을 임의의 4p 입력에 적용하면 안 된다. 의사코드보다 실제 전체 곱·보정 비용을 비교한다.|
|A08 Juran Ding 외, **NTTSuite: Number Theoretic Transform Benchmarks for Accelerating Encrypted Computation**, 2024 프리프린트, [원문](https://arxiv.org/html/2405.11353v1)|§§II–III 접근 패턴; §IV 실험 방법·결과|DIT/DIF/Pease/Stockham/six-step 비교. 30% 수치는 FPGA Pease 결과다. 기존 GPU에 전역 왕복 버퍼를 추가하자는 근거가 아니다.|
|A09 Naifeng Zhang·Franz Franchetti, **Code Generation for Cryptographic Kernels using Multi-word Modular Arithmetic on GPU**, CGO 2025, [저자 PDF](https://users.ece.cmu.edu/~franzf/papers/2025_CGO_MoMA.pdf)|§§3–4/Listings 1–4; §§5.1–5.4/Figs.3–5|상수·다중 워드 곱의 불필요한 항을 생성 단계에서 제거한다. V100/4090/H100의 배치별 최소 상각 시간과 우리 전체 실행을 구분한다. Karatsuba도 폭에 따라 손해다.|
|A10 Muhammad Asfand Hafeez 외, **Parallel Optimization of NTT for Kyber Key Encapsulation Mechanism Using GPU-Accelerated Plantard Arithmetic**, IEEE ESL 2025 선공개 원고, [PDF](https://ai-security.github.io/publication/pdfs/LES3598726.pdf)|pp.2–4/Algorithms 1–2/검증식/Tables II–III|RTX4080의 Kyber 소수·작은 변환. 곱에서 뽑는 비트 위치와 검증식을 독립 재유도해야 하며 현재 법에 그대로 옮기지 않는다.|
|A11 Supriya Adhikary 외, **cuTraNTT: GPU-based transposed number theoretic transform with low latency homomorphic encryption for IoT applications**, Cluster Computing 29:493, 2026-07-14, [출판 원문](https://doi.org/10.1007/s10586-026-06260-0)|§§4.1–4.3/Algorithms 9–10; §§5.1–5.3/Tables 2–4|radix-4 두 수준을 생략하고 Toom-4 길이16 곱을 한다. RTX4060의 NTT 절약과 점별곱 증가를 함께 봐야 한다. 앞선 프리프린트와 중복 계산하지 않는다.|
|A12 Ruwei Huang 외, **GPU-oriented implementation and optimization of Karatsuba–NTT polynomial multiplication**, 2026-05-07, [출판 PDF](https://link.springer.com/content/pdf/10.1007/s44443-026-00722-6.pdf)|§3.2, pp.6–9/Eqs.8–12/Algorithms 3–4; pp.10–14 실험|RTX4060의 분할·Karatsuba 비교. 낮은 절반만 남기는 식은 고차항 손실을 점검해야 한다. 겹친 계수의 합산·음수 감기를 포함한 정답 모형이 선행한다.|
|A13 Masato Kamba, **FoldNTT: A Multiplier- and Twiddle-Lean NTT Core with Formally Verified Arithmetic for Proth Primes**, 2026-09-06 프리프린트, [원문](https://arxiv.org/html/2609.06412v1)|§§3–5 검증·구조; §6 평가; §8 한계|Falcon 법·Artix-7 합성 결과다. GPU 실측이 아니며 큰 소수 확장은 분석이다. 우리 미러 표와 느렸던 런타임 K²RED를 새 이득으로 제안하지 않는다.|
|A14 Zhiwei Wang 외, **Maverick: Rethinking TFHE Bootstrapping on GPUs via Algorithm-Hardware Co-Design**, ASPLOS 2026, pp.1168–1184, [DOI·원문](https://dl.acm.org/doi/10.1145/3779212.3790186)|§§6.1–6.3, pp.1175–1176; §7; §§8.1–8.2, pp.1177–1180/Figs.15–17|공개 ACM 원문 확보. N2048에서 11단계 중 6단계 실행, 즉 5단계 생략·잔여차수32다. 고정 키의 오프라인 재배치와 배치16384 이득을 두 입력이 매번 다른 우리 곱에 적용하지 않는다.|

## B. Tensor Core·정확한 저정밀 연산·복원

|ID·서지와 원문|실제로 확인한 절|현재 작업에 대한 판단|
|---|---|---|
|B01 Shengyu Fan 외, **TensorFHE: Achieving Practical Computation on Encrypted Data Using GPGPU**, HPCA 2023, pp.922–934, [원문](https://arxiv.org/pdf/2212.14191)|§§IV-B–E,V–VI, PDF pp.6–11/Eqs.7–10|A100/CUDA11, 기본 N65536·배치128·44limb. 두 밀집 행렬 단계와 16바이트쌍 곱이다. N4096 INTT 처리량을 N65536 전체 곱으로 인용하지 않는다.|
|B02 Guang Fan 외, **WarpDrive: GPU-Based Fully Homomorphic Encryption Acceleration Leveraging Tensor and CUDA Cores**, HPCA 2025, pp.1187–1200, [PDF](https://zhengfangyu.github.io/assets/papers/HPCA2025.pdf)|§IV-A/B/Eq.2/Algorithms 1–2; §§V–VI, pp.1195–1198|A100/CUDA11.3. 분해를 깊게 하면 밀집곱은 줄지만 축소·분할·병합이 늘어난다. 16→9 Karatsuba도 유의한 이득을 주지 못했다.|
|B03 Guang Fan 외, **HyperDrive: Hierarchical Exploitation of Memory Efficiency for GPU-Based FHE Acceleration**, ISCA 2026, pp.1955–1969, [PDF](https://zhengfangyu.github.io/assets/papers/ISCA2026-HyperDrive.pdf)|§§IV-B–D,VI–VII, pp.1960–1967/Fig.9/Algorithms 2–3/Tables VI,X,XII|레지스터 중간값·바깥 배열·융합. 주평가 A100/CUDA12.8, 별도 H100. 변환 행렬은 shared에 남으며 FP64 경로를 SM120에 복사할 수 없다.|
|B04 Jianming Tong 외, **Leveraging ASIC AI Chips for Homomorphic Encryption**, HPCA 2026, CROSS/BAT, [원문 v4](https://arxiv.org/html/2501.07047v4)|§IV-A/B, pp.6–9; §V-A/B; Appendices H–J|BAT는 알려진 바이트 가중치를 상수에 접고 MAT는 배열 변환을 상수에 넣는다. 현재 변환에도 가중치 사전 계산이 있다. TPUv6e와 두 미지수 경로의 미평가를 구분한다.|
|B05 Yukimasa Sugizaki·Daisuke Takahashi, **Improved Implementation of Number Theoretic Transform on NVIDIA GPU with Tensor Cores**, SCA/HPCAsia 2026, pp.142–152, [원문](https://dl.acm.org/doi/10.1145/3773656.3773673), [저자 코드](https://github.com/Terminus-IMRC/tensor-core-ntt)|§§2–4, 특히 §3.2/Eqs.7–10, §3.3/Algorithm 4, §3.4/Fig.4|H100/CUDA12.9·40/63비트 법의 정방향 평가다. 특수 축소 p=p₁·2³²+1은 현재 p<2³⁰에 맞지 않는다. warp 내부 배열 이득은 warp 사이 통신을 없애 주지 않는다.|
|B06 Hiroyuki Ootomo 외, **DGEMM on Integer Matrix Multiplication Unit**, IJHPCA 2024 38(4):297–313, [원문](https://arxiv.org/html/2306.11975v4)|§§2.3,3.1–3.4/Algorithms 3–4/Eqs.4–5; §4|정확한 조각별 곱 뒤 FP64 합산 비용을 보여 준다. 근사 DGEMM의 작은 항 생략은 정확한 정수 다항식 곱에 허용되지 않는다.|
|B07 Yuki Uchino 외, **Performance Enhancement of the Ozaki Scheme on Integer Matrix Multiplication Unit**, IJHPCA 2025 39(3):462–476, [원문](https://arxiv.org/html/2409.13313v1)|§3/Algorithms 5–8/Eq.12; §§4–5|같은 자릿값 누산의 범위를 증명하고 FP64 배출을 줄인다. GH200/4090/CUDA12.5.82. 누적 자체는 우리 코드에도 있어 새로 줄일 왕복이 있는지 봐야 한다.|
|B08 Katsuhisa Ozaki 외, **Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique**, IJHPCA 2026, [v4](https://arxiv.org/html/2504.08009v4)|§§2.3,3–3.2/Eqs.8–18/Algorithm 1; §4|작은 법의 행렬곱 후 CRT. GH200/4090/CUDA12.8.61. 작은 문제는 인코딩·복원 비용이 중요하다. 우리925비트 복원에 대한 직접 증명이 아니다.|
|B09 Yuki Uchino 외, **High-Performance and Power-Efficient Emulation of Matrix Multiplication using INT8 Matrix Engines**, SC25 Workshops/ScalAH, pp.1824–1831, [원문](https://arxiv.org/html/2508.03984v2)|§§3–4/Theorem 1/Eqs.1–8/Algorithm 1; §5|RTX5080/A100/GH200/CUDA12.9.86. GEMM 바깥 비용이 상당하다. 몫 선택의 적용 범위는 우리 정수값으로 별도 증명한다.|
|B10 Shun-ichiro Hayashi 외, **DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores: A Base-13 E2M1 Limb Representation**, 2026-08-07 프리프린트, [원문](https://arxiv.org/html/2608.06812v1)|§§III–VII/Lemmas 1–3/§V-B/§VI-D/Table I|RTX PRO6000 Workstation/CUDA12.8. 16384³에서 전체 환산 처리량은 FP4 15.26, INT8 36.39TFLOPS다. FP4의 명목 처리량만 보고 교체할 근거가 없다.|
|B11 Faizan A. Khattak·Mantas Mikaitis, **Accurate Models of NVIDIA Tensor Cores**, ACM TACO 2026, [v4](https://arxiv.org/html/2512.07004v4)|§3, §4.1.8/Tables 3–4, §4.2, §5|RTX PRO6000 포함, 형식별 누산 특성 검증. 국소 FP16 정수 연산은 이 모델과 실제 명령의 범위를 확인해야 한다. 무작위 일치는 전 입력 증명이 아니다.|
|B12 Denghui Lu 외, **EmuGEMM: Fused Tensor Core Kernels for Precision Emulation in Matrix Multiplication**, 2026 프리프린트 v2, [원문](https://arxiv.org/html/2606.25453v2)|§§III–V|조각 교대·온칩 누산·축소 융합의 자원 비용. GH200/B200/CUDA13.1의 WGMMA/tcgen05 실행 경로는 SM120용이 아니다. 레지스터가 부족하면 CRT도 분리한다.|
|B13 Pratyai Mazumder 외, **FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have**, 2026-09-29 프리프린트, [원문](https://arxiv.org/html/2609.37693v1)|§§III-C–F,V–VI,VIII|CRT·누산·마무리 한계를 함께 최적화한다. PRO6000 Server 포함이지만 CUDA13.4.1/cuBLAS13.8.0.4다. 짧은 행렬에서 곱 횟수만 최소화하면 안 된다는 제한을 보존한다.|
|B14 Changbo Chen 외, **Parallel Integer Polynomial Multiplication**, 2016 프리프린트, [원문](https://arxiv.org/html/1612.05778)|§2, 특히 §§2.1–2.4 복원식; §4/Table 2|이변수 자릿수와 순환/음순환 곱을 결합한다. 두 워드 소수·48코어 CilkPlus 구현이며 GPU 대체 성능 근거는 아니다.|
|B15 Yintai Sun 외, **TensorFHE+: Fully Homomorphic Encryption Acceleration Based on Linear Algebra**, IEEE TC 75(2):612–627, 2026-02; 온라인 2025-11-05, [DOI](https://doi.org/10.1109/TC.2025.3629614)|대학 도서관 IEEE PDF. §IV-B–H, pp.617–620/Eqs.3–6/Algorithms 7–15; §§V–VI, pp.620–624/Tables VI–X|BConv는 벡터 연산이며 Tensor Core의 정확한 최종 CRT가 아니다. Table IX에서 메모리/융합만의 개선과 새 축소의 개선을 분리한다. Algo15의 지연 대표값과 정규화 출력을 구분한다.|

## C. GPU 실행·메모리·CPU 분담

|ID·서지와 원문|실제로 확인한 절|현재 작업에 대한 판단|
|---|---|---|
|C01 Abhinav Jangda 외, **A Framework for Fine-Grained Synchronization of Dependent GPU Kernels**, CGO 2024, pp.93–105, [v3](https://arxiv.org/html/2305.13450v3)|§§III–V, Fig.4, §III-B/D, Table IV, §V-D/H|cuSync의 타일별 준비 신호. 기다리는 consumer가 producer 자원을 차지하면 교착할 수 있다. V100/CUDA12.2의 관측된 실행 순서를 보장으로 쓰지 않는다.|
|C02 Muhammad Osama 외, **Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU**, 2023, [긴 저자 원문](https://arxiv.org/html/2301.03598), [PPoPP 포스터](https://doi.org/10.1145/3572848.3577479)|긴 원문의 §§4–6/Algorithm 5/§5.2/Tables 1–2|긴 프리프린트와 3쪽 포스터를 구분한다. A100의32,824개 GEMM 모양. 작업 분할은 중간 저장·합산·캐시 어긋남 비용을 추가하며 NTT는 단순 합산처럼 쪼갤 수 없다.|
|C03 Zheng Zhang 외, **HyTiS: Hybrid Tile Scheduling for GPU GEMM with Enhanced Wave Utilization and Cache Locality**, SC 2025, pp.1604–1618, [원문](https://dl.acm.org/doi/full/10.1145/3712285.3759771)|§§3–5, §3.2/3.3/Algorithm 1, §§5.3–5.6|큰 타일로 가득 찬 실행 묶음을 처리하고 작은 타일로 마지막 빈틈을 줄인다. A100/H100 결과. 균형과 재사용 거리를 함께 보고 작은 타일의 추가 비용도 센다.|
|C04 Guoliang He·Eiko Yoneki, **CuAsmRL: Optimizing GPU SASS Schedules via Deep Reinforcement Learning**, CGO 2025, pp.493–506, [원문](https://arxiv.org/html/2501.08071v1)|§§3–5, pp.4–12, 특히 §5.7.1|A100/ptxas12.2에서 메모리 명령 배치를 바꾼다. 우리 f2에는 이미 독립 Shoup 4개 교대 배치가 있다. 단순 교대 제안은 제외; 남은 실제 대기가 확인될 때만 다른 배치를 검토한다.|
|C05 Xiao Zhang 외, **Hexcute: A Compiler Framework for Automating Layout Synthesis in GPU Programs**, CGO 2026, pp.630–643, [원문](https://arxiv.org/html/2504.16214v3)|§§IV–VII, pp.5–11, §VII-E/Fig.14|producer·consumer 모든 접근의 정렬/명령 조건을 먼저 만족시킨 뒤 bank 충돌을 줄인다. 한쪽 충돌 감소만으로 개선이라 하지 않는다. A100/H100 평가다.|
|C06 Hongzheng Chen 외, **Tawa: Automatic Warp Specialization for Modern GPUs with Asynchronous References**, CGO 2026, pp.255–267, [저자 PDF](https://www.csl.cornell.edu/~zhiruz/pdfs/tawa-cgo2026.pdf)|§§III–V, pp.4–11/Fig.4/§V-E/F|빈 슬롯·게시된 슬롯·빌려 쓰는 슬롯의 소유권을 분리한다. 마지막 소비자가 끝나야 덮어쓸 수 있다. H100/CUDA12.7의 최적 warp 수를 SM120에 복사하지 않는다.|
|C07 Ghassan Shobaki 외, **Instruction Scheduling for the GPU on the GPU**, CGO 2024, pp.435–447, [저자 PDF](https://athena.ecs.csus.edu/~gordonvs/papers/cgo24-paper69b.pdf)|§II-A, §IV, §VI, pp.436–445|RadeonVII/ROCm. 레지스터 할당 구간 안에서 일정을 줄이는 방법이다. 점유율 상승 자체가 속도 개선은 아니다. 27배 수치는 컴파일러 탐색 속도다.|
|C08 Joris van der Hoeven·Grégoire Lecerf, **Implementing number theoretic transforms**, AAECC 온라인 2026-08-05, [저자 PDF(2024-12-16)](https://www.texmacs.org/joris/ntt/ntt.pdf), [DOI](https://doi.org/10.1007/s00200-026-00750-9)|§§3–4, pp.7–16; §5/Tables 2/4/6, pp.17–22|CPU SIMD/FMA 범위 증명과 codelet. 49비트 소수 하나의 N65536에서 변환 내부 SIMD 0.15ms, 배치 SIMD 상각0.16ms다. 배치를 묶으면 무조건 빠르지 않다.|
|C09 Joris van der Hoeven·Marc Mezzarobba, **Multi-limb integer matrix multiplication using AMX and AVX512-IFMA instructions**, HAL-05641903 프리프린트 2026, [HTML](https://www.texmacs.org/joris/amx/amx-v2.html), [PDF](https://www.texmacs.org/joris/amx/amx-v2.pdf)|§2.3 p.4; §§6.1–6.4 pp.13–16/Tables 7–8|HTML 날짜10/9, PDF 날짜9/25를 구분한다. Xeon6538Y+의 밀집 재사용 행렬. 포장·곱·복원·축소 전체를 재야 하며 기존 AMX 실패안을 그대로 재접수할 이유가 아니다.|
|C10 Janghaeng Lee 외, **Transparent CPU-GPU Collaboration for Data-Parallel Kernels on Heterogeneous Systems**, PACT 2013, [저자 PDF](https://cccp.eecs.umich.edu/papers/lee-pact13.pdf)|§III-C pp.6–7; §IV pp.8–9/Figs.7–10|분담은 CPU/GPU의 늦은 완료 시각과 복사·합류 비용을 최소화해야 한다. CPU1이 이미 먼저 끝나면 CPU1만 더 빨라져도 전체는 줄지 않는다.|

## D. 도서관으로 해소한 원문 공백

B15와 A14도 이번에 원문을 확보했다. 아래는 다른 그룹과 중복하지 않는 일곱 편이다.

|ID·서지와 원문|접근·읽은 절|현재 작업에 대한 판단|
|---|---|---|
|D01 Hyunseung Lee·Youngjin Song·Jae W. Lee, **HEMX: Matrix-Engine-Aware NTT and Basis Conversion for RNS-Based FHE on CPUs**, IEEE CAL 선공개 2026-11-12, [DOI](https://doi.org/10.1109/LCA.2026.3753433)|대학 도서관 IEEE 4쪽. §III-A–C pp.2–3; §IV pp.3–4|Xeon6426Y·물리16코어·28비트 법. 온라인 포장·AMX·복원·축소 포함, 정적 준비 제외. 누산 평면 유지와 계수를 열에 둔 배열은 참고하되 우리 AMX 퇴보 원인 진단이 먼저다.|
|D02 Haoqi He 외, **Peregrine: Accelerating TFHE Bootstrapping on GPUs via Multi-Level External Product Co-Design**, HPCA 2026, [DOI](https://doi.org/10.1109/HPCA68181.2026.11408517)|대학 도서관 IEEE 14쪽. §§V–VII pp.5–9; §VIII pp.9–12|4090/CUDA12.3, 보조 A100/H100. 역변환 차원 순서와 상수 전치로 실행 중 전치4→2. 고정 키 재사용·FP16 오차 예산은 정확한 두 변수 곱과 다르다.|
|D03 Junyi Zhang 외, **MNEMOS: A GPU-Based TFHE Acceleration Framework with Memory Access Optimization**, ISCA 2026, pp.1970–1984, [DOI](https://doi.org/10.1109/ISCA66397.2026.00141)|대학 도서관 IEEE 15쪽. §§III–VII, pp.1974–1981|A100/H100·배치4096·N512–2048. 타일별 상수/중간값 유지로 L2→SM 전송을 줄인다. FP64 Tensor Core, 복소수16B swizzle, 오차 예산은 그대로 이식할 수 없다.|
|D04 Zhuoran Ji 외, **Accelerating Number Theoretic Transform with Multi-GPU Systems for Efficient Zero Knowledge Proof** (UniNTT), ASPLOS 2025, pp.1–14, [DOI](https://doi.org/10.1145/3669940.3707241)|공개 ACM 14쪽. §§3–5 pp.4–9; §§6.1–6.5 pp.9–12|행별 근을 바꿔 별도 회전인자 패스를 없앤다. ‘추가 연산 없음’은 전송 없음이 아니다. 4.26배는 두 구현 모두8GPU일 때의 비교이며 단일GPU 대형 다중워드 결과도 우리 한워드 RNS와 다르다.|
|D05 Adam Buran·Kevin Nguyen, **Accelerating Pollard Rho with GPU Field Arithmetic on NVIDIA Blackwell**, ePrint 2026/2469, [정식 서지](https://eprint.iacr.org/2026/2469)|정식 서지 확인 후 공개 미러61쪽. §5.2 p.15; §§7.1–7.2 p.18; §8.2 p.20; §§8.4–8.7 pp.23–27; §§10.3–10.4 pp.34–35; App.A pp.55–56|주제인 GF(2¹³¹)의 carryless 곱은 정수 곱과 다르다. CLMAD는 CUDA13.3/PTX9.3 경계다. 정수 P256/P384의 올림 사슬·교대 측정만 제한적으로 참고한다. 미러와 차단된 정식 PDF의 바이트 동일성은 미확인이다.|
|D06 Xiangkai Yin 외, **TensorNTT: Architecture-Aware Optimizations for Number-Theoretic Transform on Tensor Core Unit**, IEEE BigData 2025, pp.4835–4844; Xplore 추가2026-03-06, [DOI](https://doi.org/10.1109/BigData66926.2025.11402438)|대학 도서관 IEEE 10쪽. §II pp.4836–4837; §III-A–C pp.4837–4841; §IV-A–C pp.4842–4843|논리적 WMMA16×16×16 INT8→INT32는 명시하지만 native MMA·소수·복원·오버플로 증명·CUDA·배치·측정 경계는 미상이다. H100의 N65536 18.71µs를 우리 배치128 전체 곱으로 해석하지 않는다.|
|D07 Huixian Li·Deng Pan·Jinglei Li·Hao Wang, **Parallel Accelerating Number Theoretic Transform for Bootstrapping on a Graphics Processing Unit**, Mathematics 12(3):458, 2024-01-31, [출판 원문](https://www.mdpi.com/2227-7390/12/3/458)|공개 출판사 PDF15쪽. §§2.2.3–2.2.6 pp.8–11; §§2.2.7–2.2.8 pp.11–12; §3 pp.12–13|RTX2080Ti·N1024·Goldilocks 법이다. 행렬식 표현이 Tensor Core 실행을 뜻하지 않는다. 10,000회 반복 평균이며 배치10,000이 아니다. 현재30비트 법에 특수 shift 축소를 복사하지 않는다.|

## 공식 명세 — 논문 수에 넣지 않음

|ID·자료|확인 부분·용도|
|---|---|
|N01 [CUDA C++ Programming Guide 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html)|§3.2.8.6.1–3 PDL, §3.2.8.8.2 이벤트, §5.2.3.1 점유율, §7.29 비동기 복사. PDL의 시작 허용과 데이터 준비·실제 중첩을 구분한다.|
|N02 [Blackwell Tuning Guide 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/blackwell-tuning-guide/index.html)|§§1.4.1–1.4.2. SM100과 SM120 자원을 구분한다. 오래된 표의 모순은 설치된 cuda_occupancy.h와 실제 컴파일로 교차 확인했다.|
|N03 [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html), [8.8](https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html)|cp.async·barrier·matrix load/store·setmaxnreg·tcgen05·timer·새256비트load. PTX 버전과 대상 아키텍처 지원은 별개의 조건이다.|
|N04 [Nsight Compute Profiling Guide 2025.1](https://docs.nvidia.com/nsight-compute/2025.1/ProfilingGuide/index.html)|§2.2.3 재실행, §2.2.6 부하, §2.6.1 직렬화, §2.6.3 캐시. 계측이 따뜻한 PDL 실행을 바꾸므로 계측값과 비계측 전체 시간을 분리한다. 서버 카운터 접근 권한은 미확인이다.|

## 일부만 읽었거나 적용 근거에서 제외한 자료

- Johnson·Frigo, [A Modified Split-Radix FFT With Fewer Arithmetic Operations](https://www.fftw.org/~athena/papers/newsplit-pub.pdf): pp.111–113의 방법·식만 확인. 유한체의 i 곱 비용까지 세면 실수 FFT의 절약률을 옮길 수 없다.
- Ju·Solomonik, [Derivation and Analysis of Fast Bilinear Algorithms for Convolution](https://arxiv.org/abs/1910.13367): 다항식 CRT·쌍선형 분해 방법 확인. GPU 속도 자료로 사용하지 않았다.
- [NTT Mini: Exploring Winograd’s Heuristic for Faster NTT](https://cdn.prod.website-files.com/63970f25aa7b42e284492d52/68418fe101729c59fb8cb1aa_Winograd_fft.pdf): 인수분해·계산 수·시뮬레이션 확인. 날짜와 GPU 평가를 확보하지 못했다.
- Özcan·Tezcan·Savaş의 [WAIFI 2026 장](https://doi.org/10.1007/978-3-032-27574-5_19): 본문 미확보. [정정문](https://doi.org/10.1007/978-3-032-27574-5_25)의 Algorithm 2 목적지 오타만 확인했다.
- [Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks](https://arxiv.org/html/2507.10789v2): §§IV,VI–VII를 읽었으나 GB203 대상과 처리량 단위 불일치 때문에 정량 예측 근거에서 제외했다.
- [Ozaki2.5](https://arxiv.org/html/2609.09095v1), [FHECore](https://arxiv.org/html/2602.22229v2), [다중정밀도 systolic 배열](https://arxiv.org/html/2606.19866v1), [정수 기반 부동소수 행렬곱 오차 분석](https://arxiv.org/pdf/2506.11277v3): 범위만 선별. 상세 방법·실험 확인 수에 넣지 않는다.
- WASP·GhOST·Memento: 하드웨어 변경 제안·초록 선별 단계다. 이 GPU에 배포 가능한 소프트웨어 가속으로 세지 않는다.
- PtNTT·When NTT Meets Karatsuba·split-radix DGT/Kyber: 인용·초록 추적 단계. 전체 구현이나 GPU 실측을 했다고 주장하지 않는다.

## 검색 범위와 재현

검색일은 2026-11-23이다. GPU NTT/불완전 NTT/Winograd/Plantard/Barrett, FHE·ZKP의 행렬 변환, 정확한 INT8·FP16·FP4/Ozaki/CRT, warp 배정·명령 순서·bank 충돌·비동기 복사·타일 일정, CPU AMX/IFMA·CPU/GPU 분담을 검색했다. 제목만 모으지 않고 후속 논문에서 원 논문으로 인용을 추적했다.

주요 추적 경로는 SEED→Alkım→PtNTT, Livesay→Harvey, GPU Plantard→수정 TCHES 원고, HyperDrive→WarpDrive→TensorFHE, CROSS→BAT 원 코드, Ozaki→개선판→Scheme II→FP4/EmuGEMM, cuSync/HyTiS→Stream-K, CuAsmRL→Shobaki, CPU NTT→HEXL이다. 도서관에서는 정확한 제목·DOI와 IEEE 전자자료 목록을 사용했다.

기존 11개 문서의 212개 URL은 논문·코드·문서가 섞인 [검색 시작 목록](data/literature_inventory_20261123.json)이며 원문 논문 수가 아니다. 실제 검색 문자열과 보고서 해시는 [조사 기록](data/literature_review_20261123.json)에 보존한다. 다른 연구를 발견하면 이 목록과 판정을 갱신한다.
