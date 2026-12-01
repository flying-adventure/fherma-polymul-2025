# 조사 5차: GPU 클럭이 온도·전력·부하 이력에 반응하는 방식

2026-11-21 저녁. 구조 변경 두 건(k_cvs, k_icrt)이 관문에서 떨어진 뒤, 그날 유일하게 효과가 난 예열 강도 조절(−0.16 ms)의 원리를 찾으려고 한 조사다. 에이전트 3개가 각각 온도, 전력 한도, 부하 이력을 맡았다. 아래에서 "출처가 말한 것"과 "우리 추정"을 나눠 적는다.

용어:

- **SM 클럭**: GPU 계산 코어가 1초에 몇 번 박자를 치는지(MHz). 높을수록 같은 일을 빨리 끝낸다. 이 카드의 최대는 2430 MHz다.
- **전력 한도(power cap)**: 카드가 쓰는 평균 전력을 600 W 아래로 묶는 장치. 넘으면 클럭을 내린다.
- **NVML**: 엔비디아가 제공하는 GPU 상태 조회 라이브러리. 온도, 전력, 클럭을 읽을 수 있다.
- **누설 전류(leakage)**: 트랜지스터가 일하지 않아도 새는 전류. 칩이 뜨거울수록 커진다.

## 1. 출처가 말한 것

### 온도와 클럭

| 내용 | 출처 | 신뢰도 |
|---|---|---|
| 예전 GeForce(GPU Boost 3.0 이후)는 온도가 오르면 클럭을 계단식으로 내린다. Pascal은 13 MHz 계단, Ampere(RTX 3080)는 5°C마다 15 MHz(70, 75, 80°C 부근). 어느 온도에서든 차가울수록 클럭이 높다 | [TechPowerUp GTX 1080](https://www.techpowerup.com/review/nvidia-geforce-gtx-1080/29.html), [TechPowerUp RTX 3080 FE](https://www.techpowerup.com/review/nvidia-geforce-rtx-3080-founders-edition/39.html) | 높음 |
| 전압-주파수 곡선의 각 점에 필요한 전압이 온도의 함수다. 칩 안 펌웨어가 온도를 약 200 ms마다 읽고, 정해진 폭 이상 바뀌면 곡선을 다시 계산한다 | [Igor's Lab (1)](https://igorslab.de/en/various-binnings-in-nvidias-geforce-rtx-4070-msrp-cards-with-unintended-oc-feature-and-the-technical-background/2/), [Igor's Lab (2)](https://igorslab.de/en/the-secret-behind-nvidias-sophisticated-telemetry-the-role-of-buckets-speedo-and-continuous-virtual-binning-cvb/2/) (2차 자료, 엔비디아 1차 자료는 못 찾음) | 중간 |
| 뜨거운 칩은 누설 전류가 커서, 전력 한도에 걸린 상태에서 유지할 수 있는 클럭이 내려간다. 열 스로틀(약 85°C)보다 훨씬 낮은 온도에서도 그렇다 | [NVIDIA TensorRT 문서](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html), [GTC 2019 벤치마크 발표](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9956-best-practices-when-benchmarking-cuda-applications_V2.pdf) (RTX 4000이 66→76°C에서 1575→1410 MHz) | 높음 |
| RTX 5080도 카드가 데워지면 클럭이 조금 내려간다(2760 → 평균 2724 MHz) | [hwcooling.net](https://www.hwcooling.net/en/geforce-rtx-3080-vs-rtx-5080-thermals-normal-or-overheating/8/) | 중간 |
| 차가운 칩이 오히려 느린 현상(temperature inversion)은 반도체 일반론에만 있다. 낮은 전압에서는 트랜지스터가 뜨거울 때 더 빠르다. 엔비디아 GPU에서 이 현상을 다룬 자료는 없다 | [AMD 특허 US10649514](https://patents.google.com/patent/US10649514) | 낮음 |

### 전력 한도

| 내용 | 출처 | 신뢰도 |
|---|---|---|
| 전력 한도는 **평균** 전력에 작동한다. 커널 사이에 쉬는 틈이 있으면 클럭이 덜 눌리고, 틈 없이 돌면 클럭이 내려간다. 즉시 자르는 장치가 아니라 넘친 것을 본 뒤에 내리는 되먹임 제어다 | [NVIDIA TensorRT 문서](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html), [NVML 클럭 이벤트 이유](https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlClocksEventReasons.html), [nvidia-smi 설명서](https://docs.nvidia.com/deploy/nvidia-smi/index.html) | 높음 |
| 전력 측정값은 수십 ms ~ 1초 평균이다(A100/H100은 25 ms 평균을 100 ms마다, Ampere 이후 `power.draw`는 1초 평균). 11 ms 배치보다 훨씬 길다 | [Yang 외, arXiv 2312.02741](https://arxiv.org/html/2312.02741v3) | 중간 |
| 클럭을 바꾸는 데 걸리는 시간: A100 평균 5~16 ms, GH200 최대 477 ms, Quadro RTX 6000 최대 350 ms, Ada L4/L40S는 0.1~4 ms에 15 MHz 계단 | [arXiv 2502.20075](https://arxiv.org/html/2502.20075v1) | 높음 |
| 짧은 순간에는 정격을 넘는 전력이 허용된다. RTX 5090 실측: 1 ms 미만 901 W, 5~10 ms 738 W, 10~20 ms 627 W | [Igor's Lab PCIe CEM 5.0](https://www.igorslab.de/en/nvidias-and-amds-claims-to-the-pci-sig-for-the-new-600-watt-card-limits-allowed-exceeding-and-load-peaks-exclusive/2/) | 중간 |
| Blackwell(GB202)은 클럭 구조를 새로 짜서 클럭 전환이 "1000배 빨라졌다". 짧게 쉬는 틈에도 절전 상태로 들어가고, **그렇게 아낀 전력만큼 일하는 구간에서 더 높은 클럭으로 올라갈 수 있다**고 설명한다 | [NVIDIA RTX Blackwell PRO 백서](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf) | 높음 |
| 입력 값에 따라 전력이 달라진다. 0으로 채운 데이터는 비트가 덜 뒤집혀 전력을 덜 쓴다 | NVIDIA TensorRT 문서, [CUTLASS 측정 지침](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html) | 높음 |

### 부하 이력과 성능 상태

| 내용 | 출처 | 신뢰도 |
|---|---|---|
| 드라이버는 최근 1초의 사용률을 보고 성능 단계(P-state)를 올리고 내리는 문턱값을 갖는다. NVML로 읽을 수 있다(`nvmlDeviceGetDynamicPstatesInfo`). "낮은 사용률" 정책 카운터(`NVML_FI_DEV_PERF_POLICY_LOW_UTILIZATION`)도 있다 | [NVML 구조체 문서](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlGpuDynamicPstatesInfo__t.html), [NVML 필드 목록](https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlFieldValueEnums.html) | 중간 |
| 벤치마크 지침: 전력 한도가 있으면 전력이 안정될 때까지 예열하고 잰다. 클럭은 처음 3초쯤 흔들린다 | CUTLASS 측정 지침, [NVBench](https://github.com/NVIDIA/nvbench/blob/main/docs/cli_help.md) | 높음 |
| 권한 없는 프로세스도 NVML로 읽을 수 있는 것: 클럭을 누른 이유, 정책별 누적 시간 카운터(전력·열·보드 한도·낮은 사용률·신뢰성), 순간/평균 전력, 온도, P-state | NVML 필드 목록 | 높음 |
| RTX PRO 6000 Blackwell 일부 카드에서 전력 측정값이 실제보다 높게 읽혀 차가운데도 전력 한도에 걸리고, 몇 주에 걸쳐 클럭이 내려갔다는 사용자 보고가 있다(엔비디아 확인 없음) | [NVIDIA 포럼 (1)](https://forums.developer.nvidia.com/t/pro-6000-blackwell-ws-sw-power-cap-600-mhz-600-w-35-c-fix-or-rma/376937), [NVIDIA 포럼 (2)](https://forums.developer.nvidia.com/t/blackwell-pro-6000-mhz-degrading/355157?page=2) | 낮음 |

### 찾지 못한 것

- Blackwell·RTX PRO 6000 Server Edition의 온도 계단 표(어느 온도에서 클럭이 얼마 내려가는지).
- 전력 한도 제어기의 평균 구간·반응 시간.
- "약한 부하 뒤의 배치가 쉬던 GPU의 배치보다 느리다"는 현상을 다룬 자료.
- 차가운 칩에서 클럭이 낮아지는 현상을 다룬 엔비디아 자료.

## 2. 우리 측정과 맞춰 본 해석 (추정)

| 우리가 본 것 | 해석 | 근거의 세기 |
|---|---|---|
| 쉬지 않고 돌리면 12.2 ms(2175 MHz, 이유 = SW power cap), 82 ms 쉰 뒤 첫 배치는 11.44 ms | 평균 전력 한도. 제어기 반응이 50~200 ms라 11 ms 배치 안에서는 클럭을 내리지 못한다 | 출처와 일치 |
| 예열 100%(69~70°C)에서 11.31 → 11.41 ms로 느려짐, 50%(54°C)에서 11.20 ms | 온도가 오르면 클럭 계단이 내려가거나 누설 전류가 는다. 16°C에 1.9%이면 15 MHz 계단 3개쯤이다 | 출처와 일치 |
| 처음 20초를 100%로 달구면 80초 뒤까지 0.07 ms 느림 | 방열판이 식는 데 수십 초가 걸려 칩이 한두 계단 더 뜨겁게 남는다 | 추정 |
| 25% 부하(45°C)나 잠자는 커널(37°C) 뒤에는 12.1 ms, 아무것도 안 돌린 GPU(36°C)는 11.78 ms | **문서로 설명되지 않는다.** 후보 둘: (가) 최근 사용률을 보는 성능 정책이 약한 부하에서 낮은 동작점을 고른다, (나) 약 48~52°C 아래에서는 클럭 상한이 낮다(차가울 때 전압이 더 필요) | 미확인 |
| 실행 기록의 최대 클럭이 2430 → 2422 MHz로 바뀌고 같은 코드가 0.17 ms 느려짐 | NVML 문서가 말하는 "몇 MHz 차이" 범위라 이것만으로는 1.5% 차이를 설명하지 못한다. 흡기 온도나 전력 측정값 변화가 남는 후보다 | 미확인 |

## 3. 확인하려고 만든 측정 (`diag-state`)

조사에서 나온 예측을 서버에서 직접 확인한다. 케이스마다 온도, 배치 중 SM 클럭(네 구간), 시간을 적고, NVML의 정책 카운터(전력 74, 열 75, 보드 한도 77, 낮은 사용률 78, 신뢰성 79)가 예열 구간과 배치 구간에서 얼마나 올랐는지 본다.

| 예측 | 확인 방법 |
|---|---|
| 배치 시간은 예열 전력이 아니라 배치 시작 때의 칩 온도를 따른다 | 예열 방식이 다른 실행들의 (온도, 시간) 점이 한 곡선에 놓이는지 |
| 가장 빠른 온도 구간이 있다(추정 52~56°C) | 달군 뒤 예열을 끈 실행(`st-pre`)에서 식어 가는 동안의 시간 변화 |
| 약한 부하의 느림이 "낮은 사용률" 정책 때문이면 78번 카운터가 오른다 | `st-d25`의 카운터 |
| 배치 구간에서는 전력 한도 카운터(74)가 거의 오르지 않는다 | 모든 실행의 배치 구간 값 |
| 한 번 빠른 상태가 되면 약한 부하로도 유지되는지 | `st-h7d25`(7초 달군 뒤 25% 부하) |

결과는 `docs/experiment_log.md`에 적는다.
