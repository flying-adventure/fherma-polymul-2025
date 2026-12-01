# H0 첫 conv 자원 프로브 — 자원 관문 실패, 전체 연결 보류

2026-11-24. 첫 프로브 한 건만 생성·빌드했다. **conv는 96레지스터지만 32B stack과 spill이 생겨, 사전에 정한 96reg·stack/spill 0 관문을 통과하지 못했다.** 입력·상수·복소 첫 8단계의 로컬 검사는 통과했다. 이 상태로 전체 H0 구현이나 GPU 측정에 들어가지 않고 자료를 고정한다. 속도 예측은 하지 않는다.

기준은 운영 R `07df798f15e4f64431f964e65b5b5a370c061d68`, source SHA `a3284910b4a8091e81b1029e759c6362066c6b5b91e288cc870bd08c5176af10`다. 프로브 source SHA는 `1aa803cf65b464e9802289c3db0aa30374eaae2ffc6e123e248dcd49af663254`이며, `/tmp/fherma-hybrid-conv-probe-20261124`에 고정했다. **전체 곱셈 후보가 아니다.** 유효한 입력점은 `fherma_init`에서 예외로 차단한다. 원본 f2/i1/CRT가 혼합 배열을 소비하는 실행을 허용하지 않는다.

## 1. 실제로 연결한 범위

[고정 H0 명세](hybrid_conv_contract_20261123.md)와 [독립 계약 검토](hybrid_conv_contract_review_20261123.md)를 기준으로 다음을 실제 CUDA/host에 넣었다.

- 입력은 437/437/437/436bit의 부호 있는 자릿수다. 시작 word 0/13/27/40, 시작 bit 0/21/10/31을 사용한다. d0의 마지막 빈 word는 global word54를 읽어 전체 부호를 보존하며, d3의 word55는 mask로 지운다. loader와 초기 compute-loader 모두 바꿨다.
- 원래 payload는 제자리에 mask하고 byte61/62/63에 자기 부호·이전 자릿수 부호·d0의 전체 부호를 넣는다. 두 width16 그룹의 32lane 전체가 두 입력 shuffle을 실행한다. 이 프로브는 앞서 만든 XOR 부호 축소와 결합하지 않았다.
- 정확 경로는 기존 소수 목록의 앞 30개를 사용한다. host의 payload 가중치는 `2^(8k−shift)`, 부호 가중치는 `−2^width`, 이전 부호는 1, d0 전체 부호는 9699327이다. B에만 `R·N^-1·(M30/p)^-1 mod p`를 곱한다. P30/P31의 INT8 가중치는 0이다.
- q7의 t2/t3 lane이 같은 복소 원소의 실수/허수를 갖는다. 정수 MMA에는 32lane 전체가 참여하고, 결과 뒤에서 guide lane만 입력 양자화 값으로 대체한다. P28/P29 때문에 q7의 정수 처리도 남는다.
- guide 입력은 큰 정수를 직접 FP32로 바꾸지 않는다. 실제 두 word 추출로 **2^-24 고정격자 half-up**을 구한 뒤, A는 `qi·2^-24`, B는 `qi·2^-40`으로 만든다. `|qi|≤2^23`이라 정수→float와 이 배율은 정확하다. guide에는 모듈러 gb나 REDC를 적용하지 않는다.
- full-N 홀수근 CT의 첫 8단계를 넣었다. 첫 단계의 `i` 회전도 실제로 계산한다. 재구성한 임의 삼각함수 표를 쓰지 않고 인증된 `phase[bitreverse16(k)]`의 비트를 기존 T0/T4 배열에 복사한다. 회전표 원본 SHA는 `f1f76ba5cc613e8fd6819996caf9e53db0cc88de492dc2194a08e0ec8712d545`다.
- 복소 곱은 성분 쌍당 RN 곱 4회·합차 2회이고, butterfly의 나머지 합차 4회도 RN이다. guide component 교환은 XOR1, mask `0xCCCCCCCC`이다. 공통 matrix 전치와 pair barrier는 guide 분기 밖에 유지했다. 마지막 gather 뒤에는 P30/P31 모두 저장한다.

나머지 네 계산 커널의 본문과 raw 기계어는 R과 같다. 따라서 guide의 뒤 8단계·자릿수 곱·역변환·허수 수명·M30의 정확한 몫 보정은 아직 연결되지 않았다. 기존 코드의 전체 파이프라인 설명이나 옛 byte-window 주석은 이 프로브의 동작 계약으로 사용하지 않는다.

## 2. RN·FTZ와 참여 범위

원본 CMake의 `--use_fast_math`를 그대로 두면 guide 오차 계약을 자동으로 얻지 못한다. 다른 네 커널의 기계어를 보존하기 위해 빌드 옵션은 유지하고, guide에만 `add/sub/mul.rn.f32`를 명시적으로 사용했다.

native에서 guide의 **FADD 504개·FMUL 268개에는 FTZ가 없다.** 기존 정수 `cv_mod`의 FFMA.FTZ 16개와 invp 배율의 FMUL.FTZ 1개는 그대로다. guide 연산을 FMA로 합치지 않았다. 이것은 현재 첫 8단계의 실제 명령 확인이며, 미구현 전체 H0의 오류 그래프를 인증한 것은 아니다.

PTX에는 guide XOR1 shuffle 64개가 있고, 각 참여 mask가 `0xCCCCCCCC`다. native에는 128개가 있다. 두 수는 서로 다른 정적 표현의 개수이며 동적 호출 횟수가 아니다. native의 공통 IMMA 32개·LDSM 20개·STSM 16개는 R과 같다. PTX에서 이 matrix intrinsic들은 개별 lane predicate 없이 나오고, 소스의 guide 분기는 MMA 뒤에 있다. 기존 64thread pair barrier, full/empty mbarrier, PDL wait와 공유 배열의 재사용 순서를 유지했다. GPU 실행 순서 자체를 검증한 것은 아니다.

## 3. 실제 자원과 명령

Docker `fherma-cuda-cmake:12.8.1`에서 sm_120a native와 compute_120 PTX를 같은 실행파일에 링크했다. CMake 변경은 없다.

| 항목 | R | H0 conv 프로브 |
|---|---:|---:|
| conv 레지스터 | 96 | 96 |
| stack | 0B | **32B** |
| ptxas spill stores / loads | 0 / 0B | **44 / 40B** |
| dynamic shared | 98,304B | 98,304B |
| static shared/driver | 1,056B | 1,056B |
| native non-NOP | 1,498 | **5,567** |
| IMMA | 32 | 32 |
| LDSM / STSM | 20 / 16 | 20 / 16 |
| SHFL.IDX | 0 | 192 |
| SHFL.BFLY | 0 | 128 |
| LDL + LDL.LU / STL | 0 / 0 | 9+1 / 11 |

`cuobjdump`의 `LOCAL:0`만 보고 spill이 없다고 판정하면 안 된다. 같은 결과에 STACK32가 있고 ptxas와 실제 LDL/STL이 spill을 확인한다. 44/40B는 정적 컴파일 보고값이며 배치의 실제 바이트 수나 시간으로 환산하지 않는다. non-NOP도 모든 분기·컴파일러 코드 복제를 포함한 정적 수치다.

다른 네 커널은 R과 raw 동일하며 자원도 f2 123reg, i1 80reg, CRT8 124reg, fallback CRT 122reg·stack0 그대로다.

## 4. 추가·제거 작업 장부

정확 소수가 31→30개여도 `nq=8`, `nj=16`, 곱당 16,384 quad-job이 유지된다. q7의 P28/P29 때문에 **공통 MMA와 정수 변환의 warp 발행을 제거하지 못한다.** P30 lane 하나의 정수 산술을 없앤 것을 conv 명령 절약으로 세지 않는다. [별도 비용 감사](hybrid_cost_gate_20261124.md)도 같은 조건을 확인했다.

| 작업 | 현재 프로브의 변화 |
|---|---|
| 공통 INT8 MMA | 곱당 1,048,576 warp 명령의 소스상 호출 수 유지 |
| 복소 첫 8단계 | 곱당 2,097,152 butterfly 추가 |
| 복소 성분 교환 | 소스 모형상 곱당 262,144 warp shuffle 호출 추가 |
| 입력 부호 추출 | 소스 모형상 곱당 524,288 warp shuffle 호출 추가 |
| guide 입력 shared 읽기 | 곱당 8MiB, 128곱에서 논리 1GiB 추가 |
| conv 출력 저장 | 활성 plane 31→32로 곱당 2MiB, 128곱에서 논리 256MiB 추가 |
| T0/T4 용량·공통 전치 | 기존 용량·배치 유지 |
| 복원에서 줄어드는 일 | 현재 프로브에는 구현되지 않음 |

이 첫 구현은 두 성분 모두에서 두 volatile shared load와 입력 배율을 계산한다. 허수 입력은 최종적으로 0이지만 이 중복 추출을 제거한 후속 프로브를 만들지 않았다. 따라서 shared 읽기 장부에는 그 중복을 포함한다. 논리 shared/출력 바이트를 DRAM 전송량이나 속도로 읽지 않는다.

전체 H0의 CRT는 계약상 256→243 MMA 조각이지만, 별도 감사에서 기존 R 배정의 LDS64 160개와 가장 많은 warp 묶음의 MMA 64개는 그대로였다. 이 장점만으로 지금 확인한 conv 비용을 상쇄한다고 주장할 근거가 없다. 현재 자원 실패를 고정하고 전체 연결을 보류한다. 이것은 이 구현의 판정이며 모든 혼합 정수/복소 설계가 불가능하다는 뜻은 아니다.

## 5. 로컬 정확성 검사

실제 생성 소스에서 host 상수 생성과 입력·양자화·`cv_mod`·복소 butterfly helper를 추출했다. shuffle과 shared 읽기는 명시적 CPU 모형으로 대체했고, RN 연산은 contraction 없는 FP32로 실행했다. ASan/UBSan을 통과했다.

| 검사 | 결과 |
|---|---:|
| 입력 | 3,141개 |
| basis | 전체 1,747bit |
| 반올림 경계 ±1 / sticky 쌍 | 84개 / 140쌍 |
| guard | word55=`0xdeadbeef` 보존 후 mask·주소 확인 |
| host 가중치 실제 byte 복원 | 16,384개 일치 |
| packed-input 나머지·실제 cv_mod | 각각 753,840개 일치 |
| INT8 각 byte 합 | 실제 검사 모두 `2^22` 미만 |
| guide 양자화·정확 배율 | 25,128개 일치 |
| 회전표·T0/T4 load 사본 | 4,862항 일치 |
| 실제 복소 helper 첫 8단계 | 4,096 complex 출력 bit 일치 |
| 그중 실제 packed-input부터 직접 연결 | 2,048 complex 출력 bit 일치 |

작은 비영 입력이 0으로 양자화되는 사례도 검사했다. 이는 상대오차 모형을 쓰는 근거가 아니라, 고정격자의 절대오차 `2^-25` 계약 안에 있다는 뜻이다. 생략된 이전 자릿수 부호·d0 보정의 작은 입력 오차는 기존 계약의 별도 항이다. 초기 비영 A/B 배율은 normal 범위다.

8단계의 독립 CT 기준에는 물리 출력행 `phi(m)`를 적용해 비교했다. 실제 전치의 주소 모형은 고정 계약에서 재사용했고, 실제 scalar helper와 host 표를 새로 대조했다. GPU 정답·GPU 실행 순서·전체 16단계 오류 그래프·전체 복원·속도는 아직 검증하지 않았다.

## 6. 고정 자료와 재현

- 생성기: `work/hybrid_guide/conv_probe_generate.py`
- 검사기: `work/hybrid_guide/conv_probe_verify.py`
- 종합 원자료: [JSON](data/hybrid_conv_probe_20261124.json)
- 빌드·기계어: `/tmp/fherma-hybrid-conv-probe-20261124/{build.log,sass.txt,ptx.txt,resources.txt,native.json}`
- 실제 host 추출·검사: 같은 artifact의 `host/{actual.cpp,tables.bin,compile.log,run.log}`와 `verification.json`

```sh
python3 work/hybrid_guide/conv_probe_generate.py generate
python3 work/hybrid_guide/conv_probe_generate.py build
/tmp/fherma-hybrid-numeric-env/bin/python -B work/hybrid_guide/conv_probe_verify.py
```

생성 source·바이너리·표·스크립트·기준 명세의 SHA는 JSON에 고정했다. 이번 작업에서는 한 CUDA 프로브만 빌드했다. 추가 변형, 전체 H0 구현, 서버 접수, 커밋·푸시, 순위표 등록은 하지 않았다.
