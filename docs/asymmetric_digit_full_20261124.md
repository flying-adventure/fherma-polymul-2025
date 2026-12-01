# D3 전체 연결: 입력2·Q48·마지막 출력 채널 생략

**전체 D3 로컬 후보가 native 빌드와 실제 host/helper·작은 공간곱·poison·주소 검사를 통과했다.** 정확한 437/437/437/436비트 입력, 기존 M31 정규화, Q48/37비트 몫을 연결했고 마지막 출력 d3/P30만 계산·역변환·저장·CRT 복사에서 생략한다. GPU 전체 정답·속도는 아직 검증하지 않았다. 독립 검토는 별도 문서로 연결하며 이 구현자 보고서를 그 검토로 대신하지 않는다.

## 1. 고정 대상

| 대상 | 고정 값 |
|---|---|
| 기준 R | `07df798f15e4f64431f964e65b5b5a370c061d68` |
| 입력2 소스 | `491b1fe3a9e30314fd7b0cdfe5b6a34d7d03a185fe857e209295a3bf2893b977` |
| Q48 프로브 소스 | `9e3433fc1819ebb3cef83954ab17f8ecbab0528f70764bc0752419bbc3a083ba` |
| 전체 D3 소스 | `28aaec06466f04c0f2cd9f88990e962261e8168efbc9457590603634466ea217` |
| 전체 실행 파일 | `7705ad3acbd53477412179e487c5a315825d10bcb45e9e93ede53593d9453393` |
| 산출물 | `/tmp/fherma-asymmetric-full-20261124` |

생성기는 [`full_generate.py`](../work/asymmetric_digit/full_generate.py), 검증기는 [`full_verify.py`](../work/asymmetric_digit/full_verify.py), 원자료는 [`asymmetric_digit_full_20261124.json`](data/asymmetric_digit_full_20261124.json)이다. 입력2의 최종 독립 JSON `a3566155612858e1dd7693f83e9a42b9117cd23ecc8e2c1a9acecf3da1ce9053`과 두 부모 소스를 생성 전에 확인한다. 입력2의 검토 통과 및 root의 전체 연결 통지를 받은 뒤 구현했다.

수학·전 입력 범위는 [D3 계약](asymmetric_digit_contract_20261123.md), 실제 Q48 저장·ring 수명과 비용은 [Q48 통합 관문](asymmetric_digit_q48_integration_20261123.md), 입력은 [입력2 문서](asymmetric_digit_masked_input_20261123.md)에 연결한다. 소스에 남은 예전 바이트 창·기본 기다림에 대한 주석보다 여기의 고정 설정과 실제 코드가 우선한다.

## 2. 정확한 전체 계산 계약

`q=2^1747−9699327`, `N=65536`, `Y=2^437`, `γ=2·9699327=19398654`다. 입력은 정확히 `A0+A1Y+A2Y²+A3Y³`로 표현한다. 앞의 세 자릿수는 437비트, 마지막은 436비트다.

입력2는 word 시작 `[0,13,27,40]`, shift `[0,21,10,31]`을 사용한다. raw word에 경계 mask만 씌워 물리 행에 `Dd<<shift`를 남기고, 실제 host의 64byte 가중치 `2^(8k−shift) mod p`가 이동을 상쇄한다. d3 word14의 global word54 하위19비트는 유효하다. word15가 읽는 guard word55는 mask0이므로 값이 소거된다. 정상 loader와 cold fill 모두 같은 처리를 유지한다.

31개 기존 소수와 다음 B 배율은 그대로다.

```
M31 = ∏(P=0..30) pP
gbP = 2^32 · N^-1 · (M31/pP)^-1 mod pP
```

점별 곱은 `Ck=Σ(i+j=k) AiBj + γ·Σ(i+j=k+4) AiBj`다. REDC가 2^-32를 적용하고 무정규화 역변환이 N을 곱하므로 최종 y는 `Ck·(M31/pP)^-1 mod pP`다. d3/P<30에 별도 p30 Shoup를 넣지 않는다.

d3 복원은 기존 y31과 기존 E31을 유지하는 **경로 B**다.

```
M30 = M31/p30
T = Σ(P<30) yP·(M31/pP)
k = round(p30·Σ(P<30) yP/pP)
C3 = T − k·M30
```

Q48의 30개 상수 `RN_even(p30·2^48/p)`와 정확한 96비트 누산을 사용한다. 몫은 37비트, 보수는 `2^37−1−k`다. 기존 계약의 전 입력 상한은 `H3/M30<0.005568`, Q48 오차는 0.000224052 미만이다. 새 입력 폭이 이 상한을 성립시키며 예전 바이트 창에는 그대로 적용할 수 없다.

d3/P30 물리 row94에는 보수의 low32, row95 byte0과 row127 byte2에는 high5를 쓴다. row95/127의 나머지 작성자와 충돌하지 않도록 실제 u16/u8 저장을 유지한다. G3만 M30 기저로 바꾸고 Cfix도 37비트 보정에 맞춘다. E/G 또는 2의 거듭제곱만 따로 바꾸는 조합은 사용하지 않는다.

## 3. 생략하는 범위와 유지하는 범위

`d3_keep_output(P,d) = P!=30 || d!=3` 하나로 출력 생략을 제한했다.

| 위치 | 변경 | 유지 |
|---|---|---|
| conv | 입력2와 완전히 동일 | 모든 소수·A/B 네 자릿수·정방향 첫8단계 |
| f2 정방향 | 변경 없음 | A3/B3의 나머지8단계, staged load, A 재사용 보호 |
| f2 점별 곱 | P30의 k3 곱과 비틀지 않은 b3 csub 생략 | a3와 γb3는 c0..2에 필요하므로 유지 |
| f2 역방향 | P30/k3의 inv_a·inv_b·store 생략 | 모든 CTA 공통 xbar와 나머지 출력 |
| i1 | pdl_trigger 이후 P30의 warp3/7만 종료 | 다른 warp·각자의 shared slice·동기화 |
| CRT | d3/P30 copy와 discard 생략 | Q48 row94 작성, 기존 GEMM·reduce·세 ring |

곱 하나에서 생략되는 값은 점별 64비트 곱 262,144개, REDC 65,536개, b3 csub 65,536개, 출력 csub 65,536개, 역변환 butterfly 524,288개다. f2 저장·i1 읽기·i1 저장·CRT 복사 각각 65,536word가 사라져 논리 payload는 합계1MiB/쌍이다. 128쌍에서는128MiB다. 실제 DRAM 트래픽이나 시간 측정값이 아니다.

반대로 Q48은 매 계수30항을 계산하며 31소수·CTA grid·작업 배열 할당·CRT MMA256과 A LDS.64 160은 그대로다. warp1의 다른 절반 d1은 기존 FP32 rank를 계속 발행한다. 따라서 d3가 half-warp라는 이유로 Q48 명령 비용을 절반으로 계산하거나 입력/역변환 절약만으로 전체 이득을 예측하지 않는다.

## 4. 동기화와 fallback 차단

f2에서 pointwise 앞의 모든 코드가 입력2와 byte 단위로 같다. A3/B3를 포함한 모든 정방향과 late trigger가 그대로다. `xbar()` 호출4곳과 최초 표 준비 장벽을 유지하여 runtime CTA 장벽5개를 통과한다. inv_a 생략 조건은 P와 k에만 의존해 CTA 전체에 같고, 내부 warp collective의 일부 lane만 빠지는 구조가 아니다.

i1은 모든 thread의 `pdl_trigger()` 뒤, twiddle/data 읽기 전에 P30/d3만 종료한다. 해당 warp는 다른 warp와 shared slice를 공유하지 않고 i1에는 CTA 장벽이 없다. 원래 grid와 graph 간선은 유지한다. 실제 기본 설정은 **F2_LATE_TRIG=1, CV_F2WAIT=1**이다. late trigger가 있으므로 conv의 기존 wait도 없다고 잘못 설명하지 않는다. 이번 후보는 둘을 모두 보존한다.

CRT의 cp.async 완료→rank→GEMM→ring 재사용 순서와 반복문·장벽은 Q48 프로브와 같다. copy는 타일당496→492개이며 7,872B를 채운다. rank는224B를 추가 작성한다. byte 소유권 검사에서 작성자 중복0, copy/rank 겹침0, 비제로 B가 읽는 미정의 A byte0을 확인했다. row94의 오래된 전역 데이터는 복사되지 않고 새 보수가 덮는다.

fallback `k_crt`는 이 혼합 rank를 구현하지 않았다. 이를 정상 호출 가능 상태로 두지 않는다.

- `FHERMA_MODE==0`을 실제 소스의 static_assert로 강제한다. 같은 gate를 추출한 compile 검사에서 mode0은 통과, mode2는 지정 오류로 거부된다.
- `fherma_init` 시작에서 `FHERMA_CRT8=0` 또는 atoi 결과0을 할당 전에 거부한다. 실제 State 설정 뒤에도 CRT8 필수 조건을 다시 검사한다.
- 고정 q의55개 word를 할당 전에 검사한다. 다른 q에 이 인증을 무단 적용하지 않는다.
- 정상 `build_graph`·예열은 기존 prod 경로와 CRT8 선택을 유지한다. 미지원 진단 mode의 임의 kernel 조합은 이 후보의 실행 범위가 아니다.

실제 init guard에서 잘못된 CRT8 값2종과 q word변이3종, 총5개 거부를 확인했다. k_crt는 링크에 남지만 정상·예열·기본 직접 실행은 CRT8만 선택한다.

## 5. native 빌드와 자원

CUDA 12.8.1로 native sm_120a와 compute120 PTX의 최종 링크를 완료했다. 비교 수치는 NOP를 제외하고 `@!UPn` uniform predicate도 포함한다.

| 커널 | 입력2 → 전체 D3 레지스터 | stack/local | 정적 명령 입력2 → D3 |
|---|---:|---:|---:|
| conv | 96 → 96 | 0/0 | 1,538 → 1,538 |
| f2 | 123 → 127 | 0/0 | 3,671 → 3,789 |
| i1 | 80 → 80 | 0/0 | 371 → 374 |
| CRT8 | 124 → 120 | 0/0 | 3,200 → 3,664 |

conv는 검증된 입력2와, CRT8은 검증된 Q48 통합 프로브와 raw 기계어가 같다. 비활성 fallback k_crt도 원판과 같다. f2의 일반 레지스터4개 증가가 128개 관문을 넘지 않았고 spill은 없다. 기존 dynamic/static shared 크기도 유지한다. 실제 상주·스케줄이나 GPU 시간은 측정하지 않았다.

P30에서 일을 생략해도 다른 소수와 공통인 조건 검사·분기 코드가 생겨 f2의 전체 정적 명령은118개 늘었다. CRT Q48도464개 늘었다. 동적 실행 빈도와 전체 pipeline 효과를 GPU에서 확인하기 전에는 정적 수를 속도 예측으로 바꾸지 않는다.

## 6. 실제 host/helper와 전체 작은 공간곱

검증기는 실제 통합 소스에서 host 초기화 본문, 입력 mask, cv_mod, csub/Shoup/REDC, pointwise 본문, Q48 asm와 vsum을 추출한다. Q48 asm는 carry 의미를 보존한 CPU 코드로 번역한다. 입력2의 고정 추출 driver SHA를 확인한 뒤 통합 초기화 전체로 교체하며, 원본 파일은 수정하지 않는다. C++ 실행에는 ASan/UBSan·명시적 RN 환경을 사용했다.

| 검사 | 결과 |
|---|---:|
| 실제 host scalar 입력 계수 | 16,384개 일치 |
| 기존 M31 gb·γ·소수 | 31개 모두 독립 정수식과 일치 |
| Q48 상수 | 30개 일치 |
| 혼합 CRT packed B | 114,688B 전체가 고정 경로B 표와 동일 |
| 실제 pointwise 경계 출력 | 503,808개 정답·`<2p` 통과 |
| 생략 pointwise poison | 4,096개 그대로 유지 |
| 전체 작은 공간곱의 실제 입력 나머지 | 63,488개 |
| 작은 공간곱의 역변환 후 살아 있는 나머지 | 31,488개 |
| 작은 공간곱 | 길이16 × 16쌍, 독립 큰정수 계수256개 |
| 두 poison·실행 순서를 거친 최종 CRT 복원 | 512개 일치 |
| 생략 f2 저장·i1 읽기·i1 저장 주소 | 각65,536개 전수, 중복·누락0 |

공간 변환은 GPU NTT를 실행한 것이 아니다. `X^(65536/16)`의 부분환에 길이16 입력을 넣고 실제 host의 NTT root로 정확한 scalar 변환을 계산했다. 이 경우16개 주파수가 N/16번 반복되므로 무정규화 역변환에 그 반복 인자를 적용한다. **실제 생산 코드의 gb에는 1/N이 그대로 들어 있으며 시험을 위해 1/16으로 바꾸지 않았다.** 직접 큰정수 negacyclic 곱을 독립 정답으로 사용한다. 이 모형으로 입력 분해·γ 곱·REDC·N 정규화·M31/M30·Q48·CRT의 연결을 검사한다.

입력에는0, q−1, 단위 impulse, negacyclic 경계 wrap, 자릿수 경계 single bit, A3B3 wrap과 무작위 값이 들어간다. 잘린 d3/P30 역변환 결과는 poison으로 남긴다. 서로 다른 poison으로 shared의 미작성 영역을 채우고 vsum 실행 순서도 뒤집은 뒤, 실제 표를 쓰는 R의 검증된 MMA lane/최종 축약 모형에서 같은 결과를 얻었다. 모호한 몫 보정238회·긴 올림2회·최종 보정142회도 해당 시험에서 실행됐다.

기존 CRT reduce와 c8_carry14는 Q48 프로브와 소스가 같고, Q48 CRT 전체는 raw 기계어도 같다. 이번의 CPU 최종 축약은 기존 검증된 lane/reduction 모형을 재사용한 것이며 새 GPU carry 실행이나 GPU race 검사를 했다고 표현하지 않는다. 전 입력 크기·오차 증명과 유한 공간곱 시험을 구분한다.

## 7. 재현과 남은 관문

```sh
python3 -B work/asymmetric_digit/full_generate.py all
python3 -B work/asymmetric_digit/full_verify.py
```

산출물은 `src/solve.cu`, `build/solution`, `build.log`, `sass.txt`, `ptx.txt`, `resources.txt`, `manifest.json`, `build.json`, `verification.json` 및 `host/`의 C++·입출력·표·로그다. `host/tables.bin`은 count-prefix u32 배열15개로 `primes,gb,pinv,cy,cys,twc,tw1f,tw1i,Rf,Gf,bfA,bfB,bcrt,nmask,q48` 순서다.

전체 CUDA의 독립 검토, GPU 극단 입력·일반 시드 정답, R/입력2/D3의 같은 실행 비교가 남아 있다. 이 작업은 로컬 후보와 증거 고정까지이며 서버 큐·커밋·푸시·순위표 등록은 하지 않았다. root가 독립 검토 및 측정 범위를 판정한다.
