# Q48의 실제 CRT 통합 컴파일 관문

**CRT에 Q48을 통합한 로컬 프로브는 빌드·산술·주소 검사를 통과했다. 전체 정답 후보는 아니다.** 입력은 여전히 기존 바이트 창이고 f2/i1의 마지막 채널도 생략하지 않았다. 따라서 이 바이너리를 채점하거나 성능 후보로 사용할 수 없다. 목적은 D3 경로 B에서 가장 불확실했던 실제 CRT 자원과 half-warp 비용을 확인하는 것이다.

기준은 `07df798f15e4f64431f964e65b5b5a370c061d68`, 통합 CUDA SHA는 `9e3433fc1819ebb3cef83954ab17f8ecbab0528f70764bc0752419bbc3a083ba`다. 수식·오차 증명은 [D3 계약](asymmetric_digit_contract_20261123.md)을 따른다. GPU 실행·큐 등록·순위표 등록·커밋은 하지 않았다.

## 실제 통합 결과

| 항목 | 기준 R | Q48 CRT 프로브 |
|---|---:|---:|
| k_crt8 일반 레지스터/thread | 124 | 120 |
| stack/local | 0/0 | 0/0 |
| CRT 동적/정적 shared | 39,424/1,024 B | 동일 |
| 비제로 MMA | 256 | 256 |
| GEMM A LDS.64 | 160 | 160 |
| B fragment 최대 | 64 u32 | 동일 |
| 정적 SASS, NOP 제외 | 3,200 | 3,664 |
| 정적 FFMA.FTZ / I2FP | 128/128 | 128/128 |
| 명시적으로 참조한 uniform register 최대 번호 | UR10 | UR67 |

CUDA 12.8.1에서 native sm_120a와 compute120 PTX의 최종 링크를 확인했다. `k_conv`, `k_f2`, `k_i1`, 기존 fallback `k_crt`는 **raw 기계어가 기준과 같다**. 기존 PDL·wait·CTA barrier·세 ring 반복문 본문도 텍스트 그대로다. 새 Q48 상수는 기존 constant symbol 뒤에 추가해 이전 주소가 유지됐다.

일반 레지스터가 4개 줄었다고 연산이나 시간이 줄었다고 결론내리지 않는다. 반복에서 Q48 상수 60 u32를 uniform register로 보관하는 비용이 생겼다. UR 번호는 실제 SASS 참조값이며 물리 할당량이나 상주 블록 수 측정이 아니다. 아직 GPU 상주·시간·전체 정답을 확인하지 않았다.

## 기존 d1과 새 d3가 실제로 실행하는 두 경로

warp1의 lane0..15는 d1의 기존 FP32 rank를 유지한다. lane16..31만 Q48을 계산한다. 그 결과 d1 때문에 기존 FP32 명령이 남고, 새 정수 경로가 추가된다. half-warp라는 이유로 새 명령의 warp 발행 비용을 절반으로 계산하면 안 된다.

native 소스 행 정보와 실제 분기 목표를 따라 센 경로는 다음과 같다. 공통 분기·공통 주소 준비·reconvergence는 표 밖이며, 정적 경로 명령 수를 시간으로 환산하지 않는다.

| rank 호출 위치 | d3 Q48 경로 | d1 FP32 경로 |
|---|---:|---:|
| 첫 타일 | 210 명령 | 182 명령 |
| 반복문의 다음 타일 | 201 명령 | 188 명령 |

Q48 경로 각각에는 `IMAD.WIDE.U32` 59개와 `IMAD.HI.U32` 1개, carry용 `IADD3.X` 30개, `LDS` 30개가 있다. 누산기 쌍 배치를 위한 MOV는 첫 경로58개·반복59개다. 마지막 사용에서 불필요한 하위 결과를 제거해 작은 단독 프로브와 다르게 한 곱을 HI로 나타낸다. 입력 읽기, 보수·반올림, 주소, 보정행의 세 저장도 위 경로 수에 포함된다.

첫 경로에는 15개의 `LDCU.128` 상수 읽기가 포함된다. 반복용 15개는 **루프 앞 `0x4310..0x43f0`에 올라가** 240B를 UR8..UR67에 유지한다. 따라서 반복 경로201개에 매번 상수 읽기15개를 더하면 잘못된 계산이다. 반대로 이 60 u32 상태를 비용에서 없애서도 안 된다.

FP32 경로에는 소스의 32개 항에 해당하는 predicated load/변환/FMA가 남는다. `kp=31`일 때 P31 항은 비활성이고 실제 유효 항은31개다. 전체 k_crt8의 정적 FFMA/I2FP 수가 그대로인 이유도 이 d1 경로와 d0/d2 경로가 유지되기 때문이다. 새 rank는 반복에서 warp1 자신의 현재 타일 GEMM보다 먼저 실행되므로 다른 warp의 GEMM·축약과 CTA 장벽까지 포함한 비용은 GPU 측정 전에는 알 수 없다.

## 실제 helper와 초기화 상수

`d3_q48_complement`는 실제 y31의 첫30항에 대해 Q48을 96비트로 누산한다. 원래 프로브의 다섯 PTX를 그대로 사용하고 마지막에 `a1+=0x8000`의 carry를 a2에 반영한다. 37비트 k의 하위/상위32비트를 얻은 뒤 보수는 `(~lo, 31−hi)`다. `2^37−1`의 하위32비트가 모두1이므로 이 보수 계산에는 하위 word의 borrow가 없다.

host에서는 `RN_even(p30·2^48/p)`를 unsigned128 정수 나눗셈으로 생성한다. d3의 E는 기존 M31 cofactor를 유지하고 G3만 M30로 바꾼다. 37비트 Cfix 배수는 `2^37−1=128·(2^30−1)+127`로 분해했다. 각 호출이 기존 `mulmod_small`의 `m<2^31` 조건을 지키므로 큰 배수를 u32로 잘라 넣지 않는다.

추출한 실제 host 초기화를 ASan/UBSan으로 실행했다. Q48 상수30개가 정확한 정수식과 같았고, 생성된 CRT 표 **114,688B 전체**가 앞선 계약의 wide_rank 표와 같았다. 28개 비제로 mask도 모두 기준과 같아 MMA256/LDS160을 실제 초기화 결과로 재확인했다.

## half-warp 쓰기와 cp.async·세 ring

- d3/P30의 cp.async는 `m==3 && lp==6 && ld==3`에서 제외한다. 해당 cache discard도 `li==123`에서 제외한다. 한 타일에서16B 복사는496→492개, payload는7,936→7,872B다.
- d3 lane마다 row94의 해당 coefficient에 low32를 u32로 쓴다.
- row95는 d3가 high5와 상수1을 u16으로 쓴다. d1은 기존처럼 그 word의 byte2만 쓴다.
- row127은 d1이 byte0/1을 u16으로, d3가 high5 사본을 byte2로 쓴다. 이 행들을 u32 저장으로 합치지 않는다.
- 남은 네 warp 역할과 모든 GEMM 출력 배정은 그대로다. P30/d3의 전역 입력과 역변환은 이 프로브에서는 여전히 생성되지만 CRT는 그 값을 읽지 않는다.

rank 작성자는 타일당224 byte, 세 ring에서672 byte다. byte 주소 전수검사에서 rank 작성자끼리 중복0, cp.async와 rank 작성 영역 중복0을 확인했다. B에 비제로가 있는 모든 A byte는 copy 또는 rank가 작성한다. 나머지 byte를 임의 값으로 채워도 결과가 같음을 실제 helper 검사에 포함했다.

모형은 copy 시작과 완료를 분리한다. 원래 `cp.async.wait_group 0` 및 CTA barrier가 copy 완료→rank를 보장하고, 다음 barrier가 rank→GEMM을 보장한다. 같은 ring을 재사용하기 전 모든 GEMM 읽기가 끝나는 관계도 확인한다. 원본과 같은 반복문 본문에 이 새 주소 집합을 연결했으며, 첫 rank 뒤 장벽이나 반복 장벽을 제거하는 변이는 실패해야 한다. 이 그래프 검사를 GPU race detector 실행으로 표현하지 않는다.

## 검증과 남은 범위

실제 CUDA의 Q48 asm 문자열을 u32/carry 의미로 해석하고, 실제 `vsum` 본문을 host에 추출했다. 단독 수식 재구현만 검사한 것이 아니다. 32타일×16계수, 네 가지 thread 실행 순서에서 전체 shared byte가 같은 결과를 만들었다.

- Q48 누산15,360회 및 37비트 보수·저장 검증
- 기존 FP32 rank1,536개 검증
- 실제 혼합 byte 행렬을 거친 CRT 정수512개 검증
- 미사용 byte poison, d3 먼저/자연/역순/섞은 순서의 결과 동일
- native spill0·나머지 네 커널 raw 동일·host ASan/UBSan 통과

최종 수치와 ring 선후관계 검사 횟수는 [원자료](data/asymmetric_digit_q48_integration_20261123.json)에 있다. 독립 검토 담당에게 고정 소스와 host/기계어 산출물을 전달했다. 이 문서의 완료 범위는 구현자 로컬 관문이며, 별도 검토 결과와 GPU 검증을 구분한다.

아직 정확437/437/437/436 입력 추출, P30/d3의 점별 곱·역변환 생략을 연결하지 않았다. 기존 fallback k_crt 역시 Q48 rank를 넣지 않았으므로 이 새 혼합 상수로 fallback 정답을 주장하지 않는다. 전체 후보 제작 여부와 후속 시험은 이 제한 및 새 입력 추출 비용을 함께 보고 판단해야 한다.

재현 명령은 다음과 같다. 산출물은 `/tmp/fherma-asymmetric-q48-integration-20261123/`에만 생성한다.

```sh
python3 work/asymmetric_digit/integrate_q48.py all
python3 work/asymmetric_digit/integrate_q48_verify.py
python3 work/asymmetric_digit/integrate_q48_analyze.py
```
