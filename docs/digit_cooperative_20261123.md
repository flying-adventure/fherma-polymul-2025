# 중간값을 레지스터에 두고 입력 복사를 나눠 맡는 변환

2026-11-23. 이전 표 보관 조합이 0.460~0.629ms를 회복했지만 현재 GPU 기준보다 0.705~0.751ms 느렸던 결과에서 출발했다. 새 후보는 변환의 중복 계산을 줄이는 방식은 유지하면서, 중간값을 shared memory에 쓰고 다시 읽는 비용을 없앤다. **로컬 검증·GPU 정답 검사는 통과했으나 아래 세 후보 모두 현재 기준보다 느렸다.**

## GPU 측정 결과

**2026-11-23 15:14 KST — 개인 레지스터·512스레드 조합도 정답 통과, 속도 탈락.**

`bench-digit-cooperative / 8cb1a80f1c39e625b1159d2fe3340535f24c9c36`, run `6b03d89b539d634995b9920e`가 15:14:52에 끝났다. 극단 6종·네 독립 정답·마지막 전체 출력 7쌍과 일반 두 시드의 출력 SHA가 모두 기준과 같다. 일반 중앙값은 **12.487573ms**(12.486400~12.488746)다. 2/3 중 한 건은 note를 전달하기 위한 의도된 예외다.

같은 실행의 us 중앙값은 r/r2=11177/11205, h/h2=12496/12478, l/l2=12783/12782, f/f2=11990/12039다. 네 중복쌍 최대차 eta=49us이며, 기준 대비 **512 표 보관 h는 +1273~1319us, 512 늦은 읽기 l은 +1577~1606us, 576 개인 레지스터 f는 +785~862us**로 모두 탈락이다.

h는 l보다 286~305us 빠르지만, l은 f보다 743~793us 느리다. 각각 표 보관+주소 수명, 블록 크기+복사 방식의 결합 효과이며 단일 원인으로 나누지 않는다. 이 세 판의 추가 일반 채점은 하지 않는다. 512×128의 자원 적합성이 속도 이득으로 이어지지 않았으며, 이 판을 새 성능 기준으로 삼지 않는다. 다른 입력 소유권·배치 조합 전체를 배제하지 않는다.

원자료 `docs/data/digit_cooperative_burst_20261123.json`. GPU 기준은 07df798·10.9816225ms, 병행 최고는 01e50ca·10.8910665ms로 유지한다. 문헌 원문 재조사는 계속한다. 순위표 등록 없음, 10ms 미달성.

## 개인 레지스터와 576스레드의 한계

첫 자릿수 변환을 `y[16]`, 두 번째를 `x[16]`에 둔다. 각 스레드가 합과 차를 만든 뒤 기존 NTT·전치·출력을 수행한다. 새 임시 저장의 shared 왕복과 관련 장벽을 제거했다. 기존 입력 loader와 두 warp 사이 전치 장벽은 유지한다.

576스레드에서는 레지스터가 96개로 제한된다. T4를 필요할 때 읽는 판만 모든 stack/local 0을 통과했다. 표 전체나 일부를 더 보관하는 조합은 아래처럼 spill이 남았다. 정적 명령 수는 속도로 해석하지 않는다.

| 576스레드 조합 | stack 바이트 | 판정 |
|---|---:|---|
| T4 늦은 읽기 | 0 | 대조 후보 `e7ff6e4170c94e1d14d73caf92e922d794e3f6c0` |
| T4 블록 전체 보관 | 88 | 제외 |
| 출력 두 개 사이 T4 공유 | 88 | 제외 |
| 출력 반복 펼치기 | 72 | 제외 |
| T0 읽고 바로 사용 | 80 | 제외 |
| 펼치기와 T0 변경 결합 | 104 | 제외 |
| T4 uint4 2개 / 4개만 보관 | 8 / 16 | 제외 |
| 위 부분 보관과 출력 주소 재계산 | 16 / 40 | 제외 |

열 개 최종 native sm120a+compute120 PTX 링크에서 다른 네 커널의 기계어는 각 부모와 같았다. 선택한 대조 후보의 산술 66,960개·경계 2,232개와 shared 수명 순서 576쌍, 오류 변이 검사를 통과했다. T0 변경 탐침도 별도로 31,744개 변환을 확인했으나 자원 관문에서 탈락했다.

## 입력 복사도 계산 스레드가 맡는 512스레드 조합

기존 2개 loader warp를 없애고 16개 계산 warp가 비동기 입력 복사를 나눠 맡는다. 스레드마다 4바이트 복사를 16개 발행해 기존과 동일한 32KiB 입력 슬롯을 채운다. 주소와 swizzle은 보존한다. 두 입력 슬롯 64KiB와 별도의 전치 타일 32KiB를 사용한다.

512스레드에서는 128레지스터까지 상주 가능한 것을 설치된 CUDA12.8.1의 `cuda_occupancy.h` 계산으로 확인했다. 576스레드에서 104레지스터는 레지스터 하위 구획 제한을 넘지만, 512스레드·128레지스터는 네 구획에 정확히 들어간다. 이는 레지스터 자원 계산이며 GPU 실행이나 속도의 보장은 아니다.

| 512스레드 조합 | conv 레지스터 | stack 바이트 | 정적 명령 수(NOP 제외) |
|---|---:|---:|---:|
| T4 늦은 읽기 | 127 | 0 | 1,153 |
| T4 전체 보관 | 128 | 8 | 1,167 |
| 전체 보관 + 복사 시점 주소 재계산 | 128 | 0 | 1,242 |

주소 재계산은 복사 lambda에서 `%tid.x`를 다시 읽어 복사 목적지 base를 행렬곱 동안 레지스터에 유지하지 않게 만든다. 마지막 판과 늦은 읽기 판만 서버 후보로 삼는다. 모든 다른 커널의 stack/local은 0이며 기계어는 부모와 같다. 동적 shared는 98,304바이트다.

- 늦은 읽기: `candidate-digit-coop-late / b5101cf209a6e4538d41bca8cc1e91a625ee6a9d`.
- 전체 보관과 주소 재계산: `candidate-digit-coop-resident / 09596db6b7ed64846f0cd0767385a0239cd0ce61`.

## 비동기 복사의 완료와 재사용

KP31·128블록을 고정해 블록당 단위가 정확히 8개다. 처음 단위 0/1을 요청한다. 매 반복에서 `wait_group 1`로 현재 단위를 기다리고, 마지막 단위는 읽기 **전에** `wait_group 0`으로 기다린다. 모든 발행 스레드의 완료 대기 뒤 512스레드 장벽을 거친다. 입력의 마지막 읽기를 마친 뒤 다시 전체 장벽을 지나 같은 슬롯에 두 단위 뒤의 입력을 요청한다. 남은 계산은 개인 레지스터와 별도 전치 타일만 사용한다.

두 선택 후보 각각에서 실제 복사 lambda를 CPU 기록기로 실행했다. 기존 loader와 **8,388,608개 주소가 같고, 단위마다 목적지 8,192개가 정확히 한 번씩 쓰인다.** 실제·예열 입력의 256바이트 여유 공간도 확인했다. ASan/UBSan을 통과하고 복사 행 간격을 틀리게 바꾼 오류를 검출했다.

고정 8단위의 group 나이 추적과 warp 사이 순서 모형에서 3,584쌍의 충돌 가능 접근이 모두 순서를 갖는다. 마지막 wait0 제거는 256개, 완료 장벽 제거는 1,920개, 재사용 장벽 제거는 1,440개 위반을 검출했다. 합/차와 전치·출력 본문은 개인 레지스터 부모와 같음을 별도로 확인했다. 이는 실제 GPU 경합 검사기를 대신한 결과가 아니며, 서버 극단 입력과 일반 채점 정답을 추가로 확인해야 한다.

## 비교 설계

`bench-digit-cooperative / 8cb1a80f1c39e625b1159d2fe3340535f24c9c36`를14:40:08 KST에3시드로 기존 큐에 접수했다. mine 원격 커밋과20계산커널의 단독판 일치, 모든 stack/local0을 확인했다. 러너 재시작이나 중복 접수는 없다.

`r/r2`는 현재 GPU 기준 07df798, `h/h2`는 512스레드 표 보관, `l/l2`는 512스레드 늦은 읽기, `f/f2`는 576스레드 개인 레지스터 대조다. 각 판의 극단 입력 6종·독립 정답 검사 뒤 48회 균등 순서로 비교한다. 마지막 전체 출력 7쌍도 대조하며 일반 케이스는 h를 사용한다.

h−l은 표 보관과 복사 주소 수명 변경의 결합 효과이고, l−f는 블록 크기와 입력 복사 방식의 결합 효과다. 어느 한 원인의 기여량으로 단정하지 않는다. 네 중복쌍 최대차 eta보다 크게 현재 기준 두 개를 모두 이긴 판만 일반 3시드 후속 대상으로 삼는다. 기존에 느렸던 shared 재사용판을 그대로 다시 측정하는 것이 아니다.

## 근거와 재현

NVIDIA의 [비동기 복사](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async), [group 완료 대기](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all), [barrier](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-barrier) 명세를 확인했다. 새 전체 장벽은 모든 512스레드가 같은 제어 흐름으로 실행한다. 기존 pair 전치 본문은 변경하지 않았다.

`setmaxnreg`로 기존576스레드의 레지스터를 재분배하는 안도 검토했지만 진행하지 않았다. [공식 명세](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg)상 SM120a는 지원 대상이나, 576×96=55,296개의 CTA 할당량은 계산512스레드×112 + loader64스레드×24=58,880개에도 부족하다. launch 검사의 warp 반올림을 실제 재분배 가능한 풀로 계산하면 안 된다. [CUTLASS v3.8.0 wrapper](https://github.com/NVIDIA/cutlass/blob/afa1772203677c5118fcd82537a9c8fefbcc7008/include/cutlass/arch/reg_reconfig.h)도 SM120a용으로 활성화되어 있지 않다.

생성·검증 코드는 `work/digit_reuse/generate_registers.py`, `generate_cooperative.py`, `verify_register_builds.py`, `verify_register_lifetime.py`, `verify_stream_t0.py`, `verify_cooperative.py`, `verify_cooperative_builds.py`다. 원자료는 `docs/data/digit_register*20261123.json`, `digit_cooperative*20261123.json`이며 빌드 원본은 `/tmp/fherma-digit-registers-20261123`, `/tmp/fherma-digit-cooperative-20261123`에 있다. 순위표 등록은 하지 않는다.
