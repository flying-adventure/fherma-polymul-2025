# R / QICT / QICT 부호 변경판 동일 실행 비교

**로컬 생성·native/PTX 링크·15개 계산 커널의 단독판 일치 검사를 완료했다. GPU 정답과 시간은 아직 측정하지 않았다.** 비교판과 부호 후보의 독립 검토를 마친 뒤 root가 서버 접수를 맡는다. 이 작업에서는 후보 계산 코드를 수정하거나 git·큐·순위표를 변경하지 않았다.

생성기 [make_sign_bench.py](../work/eight_digit/make_sign_bench.py), [검증 JSON](data/eight_digit_sign_bench_20261124.json), 산출물 `/tmp/fherma-eight-sign-bench-20261124`를 고정했다. 직전 D3 비교판의 정답·예산·해제 관문을 재사용하고 원본별 설정과 메모리 크기를 다시 대조했다.

## 고정 원본과 판정

| 표기 | 원본 커밋 | 의미 |
|---|---|---|
| r | `07df798f15e4f64431f964e65b5b5a370c061d68` | 현재 GPU 최고 운영 R |
| t | `6e58dcf40266cd4c5ab6af06f33ba222aff255b2` | 8분할 QICT 부모 |
| s | `df45f452a71b95655da8edb6989f7a6fbce73ce1` | QICT에 부호 교환 축소 적용 |

QICT source SHA는 `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64`, 부호판은 `74c94c1897a6355781fb0cf401eb984d3a6d582f1d7f70a3a006e50a2927ebad`다. **각 artifact의 모든 solution 파일을 해당 원본 커밋과 byte 단위로 대조**했다. 이어 세 판의 공유 header/main/build 지원 파일도 서로 같음을 확인했다.

`s−t`는 부호 변경의 전체 파이프라인 효과, `t−r`은 부모의 격차, **`s−r`은 새 최고 기록 여부**다. 과거 QICT가 R보다 3.947~4.048ms 느렸다는 결과는 그대로이며 부호 변경으로 그 격차를 메운다고 예상하지 않는다. SHFL 감소나 정적 코드 크기를 GPU 속도로 환산하지 않는다.

## 상태와 운영 설정

`r,t,s,r2,t2,s2` 여섯 State에 입력·출력·작업 평면·그래프를 따로 만든다. 같은 후보의 두 State는 읽기 전용 상수와 계산 모듈을 공유하고, 세 후보는 별도 CUDA 번역 단위·이름공간으로 컴파일한다. 실제 초기화가 끝난 각 State에서 아래 설정을 검사한다.

| 항목 | R 두 상태 | QICT·부호판 네 상태 |
|---|---:|---:|
| B / N / L | 128 / 65536 / 55 | 동일 |
| HEAD / TAIL | 1 / 1 | 0 / 1 |
| 첫 conv / 이후 conv grid | 188 / 128 | 128 / 128 |
| CRT8 일반 / 마지막 grid | 272 / 376 | 동일 |
| CRT8 / PFA / SM 수 | 1 / 1 / 188 | 동일 |
| KP / NSLOT | 31 / 136 | 16 / 128 |
| conv dynamic shared | 98,304B | 100,352B |

8분할의 `conv_grid0` 필드는 원본대로188이지만 HEAD=0이라 실행에 사용하지 않는다. 첫 곱도128이다. 동적 공유 메모리에 native static/driver 1,056B를 합쳐128B 단위로 반올림하면 8분할은101,504B이며102,400B보다 작다. 이는 자원 장부이지 새 상주율 측정이 아니다.

비교 상태의 전체 크기 host pinned 입출력과 spare, 예열 thread는 제외한다. 그래프·예열 함수·h2d/run/d2h/free **24개 host 함수 본문**은 원본과 동일하다. 모든 비교 상태를 해제한 뒤 부호판을 통상 초기화하고 실제 채점 입력을 원본 h2d에 전달한다. 일반 채점에는 부호판의 통상 예열과 입출력을 사용한다.

## 측정·정답·오류 관문

48라운드에 매번 여섯 상태를 한 번씩 실행한다. 순서 `(round+i*step)%6`의 step은6라운드마다1/5로 바뀐다. 모든 상태는 모든 위치에8회, 정방향·역방향에각24회 배치된다. 표본마다8배치 예열 →82ms 쉼 →1배치 측정이며, 동기 완료되는 원본 run의 CPU steady-clock 시간을 잰다. 상태가 바뀌면 persisting L2 표시를 초기화한다. 48표본의 상위 중앙값(index24)을 µs로 기록한다.

초기화 시작부터 극단 검사·burst·전체 출력 대조까지 **한 clock의180초 예산**을 적용한다. 표본/단계 경계에서 초과를 확인하며 실행 중 CUDA 호출을 강제 취소하는 장치는 아니다. 48개 미만 표본·비정상 또는0 이하 시간·정답 불일치는 성공 note로 사용하지 않는다. R11ms·나머지15ms라는 작업량 예시에서 burst는59.04초이고 초기화·정답검사 시간은 별도다. 부호판의 시간 예측이나 서버 setup 한도 선언이 아니다.

- 극단6종을 세 판 각각128곱에 적용하고 QICT·부호판의 전체 출력을 R과 대조한다.
- 앞4종은 세 판 각각 제품0/1/64/127에서 큰정수 닫힌 식의 독립 정답도 검사한다.
- 이후 동일 진단 입력을 여섯 상태에 복원하고 각 출력에 다른 sentinel을 넣는다.
- burst 뒤 r과 나머지5상태의 전체 출력이 같아야 한다.

일반 호출은 부호판 원본의 h2d/run/d2h를 거친다. 둘째 d2h에서 실제 계산·전송을 마친 뒤 note용 예외 한 번을 던져 일반3시드의2/3 표시는 의도된 구조다. 나머지 두 일반 케이스의 실제 정답/SHA도 통과해야 한다. 성공 note는 다음과 같고 시간6개가각9자리여도 `fherma_d2h: `를 포함해127자다.

```
ED e=0/0 o=0/0/0 p6 U r=… t=… s=… r2=… t2=… s2=… n=48 cmp=0/0/0/0/0
```

`eta=max(|r−r2|,|t−t2|,|s−s2|)`를 흔들림 표시값으로 두고 각 차이는 두 중복의 모든 조합으로 보고한다. 이를 통계적 신뢰구간으로 부르지 않는다. 부호 변경의 두 중복이 QICT 두 중복 모두보다 eta를 넘어 빠른지와, R 두 중복 모두를 이기는지를 별도로 판정한다. ERR·정답 실패·불완전 표본은 속도 판정에서 제외한다.

## 메모리와 해제

실제 source의 constexpr 식·벡터 선언·upload 목록으로 표 크기를 다시 계산했다. R의 장치 표는1,065,088B, QICT·부호판은617,472B다. State당 알려진 장치 할당은 R5,644,501,888B, QICT·부호판5,637,762,816B이며, 여섯 State와256MiB probe·보조 여유는 **34,108,494,592B=31.766011GiB**다. 초기화 전 `cudaMemGetInfo`로 이 값+1GiB=35,182,236,416B 이상이 남았는지 확인한다. 알려진 서버95.6GiB 안이지만 실제 free memory를 매번 검사하며 driver/module/graph까지 측정한 전체 peak로 주장하지 않는다.

비교 상태에서 큰 host pinned/spare를 제외해 알려진 host 임시는 probe256MiB와 정답용 두 제품 벡터28,835,840B다. 과거 run `6b04282f539d634995c548a3`의37GB declared/41GB cap은 이전 서버 로그의 관측값이며 이 비교판이 선언한 새 한도가 아니다. 전체 host peak는 미측정이다.

probe pinned/device 버퍼·극단 q/counter·마지막 전체 대조8B counter는 RAII로 정상과 예외 경로의 해제를 시도한다. 반환된 State는 정답 오류·시간 초과에도 일반 부호판 초기화 전에 해제한다. **원본 init이 포인터를 반환하기 전 일부 할당 후 실패하면 외부 하네스가 그 부분을 회수하지 못하는 한계**는 남는다. 기존 L2 초기화 오류 완화 방식도 유지했다. 해당 오류 실행은 성공 비교로 인정하지 않으며 GPU 오류 주입 검사는 하지 않았다.

## 로컬 검증·고정 해시

생성13파일을 재생성해 동일성을 확인했고, 빌드 전후 source 해시와 실행파일을 `build_provenance.json`으로 연결했다. native `sm_120a`와 `compute_120` PTX 최종 링크, 계산 커널15개 raw 기계어의 각 단독판 일치를 확인했다.

| 판 | conv / f2 / i1 / CRT8 레지스터 | f2 stack | conv 전체 정적 non-NOP |
|---|---|---:|---:|
| R | 96 / 123 / 80 / 124 | 0B | 1498 |
| QICT | 96 / 128 / 80 / 106 | 32B | 3513 |
| 부호판 | 96 / 128 / 80 / 106 | 32B | 2883 |

나머지 계산 커널은 stack/local0이며 static 집계는 `@P/@!P`와 `@UP/@!UP`를 모두 포함한다. QICT·부호판의 f2 spill은 유지된다. 전체 conv 코드가630개 작아도 fast 구역은299개 증가했다는 [후보 분석](eight_digit_qict_sign_20261123.md)을 함께 읽어야 한다. **raw 기계어 일치가 검증 관문이며 명령 수 감소는 가속 판정이 아니다.**

- generator: `e55d51547c8e05a25df96d6cc6935dd14d50dfefeef55db6640fce5f53b594b2`
- 최상위 `src/solve.cu`: `551d51297744ac8180c29247f4841f2dacb20d3ddc6d721674d3fc6f13ae4792`
- manifest: `397af91f6bfce200a1b536793aa0bb6af753333a1d7f5df87b7c66213d930622`
- 실행파일: `4f6ca7fb2f67b3f4d46f76ce9827e7cb5489a5faca23895580c4d3c597a40780`
- build provenance: `bf4078629c6e503ed33c0342871639ed392223e4f063c411d8ef0638521e4542`

재현 명령은 고정 원본 artifact·git 객체와 Docker `fherma-cuda-cmake:12.8.1`가 있는 저장소 루트에서 실행한다. GPU 실행·서버 접수는 하지 않는다.

```
python3 work/eight_digit/make_sign_bench.py plan
python3 work/eight_digit/make_sign_bench.py generate
python3 work/eight_digit/make_sign_bench.py build
python3 work/eight_digit/make_sign_bench.py verify
```
