# R / 입력2 / 전체 D3 동일 실행 비교판

**로컬 생성·native/PTX 링크·15개 계산 커널의 단독판 일치 검사를 완료했다. GPU 정답과 시간은 아직 측정하지 않았다.** 전체 D3 후보의 별도 로컬 정확성 검토도 통과했으며, 비교판 자체의 독립 검토 보고서를 고정한 뒤 root가 접수 여부를 결정한다. 이 작업에서는 후보 CUDA, 공용 큐, git commit/branch/push, 순위표 등록을 변경하지 않았다.

생성기는 [make_bench.py](../work/asymmetric_digit/make_bench.py), 검증 원자료는 [JSON](data/asymmetric_digit_bench_20261124.json), 산출물은 `/tmp/fherma-asymmetric-bench-20261124`다. root의 비교판 독립 검토 파일은 별도 소유이며 이 문서와 구분한다.

## 비교 대상과 변경 효과

| 표기 | 원본 | 의미 |
|---|---|---|
| R | `07df798f15e4f64431f964e65b5b5a370c061d68` | 현재 GPU 기준 운영판 |
| X | `c4adfa62f7d3bd32484a1fb1d1451477e5e277a8` | 정확4분할의 raw 경계 mask+host 역2승 입력2 |
| D | `f76e156b2e73e27db040e84a50f0dcab160d2740` | X+Q48 혼합 CRT+마지막 digit/P30 계산·출력 생략 |

X의 source SHA는 `491b1fe3a9e30314fd7b0cdfe5b6a34d7d03a185fe857e209295a3bf2893b977`, D는 `28aaec06466f04c0f2cd9f88990e962261e8168efbc9457590603634466ea217`이다. 세 원본 모두 고정 commit의 실제 source와 byte 단위로 같음을 검사했다. baseline 지원 파일도 세 후보 모두 R과 byte 단위로 같다.

X−R은 전체 pipeline에서 입력 변경의 효과, D−X는 혼합 복원과 생략을 함께 추가한 효과다. **최종 관문은 D−R**이다. 개별 변형의 과거 이득을 더하지 않는다. D−X만 이겨도 R보다 느리면 새로운 최고 기록이 아니다.

## 실행 설정·독립 상태

R/X/D 각두중복으로 `r,x,d,r2,x2,d2` 여섯 State를 만든다. State마다 입력·출력·작업 평면·그래프를 따로 할당한다. 같은 후보의 두 State는 같은 계산 코드와 읽기 전용 상수 모듈을 쓰며, 서로 다른 후보는 별도 CUDA 번역 단위·이름공간으로 컴파일한다.

모든 State의 초기화 직후 다음 실제 값을 검사하고 다르면 ERR로 처리한다.

| 항목 | 여섯 State 공통 |
|---|---:|
| B / N / L | 128 / 65536 / 55 |
| HEAD / TAIL | 1 / 1 |
| 첫 conv / 이후 conv grid | 188 / 128 |
| CRT8 일반 / 마지막 grid | 272 / 376 |
| CRT8 / PFA | 1 / 1 |
| KP / SM 수 | 31 / 188 |

D의 source 자체도 고정 q·31소수·CRT8을 강제한다. 기존 fallback `k_crt`는 기계어 비교 대상에는 포함하지만 D의 실행 경로로 허용하지 않는다.

초기화가 끝난 비교 상태는 host 전체 크기 pinned 입출력과 spare를 할당하지 않는다. GPU에 동일한 진단 입력을 채우며 비교 상태의 예열 thread는 꺼 둔다. 원본의 그래프·예열 함수·h2d/run/d2h/free **24개 host 함수 본문**은 그대로다. 비교를 끝내고 모든 반환된 State를 해제한 뒤, 일반 채점을 담당할 D를 통상 초기화한다. 실제 하네스 입력은 그 뒤 원본 D의 h2d로 전달된다.

## 48회 측정과 실패 관문

각 라운드에서 여섯 State를 한 번씩 잰다. 라운드 r의 순서는 `(r+i*step)%6`이고 `step`은6라운드마다1/5로 바뀐다. 전체48라운드에서 모든 State가 모든 위치에8회, 정방향·역방향에각24회 등장한다.

표본 하나는 기존 비교 방식과 같이 해당 State를8배치 실행하고82ms 쉰 뒤1배치를 잰다. CPU steady clock으로 동기 완료되는 원본 run의 전체 시간을 잰다. State를 바꿀 때 persisting L2 표시를 초기화한다. 48표본의 상위 중앙값(index24)을 µs로 보고한다.

모든 비교 State 초기화 시작부터 극단/독립 정답·burst·마지막 전체 출력 비교까지 **하나의180초 예산**을 적용한다. 각 단계와 표본 경계에서 초과를 확인하면 ERR로 끝낸다. 진행 중인 CUDA 호출을 강제 취소하는 watchdog은 아니다. 이후 일반 D의 초기화·실제 채점은 이 진단 예산에 포함하지 않는다. 서버 전체 setup 한도를 새로 알아냈거나 설정한 것은 아니다.

반환되는 표본 수가각48인지 report에서도 검사한다. 비정상·0 이하 시간, 시간 초과, 정답 불일치, 크기/CUDA 오류는 성공 note로 반환하지 않는다. 부분 표본의 중앙값을 채택하지 않는다. 각 run이11ms라고 놓은 단순 burst 작업량은약52.128초이며 초기화·정답검사 시간은 별도다. 이는 D의 예상 실행 시간이 아니다.

## 정답 검사와 실제 채점

검토된 기존 극단/독립 정답 본문을 재사용하고 판 수를3으로 고정했다.

- 극단6종에서 R/X/D 각각128곱을 실행한다. X와 D의 전체 출력을 R과 대조한다.
- 앞의4개 무늬는 큰정수 닫힌 식의 독립 정답도 확인한다. 각 판의 제품0/1/64/127을 검사한다.
- 극단검사 뒤 동일한 진단 입력을 여섯 State에 복원하고 서로 다른 출력 sentinel을 넣는다.
- burst가 끝난 뒤 r과 나머지5상태의 전체 출력을 비교한다. 모든 차이가0이어야 한다.

정상 채점 호출은 D의 원본 h2d/run/d2h를 그대로 거친다. 둘째 d2h만 실제 계산·전송이 끝난 뒤 진단 note를 내보내기 위한 예외를 던진다. 따라서3시드 비교에서2/3 표시는 의도된 구조다. 나머지 두 일반 케이스의 실제 출력 정답/SHA도 확인해야 한다. ERR note나 정답 실패가 있으면 속도 수치를 승자로 판정하지 않는다.

성공 note 형식은 다음과 같다.

```
ED e=0/0 o=0/0/0 p6 U r=… x=… d=… r2=… x2=… d2=… n=48 cmp=0/0/0/0/0
```

각 시간이9자리여도 하네스의 `fherma_d2h: ` 접두사를 합쳐127자다. 결과는 각판의 두 중앙값을 모두 비교한다. 흔들림 표시값 `eta=max(|r−r2|,|x−x2|,|d−d2|)`와 함께 모든 중복 조합의 차이를 보고하며 이를 통계적 신뢰구간으로 부르지 않는다. D가 두 R 중복 모두보다 eta를 넘게 빠른지가 최종 속도 관문이다.

## 메모리와 오류 정리

알려진 GPU 할당은 State당5644501888B이며 여섯 State에 진단용256MiB probe와 보조 여유를 포함해 **34135450880B=31.791116GiB**다. 초기화 전에 실제 `cudaMemGetInfo`의 free bytes가 이 값+1GiB(35209192704B) 이상인지 확인한다. 알려진 서버 GPU95.6GiB 범위 안이지만 실제 여유는 매 실행에서 확인한다. driver/module/graph 등까지 측정한 전체 peak라는 뜻은 아니다.

비교 상태에서 전체 크기 host pinned/spare 버퍼를 제외했으므로 알려진 큰 host 임시는 probe256MiB와 독립 정답용 두 제품 벡터약27.5MiB다. 과거 서버 run `6b04282f539d634995c548a3`의 로그에서 host 메모리37GB declared/41GB cap을 관측했다. 이 비교판이 새 메모리 한도를 선언했다는 뜻은 아니며 하네스·driver를 포함한 실제 host peak는 미측정이다.

probe의 pinned/device 버퍼와 극단검사의 q/counter는 RAII로 정상·예외 경로 모두에서 해제를 시도한다. 이전 비교판에서 남았던 **마지막 전체 출력 비교의8B counter도 RAII로 변경**했다. malloc 뒤 크기 검사, memset, 비교 kernel 동기화, 결과 복사, 정답 mismatch 중 어디서 예외가 나도 counter destructor가 실행된다. CUDA 오류를 주입한 GPU 검증은 하지 않았다.

성공적으로 반환된 State는 정답 오류·시간 초과에도 일반 D 초기화 전에 해제한다. 원본 `I.init`이 State 포인터를 반환하기 전에 일부 할당 후 던지면 바깥 비교판이 그 포인터를 받지 못해 회수하지 못하는 기존 한계는 남아 있다. 그러한 실행은 정상 비교 결과로 인정하지 않는다.

## 고정 산출물과 로컬 검사

- generator SHA256: `39c5ce14ab02bc5f1c8819ed4b3605ee505bc3a54d8578b1b34ba9ae847ef792`
- 최상위 `src/solve.cu`: `cf687a34ce953e9e696489abbd6733412cfab6278e27334613b388debaad789c`
- manifest: `245dcdff9f7acb3330e3ca40c863c327ca27ae421a0ad6fc7020f52cca6a6714`
- 실행파일: `c4fc09e4a9f1059dd999d954c0b1d793d6a39cb79d9b500155e0d9a47e28ed79`

생성13파일을 재현했고, 실제 빌드 전후의 source 전체해시와 실행파일해시를 `build_provenance.json`으로 묶었다. 계산 커널15개는 각 단독판의 raw 기계어와 모두 같다. native `sm_120a`와 `compute_120` PTX 최종 링크를 확인했다.

| 판 | conv / f2 / i1 / CRT8 레지스터 | stack/local | conv static non-NOP |
|---|---|---|---:|
| R | 96 / 123 / 80 / 124 | 모두0 | 1498 |
| X | 96 / 123 / 80 / 124 | 모두0 | 1538 |
| D | 96 / 127 / 80 / 120 | 모두0 | 1538 |

이 정적 집계는 `@P/@!P`와 `@UP/@!UP`를 모두 포함한다. 과거 입력2 문서의1473/1513은 uniform predicate25개씩을 놓친 집계이며 차이+40은 같다. **raw 기계어 일치가 주 검증이며 정적 명령 수는 속도 증거가 아니다.**

재현 명령은 저장소 루트에서 실행한다. GPU는 실행하지 않는다.

```
python3 work/asymmetric_digit/make_bench.py plan
python3 work/asymmetric_digit/make_bench.py generate
python3 work/asymmetric_digit/make_bench.py build
python3 work/asymmetric_digit/make_bench.py verify
```

원본 후보 artifact와 고정 git 객체, Docker 이미지 `fherma-cuda-cmake:12.8.1`가 필요하다. 이 명령들은 비교판 로컬 파일만 만들며 서버 접수·순위표 등록은 하지 않는다.
