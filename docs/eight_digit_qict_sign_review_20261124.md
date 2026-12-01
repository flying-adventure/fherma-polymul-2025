# 실제 QICT sign 후보 독립 검토

판정은 **PASS_LOCAL_ACTUAL_SIGN_REVIEW_GPU_GATE_REQUIRED**다. 고정된 실제 CUDA·host 초기화·native에서 차단 결함을 찾지 못했다. 이 검토는 별도 수식 제안서만 대조한 것이 아니라 실제 helper를 실행하고, 실제 host 표를 다시 생성하고, 최종 native와 후보 커밋을 확인했다. 변경판의 GPU 전체 정답과 속도는 아직 미검증이다.

소스 논리 셔플은 75%, 정적 native SHFL은 50% 줄지만, fast 구역의 정적 명령은 299개 늘었다. 이 세 수치는 서로 다른 양이며 가속 판정으로 사용하지 않는다. root가 준비한 R/QICT/sign 비교의 정답·속도 관문을 별도로 거쳐야 한다.

## 고정 대상과 재현

| 항목 | 고정값 |
|---|---|
| 후보 커밋 | `df45f452a71b95655da8edb6989f7a6fbce73ce1` |
| 부모 QICT | `6e58dcf40266cd4c5ab6af06f33ba222aff255b2` |
| 후보 source SHA256 | `74c94c1897a6355781fb0cf401eb984d3a6d582f1d7f70a3a006e50a2927ebad` |
| 부모 source SHA256 | `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64` |
| 후보 binary SHA256 | `cb64a9a18b58b8e0447fc8c073ab63ff2c7970aa6a6e2d30c19867dafcafba45` |
| 후보 산출물 | `/tmp/fherma-eight-qict-sign-20261123` |
| 독립 검사 산출물 | `/tmp/fherma-eight-qict-sign-review-20261124` |

재현 명령은 `python3 -B work/eight_digit/review_qict_sign.py`다. 검사기는 고정 후보·부모 SHA와 git의 실제 내용을 확인하고, 자기 `/tmp`와 [검토 JSON](data/eight_digit_qict_sign_review_20261124.json)만 갱신한다. 실제 host/helper를 CPU에서 ASan·UBSan으로 실행한다. CUDA 생성·재빌드·서버 접수·등록은 하지 않는다.

후보의 solution 파일 7개가 산출물과 byte 단위로 같으며, `solve.cu` 외의 6개는 부모와도 같다. `solve.cu`의 변경은 정확히 `e8_pack`, `e8_meta[4].w`, host d4 flag 배치, host own 계수 지수다. 이 네 변경을 되돌린 텍스트가 부모 전체 소스와 같다.

## 실제 산술과 입력 범위

실제 새 CUDA에서 `e8_load`, `e8_pack`, `cv_mod`와 metadata/mask를 추출했다. GPU load와 shuffle만 CPU에서 주소·lane 참여를 검사하는 함수로 바꿨다. 출력 byte를 구현자 포장 함수로 재계산하지 않고, 독립 큰정수의 balanced digit에 대응하는 정수 가중치로 해독했다.

폭은 `[219,218,219,218,218,219,218,218]`이며 경계는 `ceil(1747d/8)`이다. payload의 자기 sign bit를 XOR하고 상수 own flag에 `−2^(width−1)`를 곱하면 원래 `L−sign·2^width`와 같다. prev sign은 XOR/mask 전에 보존한 raw에서 나온다. d4의 own/prev byte는 `{0,29,30}`에서 `{29,0,30}`으로 함께 이동하며, d5만 첫 word를 다른 lane에서 받는다.

d0의 word7은 실제 `e8_load`에서 global word54를 읽는다. bit18은 최상위 sign이며 d0에 `9699327·sign` 보정을 넣는다. 이 값과 다른 자릿수의 prev 보정을 합치면 원래 1747비트 정수와 `q=2^1747−9699327`에서 같다. word54 bit19..31은 payload mask와 sign 추출 어느 곳에도 영향을 주지 않는다. 읽는 64개의 논리 word 주소는 모두 실제 coefficient word0..54 안이다.

| 독립 검사 | 결과 |
|---|---:|
| 서로 다른 1747비트 입력 | 4,303개 |
| 상위 미사용 비트 변이 포함 물리 입력 | 4,927개 |
| 실제 raw load | 315,328개 |
| 실제 helper의 A/B 나머지 | 1,261,312개 일치 |
| 실제 포장 byte의 정수 자릿수 복원 | 39,416개 일치 |
| 0과 전 1,747개 기저 입력 | 모두 일치 |
| 전 기저 보수·256 sign 조합 | 모두 포함 |
| 상위 미사용 비트 변이 | 624개 모두 원본과 packed byte 동일 |
| ASan·UBSan | host/helper 모두 통과 |

포장식은 각 입력 bit에 대한 affine 식이다. XOR는 자기 bit를 `1−bit`로 바꾸며, flag는 payload가 비어 있는 서로 다른 byte만 쓴다. 이 배선 조건을 실제 mask/metadata와 대조하고 실제 helper의 0·전 기저 출력이 정수 식과 같음을 확인했다. 따라서 단순 무작위 표본 검증 외에 전체 1747비트 입력 공간의 대수 조건도 연결했다. 바뀐 packed byte 자체가 부모와 같다는 주장은 하지 않는다.

검사 민감도도 실제 helper 텍스트의 CPU 변이로 확인했다. XOR 제거는 4,927개 입력, d5 교환 제거는 642개, top sign 제거는 2,479개, prev를 mask 후 추출하면 3,153개에서 정수 식과 달라졌다. own 계수를 과거 값으로만 복구하는 변이도 검출했다. d5 lane만 full-mask shuffle에 참여시키는 변이는 호출 mask가 `0x0000ff00`이 되어 모든 4,927개에서 불완전 참여를 검출했다.

실제 host 초기화 본문과 정수 보조함수 9개가 새 CUDA의 원문과 같은지 확인한 뒤 별도 CPU 프로세스로 다시 실행했다. 생성된 표는 후보의 고정 dump와 byte 단위로 같았다. bfA/bfB의 8,192개 scalar 계수를 실제 fragment 배선에서 풀어 독립 정수 가중치·θ·`2^(-e8_shift)`·B의 gb 식과 모두 대조했다. 바뀐 계수는 A144/B144개이며, 나머지 15개 표는 부모 QIC의 고정 표와 같다. QICT의 T0 변경은 이 host 표를 바꾸지 않는다.

byte 점곱의 입력 독립 상한은 성분별 `32·255²=2,080,800`, 합친 lo/hi별 `534,765,600<2^31`이다. `n=hi+(lo>>16)`은 534,773,759 이하라 FP32 RN 오차는 16 이하이다. 실제 16개 소수와 invp16 비트를 유리수로 평가하면 FMA의 정수 반올림 전 몫 오차는 0.002395660002 이하이고, 결과는 `(0.497604339998p,1.502395660002p)`에 든다. 실제 `cv_mod`의 RN FMA와 기존 범위 계약을 유지한다. 유한 검사에서의 최대 lo/hi는 289,967,456 / 71,079,770이었다.

## 주소·collective·PDL 보존

두 실제 호출부 모두 `d=4*dh+(lane>>3)`이며 `dh=k&1`은 warp 전체에 같다. `lane>>3∈[0,3]`이므로 `d>=4`는 정확히 `dh==1`이다. 하위 네 자릿수는 shuffle 참여 0, 상위 네 자릿수는 전체 32 lane이 `0xffffffff`로 width8 shuffle에 참여한다. CPU 실행에서도 모든 입력의 호출 mask를 확인했다. d5만 결과를 사용하는 것과 d5만 호출하는 것을 구분했다.

loader와 cold fill의 실제 STSM 주소를 각각 전수 열거했다. 두 생산자는 각각 8,192 u32, 즉 32 KiB를 정확히 한 번 채우며 주소별 데이터 소유자가 같다. 고정 128 grid와 1,024 unit의 배정도 정확히 한 번이다. 두 호출부의 raw 전체 읽기 → memory compiler barrier → pack → STSM 순서가 부모와 같다. 실제 native에서도 loader 32개와 cold fill 16개의 raw LDG가 각 pack의 첫 SHFL보다 앞선다.

conv 본문, f2/i1/CRT 본문, graph, 예열 본문의 source byte는 부모와 같다. T0 2 KiB shared 보관, 두 입력 버퍼의 full/empty 장벽, named barrier, PDL release/wait 위치와 A-stash 수명은 바꾸지 않았다. 이 검토가 GPU 스케줄 실행을 대신하지는 않지만, 변경이 이 제어·주소 경로를 건드리지 않았다는 것은 전체 diff로 확인했다.

## native 자원과 분기 증가

최종 sm_120a native 및 compute_120 PTX를 읽었다. f2/i1/CRT/CRT8 네 커널은 부모와 raw 기계어가 완전히 같다. conv는 96 레지스터·stack/local 0이며, static shared 1,056 B와 dynamic shared 100,352 B를 유지한다. 128 B 반올림 후 합계 101,504 B로 기존 102,400 B 한도 안이다. f2는 기존 128 레지스터·32 B stack 그대로이며 spill과 A-stash 왕복이 제거된 것이 아니다.

정적 집계는 P와 UP predicate를 모두 포함한다. 원래 공용 파서가 양쪽에서 동일하게 빠뜨렸던 `@!UP` 11개를 포함한 수치다.

| 구역 | QICT | sign | 차이 |
|---|---:|---:|---:|
| fast loader non-NOP | 871 | 1,069 | +198 |
| fast compute non-NOP | 1,227 | 1,328 | +101 |
| collective fallback non-NOP | 1,415 | 486 | −929 |
| 전체 non-NOP | 3,513 | 2,883 | −630 |
| native 정적 SHFL | 192 | 96 | −96 |
| PTX full-mask width8 SHFL | 96 | 48 | −48 |
| BRA.DIV | 2 | 48 | +46 |
| BRA | 20 | 162 | +142 |
| BSSY / BSYNC 각각 | 4 | 98 | +94 |
| BSSY.RECONVERGENT / BSYNC.RECONVERGENT 각각 | 2 | 50 | +48 |

SHFL의 native 위치는 loader fast 64→32, cold fast 32→16, loader fallback 64→32, cold fallback 32→16이다. 소스 논리 warp 호출은 하위 네 자릿수 2→0, 상위 네 자릿수 2→1이므로 곱당 524,288→131,072로 75% 감소한다. fast/fallback에 복제된 정적 SASS의 50% 감소와 혼동하지 않는다.

새 PTX는 lane에서 유래한 `d`에 대해 `setp.lt.u32 ..., d, 4`를 48곳에 남겼다. native 첫 사례는 `0x6e0`의 일반 predicate P5 설정, `0x9a0` BSSY, `0xb50`의 `@!P5 BRA`, `0xb70` BRA.DIV, `0xb80` SHFL, `0xba0` BSYNC다. 48개의 펼쳐진 shuffle 각각에 BRA.DIV와 재합류 구역이 있고, 부모는 두 큰 묶음에 BRA.DIV 두 개를 사용한다.

**관찰에 따른 해석:** 이 lowering은 수학적으로 균일한 `d>=4`를 활용해 부모처럼 collective를 묶지 못한 형태다. 다만 컴파일러 내부 판단을 직접 관찰한 것은 아니다. 증가한 BSSY 전부를 이 조건 하나에 돌려서는 안 된다. 실제 PTX에는 lane마다 달라지는 `d==0`/`d==5`의 prev 선택 분기도 있고, 이후 XOR·flag 조건도 남는다. warp 공통 dh를 별도 인자로 전달하면 균일성이 더 잘 드러날 가능성은 후속 근거로만 기록한다. 고정 후보는 수정하지 않았고 새 변형·빌드를 만들지 않았다.

GPU 비교에서 정답과 속도를 확인하기 전까지 이 후보는 로컬 검토 통과 상태다. 특히 fast 정적 +299, 기존 f2 stack·A 왕복이 남으므로 셔플 감소만으로 부모의 약 4 ms 손해가 회복된다고 판단하지 않는다.
