# QICT 부호 교환 축소: 독립 계약 검토

**수식·가중치·주소·집단 셔플 참여 조건에서 차단 반례를 찾지 못했다.** 제안은 기존 균형 자릿수와 같은 정수 값을 만들고, 실제 QICT 소수·정규화에서 같은 나머지를 준다. 판정은 `PASS_CONTRACT_ONLY_IMPLEMENTATION_AND_GPU_REQUIRED`다. 새 CUDA, native 자원, GPU 정답·속도는 이 검토 범위가 아니다.

검토 대상은 [부호 교환 축소 계약](eight_digit_sign_contract_20261123.md), 제안 JSON SHA256 `058886e88e9693cc089b103e5651256e71fc6ec7ab8dbc55d1f77ef832173ee0`, QICT 소스 SHA256 `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64`다. 구현자 검사기를 호출하거나 그 packing 함수를 가져오지 않고, 원본의 실제 메타·마스크·호스트 덤프와 별도 큰정수 모형으로 검사했다.

재현은 저장소 루트에서 다음 명령을 실행한다. Python만 사용하며 CUDA·호스트 C++를 컴파일하지 않는다. 고정된 QICT 소스와 QIC의 기존 `host/tables.bin`·`host.cpp`가 필요하다.

```sh
python3 work/eight_digit/review_sign_contract.py
```

검사기 [review_sign_contract.py](../work/eight_digit/review_sign_contract.py)는 이 검토의 [JSON](data/eight_digit_sign_contract_review_20261123.json)만 갱신한다. 기존 QICT·입력1·공용 계획·큐는 수정하지 않는다.

## 수식의 독립 확인

경계는 `[0,219,437,656,874,1092,1311,1529,1747]`이며 폭은 `[219,218,219,218,218,219,218,218]`이다. `L`의 최상위 비트가 `s`이면 그 비트를 뒤집은 값은 `L+(1−2s)2^(w−1)`이다. 따라서 새 own flag의 상수 1에 `−2^(w−1)`을 곱하면 기존 `L−s2^w`와 정확히 같다.

이 항등식은 own XOR와 새 host 계수를 함께 적용할 때 성립한다. XOR만 하거나 host own 계수를 기존 `−2^w`로 남기는 변이는 틀린다. 검토에서는 원본 row의 byte 가중치를 공통 `2^lo` 분모로 올린 정수 계수로 만들고, float나 모듈러 값에 의존하지 않고 자릿수 정수를 복원했다.

최종 자릿수는 기존과 같은 식이다.

```
D0 = L0 − s0*2^w0 + 9699327*s7
Dd = Ld − sd*2^wd + s(d−1)          (d=1..7)
sum(Dd*2^E[d]) = x − s7*q
q = 2^1747 − 9699327
```

payload mask는 모든 입력 비트를 정확히 한 자릿수에 배정하고, flag의 세 byte는 payload와 겹치지 않는다. XOR는 sign bit 하나의 `b`를 `1−b`로 바꾸며 flag OR 역시 비어 있는 bit에 쓴다. 따라서 고정된 packing 식과 가중합은 입력 bit의 affine 함수다. 0과 전 1,747개 단일 bit에서 원본·제안·독립 자릿수 식을 비교한 **1,748건의 기저 검사**는 이 명세 모형의 모든 bit 조합을 설명한다. 미래 CUDA가 이 모형과 같은 식·배선을 실행하는지는 별도로 검토해야 한다.

## 실제 호스트 가중치와 범위

기존 QIC `host.cpp`의 SHA가 저장된 검증 자료와 같고, 그 안의 `conv_frag`가 현재 QICT의 실제 함수와 같은지 먼저 확인했다. 해당 실행이 남긴 packed B를 독립 lane 식으로 풀어 **A/B 합계 8,192개 scalar 가중치**를 검사했다. 실제 16소수·θ·B의 `gb`를 사용했으며, QIC와 QICT의 conv 입력 가중치가 같다는 근거로만 기존 덤프를 재사용했다.

제안 계수는 별도 정수 가중치 식으로 산출했다. 구현자가 고정한 원본/제안 A/B **16,384개 계수와 모두 일치**한다. 변경은 own flag 계수의 반폭 보정과 d4 flag 두 위치뿐이며, `2^−e8_shift(d)`, `θ^(d/2)`, B의 기존 `gb`는 유지한다. 중간 row bytes나 `cv_mod`의 lazy 대표값이 bit 단위로 같아진다는 주장은 하지 않는다.

제안 후에도 입력 byte와 계수의 각 byte는 0..255다. 32항 byte 부분합은 최대 `32*255²=2080800`, `lo/hi`는 최대 `534765600 < 2^31`이다. 소수와 `cv_mod`가 같으므로 기존 오차·출력 범위 증명의 입력 전제를 유지한다. 자릿수 정수 자체가 같아 기존 후속 변환·CRT의 값 범위도 바뀌지 않는다. 새 GPU 실행을 검증했다는 의미는 아니다.

## d4와 d5에서 지켜야 하는 조건

d4의 `{own,prev,top}` byte 위치를 `{0,29,30}→{29,0,30}`으로 바꿔야 한다. 이때 device의 `e8_meta[4].w`와 host의 `flags[4]`를 함께 바꾼다. 새 own byte29와 prev byte0은 모두 mask가 0인 빈 byte이고, own sign bit는 원래 word7의 bit3에 남아 XOR 대상이 된다. 이전 sign은 word0의 raw bit9를 같은 lane에서 직접 읽을 수 있다.

d1/2/3/6/7도 prev byte를 쓰는 lane이 word0의 raw에서 직접 읽는다. **mask를 적용한 v에서 읽으면 이전 sign bit가 이미 지워진다.** 이 오류는 독립 변이 검사에서 검출했다. d0 prev는 0이다.

d5는 word0의 raw bit3을 word7의 flag byte29에 전달해야 한다. 기존 raw 배치와 이 계약에서는 width8 교환을 남긴다. 두 실제 호출부가 `d=4*dh+(lane>>3)`를 사용하고 dh가 warp 전체에 같으므로, `d>=4`는 32개 lane 모두에 동일하다.

| 호출 조건 | 하위 네 자릿수의 참여 mask | 상위 네 자릿수의 참여 mask | 판정 |
|---|---:|---:|---|
| d>=4 | 0 | 0xffffffff | full-mask 조건 충족 |
| d==5 | 0 | 0x0000ff00 | full-mask 호출에 부적합 |

상위 warp의 lane8 raw를 lane15가 쓰지만, 결과를 쓰지 않는 d4/6/7 lane도 호출에는 참여해야 한다. 하위 warp는 교환을 호출하지 않는다. 미래 구현에 조기 return이나 lane별 호출 조건이 추가되면 이 근거를 다시 확인해야 한다. 이 계약은 가능한 모든 재포장에서 d5 셔플이 필수라는 하한 증명이 아니다.

## 최상위 보정·주소·읽기 순서

원본 `e8_load`의 d0 word7은 global word54를 읽는다. 이 word의 mask는 0이고 raw bit18을 d0 top flag에 넣는다. 제안도 이 동작을 유지하므로 원래 `9699327*s7` 보정이 남는다. d0 own XOR는 word6의 bit26에서 일어나며 이 top flag와 겹치지 않는다.

각 계수의 raw 읽기는 기존과 같은 **64개 word**이고 모든 주소는 해당 계수의 word0..54 안이다. guard를 추가로 읽거나 word를 옮기지 않는다. 최상위 word의 사용하지 않는 bit1747..1759를 변형한 624개 row 검사에서 원본/제안 모두 영향이 없었다.

loader와 cold fill의 실제 stmatrix lane 대응을 따로 열거했다. 두 경로 각각 8,192개 u32 store가 unit의 32,768B를 중복·누락 없이 덮고 `(digit,row,word)` 대응도 같다. 원본의 `모든 raw load → compiler memory barrier → 모든 pack → stmatrix` 순서를 확인했으며 이 순서를 보존하는 것이 제안의 조건이다. 이것은 새 native의 명령 순서나 GPU 장벽 실행을 검증한 결과가 아니다.

## 경계 검사·변이·남은 관문

별도 고정 난수와 canonical 입력 `0<=x<q`의 **2,571건**을 사용했다. 0, q−1/q−2, q−δ, 2^1746 경계, 자릿수 경계·sign bit 주변, 전 256개 sign 조합, 512개 난수와 전 단일 bit를 포함한다. 정수 자릿수·q 복원과 A/B 16소수의 **658,176개 나머지 비교**가 모두 일치했다.

다음 여섯 변이는 각각 구체적인 입력에서 검출됐다. 검출 입력은 JSON에 남겼다.

- own XOR 누락
- 새 XOR와 기존 own 계수의 혼용
- d4 위치를 옮기지 않고 prev를 대상 lane raw에서 읽음
- d5 교환을 없애고 word7 raw에서 prev를 읽음
- d0 word54 재사용 제거
- raw 대신 mask 후 값에서 prev를 읽음

따라서 현재 계약은 독립 검토를 통과한다. 소스 수준 교환 호출은 하위 네 자릿수 2→0, 상위 네 자릿수 2→1이다. 새 XOR·상수 flag·조건 분기의 실제 비용, native 셔플 수, 레지스터·spill, 전체 속도는 아직 알 수 없다. **QICT 결과를 받은 뒤 구현 여부를 정하고**, 구현한다면 실제 두 호출부·host/device 표·native 자원·GPU 전체 정답부터 확인해야 한다.
