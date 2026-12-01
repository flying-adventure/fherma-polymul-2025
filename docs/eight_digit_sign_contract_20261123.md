# QICT 입력의 부호 교환 축소 계약

상태: **수식·입력 배선 계약을 검사했다. 새 CUDA 구현·컴파일·GPU 정답·속도는 미검증이다.** 이 문서는 QICT 결과를 기다리는 동안 확인한 구체 후속 후보다. 서버 실험 추가 여부는 현재 QICT 비교 결과를 받은 뒤 결정한다.

기준은 QICT commit `6e58dcf40266cd4c5ab6af06f33ba222aff255b2`의 `solution/solve.cu`, SHA256 `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64`다. 해당 소스를 읽는 검사기 [sign_contract.py](../work/eight_digit/sign_contract.py)와 원자료 [JSON](data/eight_digit_sign_contract_20261123.json)을 함께 보존한다. 기존 고정 입력1·QICT·측정판 파일은 바꾸지 않았다.

## 이미 있는 최적화와 이번 변경의 구분

QICT는 이미 word를 옮기지 않는다. `e8_pack`은 원래 word에 `e8_masks[d][wd]`를 씌우고, `conv_frag`는 각 byte의 가중치를 `2^(8*(k-off)-shift)`로 만든다. 음수 지수는 소수에 대한 역수로 처리한다. D3에 제안한 경계 mask+역2승 가중치를 QICT에 다시 적용해 제거할 word 이동은 없다.

남은 교환은 자기 digit의 부호와 직전 digit의 부호를 가져오는 두 번의 width8 shuffle이다. 이 계약은 자기 부호를 **제자리 XOR+상수 보정**으로 표현하고, 직전 부호를 가능한 곳에서 같은 lane의 raw에서 읽는다. 새 경계 mask는 필요 없다.

실제 행은 **digit당32B, 두 digit당64B**다. 원본에 남아 있는 16word/64B digit 설명을 현재8분할 배치로 읽으면 안 된다.

## 수식과 보존되는 값

`b_d=ceil(1747d/8)`, `w_d=b_(d+1)-b_d`라 하자. 원본 계수의 해당 구간을 unsigned 정수 `L_d`, 그 구간의 최상위 비트를 `s_d`라 한다. 기존 balanced digit은 다음과 같다.

```
D_0 = L_0 - s_0*2^w_0 + 9699327*s_7
D_d = L_d - s_d*2^w_d + s_(d-1)       (1 <= d < 8)
```

`0<=L<2^w`일 때 다음 항등식이 성립한다.

```
(L xor 2^(w-1)) - 2^(w-1) = L - s*2^w
```

따라서 자기 sign bit를 그 비트가 원래 들어 있는 raw word의 mask 결과에서 뒤집고, 기존 own-flag byte에 `1`을 넣으면 된다. host의 그 flag 계수는 `−2^w mod p`에서 `−2^(w−1) mod p`로 바꾼다. 이전 digit의 부호 및 d0의 최상위 보정은 그대로 더한다. 모든 digit을 합하면 기존과 같이 원래 계수와 `q=2^1747−9699327`에 대해 합동이다.

공통 계수 `2^−e8_shift(d)`, `digit_theta[P]^(d/2)`는 그대로다. B의 추가 계수도 실제 QICT의 다음 식을 그대로 쓴다.

```
gb[P] = (M/p)^−1 * (4N)^−1 * 2^32 mod p
M = 16개 소수의 곱, N = 65536
```

동치는 `mod p` 동치다. 중간 `cv_mod` 출력의 비트 동일성을 요구하거나 확인한 것은 아니다. 기존 범위 계약 안에서 같은 나머지를 제공하는 것이 후속 NTT의 조건이다.

## digit별 원본 메타와 제안 flag

`own 위치`는 해당32B행 시작 기준 bit 번호다. `prev bit`는 첫 raw word 안에서 직전 digit 부호가 있는 bit 번호다. flag 세 칸의 순서는 own/prev/top이다.

| d | 시작 bit | 폭 | 첫 global word | own 위치 | prev bit | 원본 flag byte | 제안 flag byte |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0 | 219 | 0 | 218 | 미사용 | 28/29/30 | 28/29/30 |
| 1 | 219 | 218 | 6 | 244 | 26 | 0/1/2 | 0/1/2 |
| 2 | 437 | 219 | 13 | 239 | 20 | 0/1/30 | 0/1/30 |
| 3 | 656 | 218 | 20 | 233 | 15 | 0/1/30 | 0/1/30 |
| 4 | 874 | 218 | 27 | 227 | 9 | 0/29/30 | **29/0/30** |
| 5 | 1092 | 219 | 34 | 222 | 3 | 28/29/30 | 28/29/30 |
| 6 | 1311 | 218 | 40 | 248 | 30 | 0/1/2 | 0/1/2 |
| 7 | 1529 | 218 | 47 | 242 | 24 | 0/1/2 | 0/1/2 |

`e8_meta[4].w`만 `1973504 → 1966109`로 바뀐다. x/y/z와 모든 `e8_masks`는 유지한다. host `flags[4]`도 함께 `{29,0,30}`으로 바꾼다. 두 변경을 한쪽만 적용하면 zero 입력부터 틀린다.

실제16소수의 scalar byte 계수는 JSON에 `[digit][prime index][physical row byte]` 순서로 모두 저장했다. 원본 A/B 각4096개, 제안 A/B 각4096개다. 실제 바뀌는 계수는 A144개·B144개이며, 표 크기와 MMA 차원은 변하지 않는다.

## 두 입력 경로에 적용할 변경 지점

기준 소스의 `e8_pack`은543–562행, loader 호출은625–666행, cold fill 호출은673–701행, host `conv_frag`는3049–3074행에 있다. 변경 순서의 의미는 다음과 같다.

1. `raw`는 읽은 원래 word로 보존한다. d0의 top sign도 이 raw에서 읽는다.
2. `v = raw & e8_masks[d][wd]`를 만든다.
3. `wd == (m.y >> 5)`인 lane만 `v`의 `m.y & 31` bit를 XOR한다. 기존 mask가 이 bit를 포함함을 전 digit에서 검사했다.
4. 제안 own-flag byte에 `1`을 넣는다. 기존 own shuffle과 own 추출은 없어진다.
5. d1/2/3/4/6/7의 prev flag는 word0에 있다. 그 byte를 쓰는 lane이 자기 `raw`의 `m.z` bit를 읽는다. d0의 prev는0이다.
6. d5의 prev만 별도의 교환 결과에서 가져온다. 아래 collective 참여 조건을 지킨다.
7. d0의 top flag는 원래 `wd7`이 읽은 global word54의 bit18을 byte30에 넣는다. `e8_load`의 word54 재사용과 이 추출은 그대로다.
8. host own-flag의 지수만 `w → w−1`로 바꾸고 d4 flag 위치를 함께 바꾼다. 나머지 payload·prev·top·공통 정규화 계수는 유지한다.

두 호출부에서 helper가 동일하게 바뀌어야 한다. I의 `모든 e8_load → compiler memory barrier → 모든 e8_pack → stmatrix` 순서, global 읽기 주소, shared 주소식, ring 장벽, T0 상주 공간은 변경 대상이 아니다.

## d5 교환의 참여 조건과 남기는 이유

현재 두 호출부의 `d=4*dh+(lane>>3)`, `wd=lane&7`에서 `dh`는 warp 전체에 같다. 따라서 `d>=4`도 warp 전체에 같은 조건이다. **상위 네 digit일 때 모든32lane이 `full-mask, width8, sourceLane0` 교환에 참여**하고, d5만 그 결과를 prev flag에 쓴다. 하위 네 digit은 교환하지 않는다.

d5는 lane8–15이며 실제 필요한 전달은 lane8의 raw word0에서 lane15의 flag word7로 간다. `if(d==5)` 안에서 full-mask 교환을 호출하는 것은 금지다. 그 분기는8lane만 참여하므로 `0xffffffff` 참여 계약을 만족하지 못한다. 일부 lane이 계산 결과를 쓰지 않는 것과 collective에 참여하지 않는 것은 다르다. 새 호출부·조기 return·다른 digit 배치에서는 이 전제를 다시 확인해야 한다.

d5의 첫 byte는 payload가 bit4부터 시작하고 prev가 bit3이다. 같은 byte의 가중치를 `1/16`로 두면 payload bit4는1이지만 prev bit3는1/2가 된다. prev에는1이 필요하므로 host의 단일 byte 계수만으로 둘을 동시에 맞출 수 없다. 해당 word 안에는 완전히 빈 byte도 없다. **현재 raw 배치와 다른 비트 연산을 추가하지 않는 계약에서는 d5 교환을 남긴다.** 모든 가능한 재포장 방식에서 교환이 필수라는 일반 하한을 주장하지 않는다.

자기 sign 역시 host 계수만 바꿔 제거할 수 없다. d0의 마지막 payload byte27에서 값1은 `2^216`, sign 값4는 `−2^218`이어야 한다. 한 계수를 곱하는 것만으로 두 요구를 만족할 수 없고, 위의 XOR+상수 항이 필요하다.

## 재현 검사와 범위

저장소 루트에서 다음 명령을 실행한다. 기본은 고정 commit의 소스를 읽는다. `--source /.../solve.cu`로 같은 SHA의 산출물을 지정할 수도 있다.

```
python3 work/eight_digit/sign_contract.py
```

검사기는 새 CUDA나 표 바이너리를 만들지 않고 이 문서의 JSON만 갱신한다.

- 0, 전1747개 single-bit, 그 보수, 전256개 digit sign 조합, 고정 난수, q 경계를 합친 중복 없는4000입력. 입력 범위는 canonical `0<=a<q`를 포함하는 `0<=a<2^1747` 전체를 대상으로 한다.
- 실제16소수·θ·A/B 정규화에서 각각512000개, 총1024000개 나머지 동치. balanced digit 식도 별도로 대조한다.
- 모든1747 payload bit의 원본 mask 소유권, XOR bit 포함, flag byte와 payload의 비겹침을 전수 검사한다. 각 bit의 추출·XOR·상수 flag는 고정 배치에서 affine이고 OR의 대상 bit가 겹치지 않는다. 따라서 0과 전 bit basis 비교가 이 모델의 전 입력 동치를 지지한다. 새 CUDA의 실제 식과 배선은 별도 검토 대상이다.
- 최상위 word의 미사용13bit를 바꾼624행 검사에서 영향이 없다. d0 word54 재사용도 모델에 포함한다.
- cold fill과 loader의 기존 shared 주소식은 각각32768B를 중복·누락 없이 쓴다. 64 logical word 읽기/계수와 digit당32B를 유지한다. 실제 stmatrix 구현을 새로 검증했다는 주장은 아니다.
- d5 prev 삭제, d0 top 삭제, XOR 뒤 old own 계수 사용, d4 host flag 미이동을 검출한다. d5-only full-mask 참여도 거부한다.

부호 반전 뒤에도 A의 각 byte는0..255, host 계수도0..p−1이다. 각 byte 부분합의 보편 상한은 `32*255²=2080800`, `lo/hi`의 상한은 그257배인534765600으로 기존 `lo,hi<2^31` 계약 안에 있다. 소수 집합과 `cv_mod`의 기존 오차·출력 범위 전제는 바뀌지 않는다. 이는 시간 측정이나 새 native 검증을 대신하지 않는다.

## 비용 판정과 다음 관문

소스상의 shuffle은 하위 네 digit에서2→0, 상위 네 digit에서2→1이다. 1024unit·unit당256개의 warp pack 호출을 기준으로 곱 하나당524288→131072회, **소스 교환 호출75% 감소** 모형이다. 새 XOR·상수 flag·조건 분기 비용이 생긴다. ptxas가 실제로 무엇을 만들지 확인하지 않았으므로 이것을 명령 감소율이나 실행 시간 단축률로 읽으면 안 된다.

후속 구현은 계약과 독립 수식/주소 검토가 고정된 뒤 별도 담당이 수행한다. 실제 두 helper 호출부의 참여 조건, host/device flag 일치, byte 계수, 범위, native 자원·다른 커널 보존을 먼저 검사해야 한다. GPU에서는 극단·독립 정답·전체 출력 및 동일 실행의 QICT 기준 비교가 필요하다. 이 계약만으로 서버 접수나 속도 채택을 결정하지 않는다.
