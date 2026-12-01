# QICT 입력 부호 교환 축소: 로컬 프로브 고정

판정은 **실제 helper·host 상수·native 자원 검사를 통과한 미측정 프로브**다. GPU 전체 정답과 속도는 확인하지 않았다. 부모 QICT의 서버 결과가 R보다 3,947~4,048 µs 느려 8분할을 주력에서 내린 뒤이므로, 이 프로브는 로컬 증거만 보존하고 새 조합·서버 접수로 이어가지 않는다.

## 1. 고정 대상과 변경 범위

- 부모: `6e58dcf40266cd4c5ab6af06f33ba222aff255b2`, `/tmp/fherma-eight-qict-20261123`.
- 부모 `solve.cu` SHA: `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64`.
- 프로브: `/tmp/fherma-eight-qict-sign-20261123`.
- 프로브 `solve.cu` SHA: `74c94c1897a6355781fb0cf401eb984d3a6d582f1d7f70a3a006e50a2927ebad`.
- native 실행 파일 SHA: `cb64a9a18b58b8e0447fc8c073ab63ff2c7970aa6a6e2d30c19867dafcafba45`.
- 생성기: [`sign_generate.py`](../work/eight_digit/sign_generate.py).
- 검증기: [`sign_verify.py`](../work/eight_digit/sign_verify.py).
- 고정 원자료: [`eight_digit_qict_sign_20261123.json`](data/eight_digit_qict_sign_20261123.json).

구현 전 [부호 계약](eight_digit_sign_contract_20261123.md)과 [독립 수식·host 검토](eight_digit_sign_contract_review_20261123.md)의 통과를 확인한 뒤 root의 명시적 구현 통지를 받았다. 계약 JSON SHA는 `058886e88e9693cc089b103e5651256e71fc6ec7ab8dbc55d1f77ef832173ee0`이다. 두 계약의 통과 범위를 새 CUDA의 GPU 통과로 확대하지 않는다.

소스 변경은 `e8_pack`, `e8_meta[4].w`, host `conv_frag`의 d4 flag 배치와 own 계수 지수뿐이다. `e8_load`, 주소 계산, I의 32/16개 raw 선발행 후 pack 순서, STSM, 2 KiB T0 공유 보관, PDL와 graph, 예열은 부모 소스와 같다. f2/i1/CRT/CRT8 네 커널은 최종 native raw 기계어도 같다.

## 2. 실제 부호 계약

자릿수 폭은 `[219,218,219,218,218,219,218,218]`이다. `L − s·2^w = (L xor 2^(w−1)) − 2^(w−1)`를 사용해 자기 부호를 다른 lane에서 읽어 오지 않고 원래 payload 위치에서 XOR한다. own flag에는 상수 1을 넣고 host 가중치는 `−2^w`에서 `−2^(w−1)`로 바꾼다.

이전 자릿수 부호는 d1/2/3/4/6/7에서 목적지 lane의 원래 raw word로 읽는다. d4의 own/prev flag byte는 `{0,29,30}`에서 `{29,0,30}`으로 교환한다. d5만 width8의 lane0 값이 필요하다. shuffle은 `if (d>=4)` 안에서 전체 32 lane이 `0xffffffff`로 참여하고 d5만 결과를 사용한다. `if(d==5)` 안에서 full-mask shuffle을 호출하지 않는다. 두 실제 호출부의 `d=4*dh+(lane>>3)`에서 `dh`가 warp 전체에 같으므로 이 조건은 warp 안에서 균일하다.

d0의 word7은 기존처럼 global word54를 읽고 bit18을 top flag에 넣는다. d0의 prev=0, own byte28, prev byte29, top byte30을 유지한다. raw는 XOR 전에 별도로 보존해 prev/top 추출에 쓴다. 소수·θ·`2^-e8_shift`·B의 `gb`·`1/(4N)` 정규화는 바꾸지 않았다.

## 3. 실제 helper·host 검사

실제 새 CUDA에서 `e8_load`, `e8_pack`, `cv_mod`를 추출해 CPU에서 실행했다. GPU load와 shuffle만 주소·참여 조건을 검사하는 CPU 함수로 대체했다. 실제 host 초기화 본문 전체도 새 CUDA에서 추출해 17개 표를 다시 만들었다. 두 C++ 실행에 ASan/UBSan을 사용했다.

| 검사 | 결과 |
|---|---:|
| 입력 | 4,000개 |
| 포함 범위 | 1,747개 전 basis와 보수, 256개 부호 조합, 256개 무작위, 0/최댓값/q 경계 |
| 실제 pack word와 새 byte 계약 | 256,000개 일치 |
| 실제 raw 읽기 | 256,000개, 모든 주소 word0..54 |
| A/B 나머지와 독립 큰정수 자릿수 식 | 1,024,000개 일치 |
| 상위 네 자릿수 shuffle lane 참여 | 매 행 정확히 `0xffffffff` |
| 하위 네 자릿수 shuffle 참여 | 0 |
| 새 scalar host 계수 | 8,192개가 고정 계약과 일치 |
| 원래 scalar host 계수 | 8,192개도 부모 계약과 대조 |
| 바뀐 scalar 계수 | A144개, B144개 |
| 초기화 표 | bfA/bfB 두 개만 변경, 나머지 15개 byte 동일 |

입력 포장 byte 자체가 부모와 같아야 하는 변경은 아니다. 새 byte와 새 host 계수를 함께 적용한 나머지가 원래 balanced digit 및 θ/배율/gb 식과 같아야 한다. 실제 INT8 byte 성분 누산을 재구성하고 실제 `cv_mod`를 통과한 값까지 대조했다.

입력에 무관한 누산 상한은 byte 성분마다 `32·255²=2,080,800`, 합친 lo/hi마다 `32·255²·257=534,765,600<2^31`이다. 시험에서의 최대 lo/hi는 각각 289,967,456 / 71,079,770이었다. 기존 cv_mod의 범위 계약과 나머지 보존을 유지한다. 시험 표본을 전 입력 증명으로 부르지 않으며, 모든 입력의 대수·바이트 배선 증명은 앞의 고정 계약에 연결한다.

## 4. native 자원과 비용

CUDA 12.8.1의 `sm_120a` native + `compute_120` PTX 링크를 완료했다. conv는 **96 레지스터, stack/local 0**이다. static/driver shared 1,056 B와 기존 dynamic 100,352 B는 유지된다. 128 B 단위 반올림 후 총 101,504 B로 기존 관문 102,400 B 안이다. f2의 기존 128레지스터·32 B stack, A 보관 왕복과 PDL release 위치는 그대로다.

| 정적 SHFL 위치 | 부모 | sign |
|---|---:|---:|
| loader fast | 64 | 32 |
| cold fill fast | 32 | 16 |
| loader collective fallback | 64 | 32 |
| cold fill collective fallback | 32 | 16 |
| 합계 | 192 | 96 |

PTX에서는 부모 96곳, 새 판 48곳이며 모두 full-mask·width8이다. SASS는 fast와 collective fallback으로 각각 복제된다. `BRA.DIV` 목적지와 두 EXIT를 사용해 각 구역을 구분했고, 원자료에 모든 SHFL PC를 보존했다. loader의 32개와 cold fill의 16개 raw LDG는 각 pack 묶음보다 먼저 발행되는 순서를 유지한다.

소스 논리 실행에서는 하위 네 조각의 호출이 2→0, 상위 네 조각이 2→1이므로 곱 하나의 warp shuffle 호출은 524,288→131,072로 75% 줄어든다. 이 값은 정적 SASS의 50% 감소와 다른 양이다.

**새 조건·재합류 비용 때문에 전체 정적 감소를 실행 비용 감소로 읽을 수 없다.** 다음은 NOP를 제외하되 uniform predicate를 포함한 실제 정적 개수다. 실행 빈도로 가중한 값이 아니다.

| native 구역 | 부모 | sign | 차이 |
|---|---:|---:|---:|
| fast loader 구역 | 871 | 1,069 | +198 |
| fast compute 구역 | 1,227 | 1,328 | +101 |
| collective fallback 구역 | 1,415 | 486 | −929 |
| 전체 | 3,513 | 2,883 | −630 |

즉 fast 구역의 정적 코드 자체는 합계 299개 증가했다. `BRA.DIV`는 2→48, BSSY/BSYNC와 분기도 늘어난다. fallback이 많이 줄어 전체 코드가 작아진 것이며, 이를 빠른 실행의 증거로 쓰지 않는다. 재사용한 `combine_ic_build.kernels`의 기존 수치 3,502→2,872는 양쪽에서 동일한 `@!UPn` 명령 11개를 빠뜨린다. 새 검증기의 `corrected_static_instructions_without_NOP`와 구역 합계가 이를 포함한다. raw 기계어 hash와 SHFL 개수, 차이 −630에는 영향이 없다. 기존 공용 파서는 이번 작업에서 수정하지 않았다.

## 5. 재현과 종료 범위

```sh
python3 -B work/eight_digit/sign_generate.py generate
python3 -B work/eight_digit/sign_generate.py build
python3 -B work/eight_digit/sign_verify.py
```

산출물에는 `src/solve.cu`, `build/solution`, `build.log`, `sass.txt`, `ptx.txt`, `resources.txt`, `generation.json`, `native.json`, 실제 추출 C++·표·검사 입력과 로그가 있다. 재현은 고정 부모/계약 SHA를 확인한 뒤 자기 `/tmp` 디렉터리에만 쓴다. 검증기는 소유한 JSON 한 개만 갱신한다.

root가 전달한 부모 비교는 R 11,163/11,206, IC 15,455/15,447, QIC 15,209/15,193, QICT 15,211/15,153 µs이며 eta=58 µs다. QICT의 T0 효과는 −56..+18 µs로 확인되지 않았고, R과는 약 4 ms 차이다. 이 sign 프로브에 GPU 정답·시간 표본은 없다. 75%라는 소스 shuffle 감소를 이 격차를 메울 근거로 쓰지 않는다. 새 변형·벤치·접수·커밋·푸시·등록은 하지 않았고 여기서 로컬 고정으로 종료한다.
