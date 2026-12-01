# D3 입력2: raw 경계 mask와 호스트 역2승 가중치

**입력 word를 이동하거나 셔플하지 않고 정확한 437/437/437/436비트 자릿수를 변환하는 로컬 구현을 완성했다.** 실제 두 생산자와 호스트 표·변환 helper 검사를 통과했고, `k_conv`는 **96레지스터·stack/local 0**을 유지한다. 나머지 네 계산 커널은 운영 기준 R과 raw 기계어가 같다. GPU 전체 정답과 속도는 아직 미측정이다.

이 단계는 입력 비용을 따로 확인하기 위한 판이다. Q48 CRT, 마지막 d3/P30 점별 곱·역변환 생략은 연결하지 않았다. 31소수·네 출력·기존 CRT·그래프와 전송을 유지한다. 기존 입력1 파일은 고정된 채로 남겼고 서버 접수·커밋·푸시는 하지 않았다.

## 고정 대상과 재현

| 항목 | 값 |
|---|---|
| 기준 commit | `07df798f15e4f64431f964e65b5b5a370c061d68` |
| 기준 source SHA256 | `a3284910b4a8091e81b1029e759c6362066c6b5b91e288cc870bd08c5176af10` |
| 입력2 source SHA256 | `491b1fe3a9e30314fd7b0cdfe5b6a34d7d03a185fe857e209295a3bf2893b977` |
| 실행파일 SHA256 | `aacd5b970200b886d9bc42beb01802a3859388bd23d42a06f622e20e87ab9830` |
| 산출물 | `/tmp/fherma-asymmetric-masked-input-20261123` |

생성기 [masked_input_generate.py](../work/asymmetric_digit/masked_input_generate.py), 검증기 [masked_input_verify.py](../work/asymmetric_digit/masked_input_verify.py), 원자료 [JSON](data/asymmetric_digit_masked_input_20261123.json)을 함께 보존한다. 저장소 루트에서 재현한다.

```sh
python3 work/asymmetric_digit/masked_input_generate.py all
python3 work/asymmetric_digit/masked_input_verify.py
```

Docker `fherma-cuda-cmake:12.8.1`과 호스트 `clang++`가 필요하다. 고정 입력1 생성기의 빌드 함수만 가져와 메모리 안에서 산출물 경로를 입력2로 지정한다. 입력1 파일·산출물은 수정하지 않는다. 원판도 동일 git 커밋에서 입력2의 `baseline/` 아래 빌드한다. native `sm_120a`와 `compute_120` PTX를 최종 링크했다.

## 식과 실제 두 생산자

`D_d = (x >> (437*d)) & ((1<<width_d)-1)`라 하자. 시작 word와 shift는 각각 `[0,13,27,40]`, `[0,21,10,31]`이고 폭은 `[437,437,437,436]`이다. 원래 word의 해당 비트만 mask하면 16word 행의 정수 값은 **`D_d << shift_d`**다.

호스트에서 physical byte k의 계수를 `2^(8k−shift_d) mod p`로 만들면 byte 합은 정확히 `D_d mod p`가 된다. 음수 지수는 모듈러 역수로 계산한다. B에는 기존의 `gb=(M31/p)^−1 * N^−1 * 2^32 mod p`를 추가로 곱한다. 이 가중치가 이동을 상쇄하므로 수학적 추가 이동 `dsh`는 0이며, 소수 선택의 자릿수 폭 `bd`는 실제 폭을 쓴다.

| d | word0 mask | 중간 full word | 마지막 유효 word / mask | 그 뒤 |
|---:|---:|---|---|---|
| 0 | FFFFFFFF | wd1..12 | wd13 / 001FFFFF | wd14/15=0 |
| 1 | FFE00000 | wd1..13 | wd14 / 000003FF | wd15=0 |
| 2 | FFFFFC00 | wd1..12 | wd13 / 7FFFFFFF | wd14/15=0 |
| 3 | 80000000 | wd1..13 | wd14 / 0007FFFF | wd15=0 |

기존 loader의 32행 레지스터 묶음과 `CV_FILL0`의 16행 묶음 모두 실제 `cv_masked_input(value,mask)`를 호출한다. helper는 `value & mask` 한 식이며 데이터 word의 shift·funnel·셔플은 없다. mask 자체를 만드는 정수 shift는 남는다. 기존 stmatrix 저장과 이후 GEMM·NTT·res 저장 본문은 소스가 같다. cp.async 직접 생산자는 mask를 거치지 않으므로 `static_assert(!CV_CPA)`로 제외한다. 입력은 `qbits==1747`을 검사한다. e8 균형 분할 코드는 사용하지 않는다.

host의 두 가중치 생성 분기 모두 64byte 전체에 역2승 계수를 둔다. 실제 활성 CV_QUAD 표의 31소수 계수와 pad P31의 0을 포함한 scalar 16,384개를 독립 정수 식으로 확인했다. A/B의 65,536B packed 표 크기와 MMA 차원은 유지한다. 소수와 기존 CRT 초기화 dump는 R과 byte 단위로 같다.

## 경계·tail·공유 메모리

**d3의 wd14는 유효하다.** global word54의 하위 19bit가 남고, wd15가 읽는 global word55만 mask 0으로 버린다. 입력1의 wd14/15 모두 0이라는 성질을 이 판에 가져오면 틀린다.

마지막 계수의 최대 읽기 offset은 `65536*55=3604480`, 즉 기존 256B guard의 첫 word다. 중간 계수에서는 다음 계수의 첫 word를 읽을 수도 있지만 mask 0이므로 결과에 들어가지 않는다. host가 이제 64byte 전체에 비영 가중치를 두므로 **원판의 “범위 밖 word는 0 계수와 만난다”는 주석은 입력2에 맞지 않는다.** guard 독립성은 입력 mask가 보장한다. 실제 helper 검사에서는 guard를 무작위 값으로 채웠다.

두 생산자의 stmatrix lane 배치를 전수 열거했다. 각각 8,192개 u32 store가 32,768B unit을 정확히 한 번 덮고 `(digit,row,word)` 대응이 같다. 1,024개 unit과 10개 grid의 실제 tail 식에서 16,384개 unit-job이 각각 한 번 처리됨을 확인했다. tail 일부 unit을 여러 CTA가 읽는 기존 동작은 그대로다.

| grid | load segment / 곱 | 새 mask의 warp 연산 / 곱 | 입력용 셔플 / 곱 |
|---|---:|---:|---:|
| 128 | 1,024 | 262,144 | 0 |
| 188 | 1,200 | 307,200 | 0 |

이것은 실제 source의 작업량 모형이다. 읽는 word 수와 주소는 mask 방식에 맞춰 d3 시작만 41→40으로 바뀌며, 추가 전역 읽기는 없다. 메모리 transaction·cache와 GPU 실행시간은 측정하지 않았다.

## native 결과

| 커널 | 레지스터 | stack/local | R과 raw 기계어 |
|---|---:|---:|---|
| k_conv | 96 | 0 / 0 | 변경 |
| k_f2 | 123 | 0 / 0 | 동일 |
| k_i1 | 80 | 0 / 0 | 동일 |
| k_crt | 122 | 0 / 0 | 동일 |
| k_crt8 | 124 | 0 / 0 | 동일 |

conv의 static non-NOP는 R의 1,473개에서 **1,513개(+40)**가 됐다. 입력1은 1,943개였지만 그 수에는 셔플의 대체 경로가 포함되므로 차이를 그대로 실행 비용으로 빼지 않는다. 입력2의 conv에는 SHFL이 없고 R 역시 SHFL이 없다. LOP3 등 mask·주소 계산의 변화는 원자료의 opcode 차이로 남겼다. 이 결과는 자원·구현 관문 통과이며 속도 이득의 증거가 아니다.

## 실제 helper·호스트 정답과 범위

실제 source의 mask 함수·입력 helper·`cv_mod`·호스트 초기화를 C++로 추출했다. 실제 packed B의 byte를 풀어 scalar GEMM을 계산하고, 실제 `cv_mod`를 실행했다. ASan/UBSan을 사용했고 음수 지수는 독립 Python `pow(2,exponent,p)`와 대조했다.

- 0, 1, q−1, q−2, 전 1,747개 single-bit, 고정 난수 2,048개를 합한 **3,799입력**에서 raw 행이 정확히 `D<<shift`이고 원래 계수를 재구성함을 확인했다.
- A/B × 31소수 × 네 자릿수의 **942,152개 실제 cv_mod 출력**이 기대 나머지와 일치했다. 모두 `<2p`였고 관측 최대는 `1.500203221337621p`다.
- 실제 문장 변이 5입력에서 mask 제거는 868개, host inverse shift 제거는 558개, d3 시작을 41로 되돌림은 310개 잘못된 나머지를 검출했다.

유한 검사와 별도로 보편적인 byte 범위를 계산했다. 각 byte 부분합은 최대 `64*255²`, `lo/hi`는 최대 `H=64*255²*257=1069531200<2^31`이다. `n=hi+(lo>>16)`의 상한은 1069547519로 `2^30`보다 작아 float RN 변환 오차가 32 이하다.

실제 31소수에서 host reciprocal을 binary32 값 그대로 Fraction으로 바꾸어 다음 몫 오차를 계산했다.

```
error <= nmax*abs(inv16 − 65536/p) + 32*inv16 + 65535/p
max(error) = 0.005845765920564641
```

magic FMA의 합이 binary32 간격 1인 구간에 남는 것도 확인했다. 정수 반올림까지 포함한 `cv_mod` 결과는 약 `0.494154234p..1.505845766p` 안에 있어 기존 `<2p` 전제를 만족한다. 음수 지수의 host 계수도 canonical `0..p−1`이므로 byte 범위를 깨지 않는다. 이 증명은 현재 실제 helper의 명시적인 RN/FMA 순서에 관한 것이며 함수를 임의 재결합한 코드에 자동 적용하지 않는다.

실제 GPU ldmatrix/mma·스케줄·전체 128곱 pipeline·극단 입력 채점과 속도는 아직 실행하지 않았다. 독립 검토는 별도 `asymmetric_digit_masked_input_review_20261123` 문서로 보존한다. 입력2 검토가 고정된 뒤 root가 Q48·마지막 채널 생략을 연결할 다음 단계를 정한다.
