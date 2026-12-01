# D3 입력2 독립 검토

**로컬 수식·실제 host 표/helper·주소·native 검토 통과. GPU 전체 정답과 속도는 미검증이다.** 차단할 오류를 찾지 못했다. 입력1에 추가됐던 word 교환과 funnel shift를 없애고, mask 뒤의 raw 위치를 host 계수로 보정하는 구현이다. R보다 빨라졌다는 판정은 하지 않는다.

고정 소스는 `/tmp/fherma-asymmetric-masked-input-20261123/src/solve.cu`, SHA256 `491b1fe3a9e30314fd7b0cdfe5b6a34d7d03a185fe857e209295a3bf2893b977`이다. 원판은 `07df798f15e4f64431f964e65b5b5a370c061d68`, 소스 SHA256 `a3284910b4a8091e81b1029e759c6362066c6b5b91e288cc870bd08c5176af10`이다. 구현자 문서는 [asymmetric_digit_masked_input_20261123.md](asymmetric_digit_masked_input_20261123.md), 독립 재현 코드는 [review_masked_input.py](../work/asymmetric_digit/review_masked_input.py), 결과는 [검토 JSON](data/asymmetric_digit_masked_input_review_20261123.json)에 있다.

이 단계는 **31소수, 네 자릿수의 점별 곱·역변환, 기존 CRT를 모두 유지**한다. Q48과 마지막 출력 생략은 연결하지 않았다. 검토자는 후보 CUDA·기존 고정 파일·서버 큐·git을 수정하지 않았다.

## 입력과 host 계수의 대응

`D_d=(x>>(437d)) & (2^width_d−1)`이다. 각 자릿수 행은64B이고 기존 word 위치를 유지한다. mask 뒤의16word 행을 큰 정수로 해석하면 `D_d << shift_d`가 된다. host의 physical byte k 계수 `2^(8k−shift_d) mod p`가 이 이동을 정확히 상쇄한다.

| d | 첫 global word | shift | width | 첫 word mask | 마지막 유효 word와 mask |
|---:|---:|---:|---:|---|---|
| 0 | 0 | 0 | 437 | `FFFFFFFF` | wd13: `001FFFFF` |
| 1 | 13 | 21 | 437 | `FFE00000` | wd14: `000003FF` |
| 2 | 27 | 10 | 437 | `FFFFFC00` | wd13: `7FFFFFFF` |
| 3 | 40 | 31 | 436 | `80000000` | wd14: `0007FFFF` |

사이 word는 전32bit를 유지하고 마지막 유효 word 뒤는0이다. 실제 helper는 소스110–117행과544행이다. shift는0..31, 마지막 비트 수는21/10/31/19라 이 고정 네 자릿수에서32bit 폭 이상 shift나 음수 shift는 없다. word0이 tail까지 포함하는 짧은 자릿수를 지원하는 일반 함수로 해석하지 않는다.

두 생산자는 각각612–630행과657–664행에서 같은 시작 word·mask를 사용한다. loader의32행과 cold fill의16행을 읽은 뒤 mask를 적용하고 기존 stmatrix에 전달한다. collective 호출이 추가되지 않았으므로 입력1의 full-mask/부분 warp 참여 문제도 발생하지 않는다. `CV_CPA`는 static assertion으로 제외했다. 직접 cp.async 경로가 mask를 건너뛰는 구성은 빌드할 수 없다.

host는2899행에서 `dsh={0,0,0,0}`, 2908행에서 실제 폭437/437/437/436을 사용한다. 3058행과3089행의 두 계수 생성 경로가 모두 음수 지수를 소수에 대한 역수로 처리한다. A는 위 가중치, B는 여기에 기존 `(M31/p)^−1 * N^−1 * 2^32 mod p`를 곱한다. 소수는 모두 홀수이므로2의 역수가 존재한다. 기존 소수 생성 코드·조건은 그대로이고, 실제31소수와 CRT dump가 원판과 byte 단위로 같다.

실제 packed B의65536B를 별도 lane/byte 식으로 풀었다. A/B·4digit·32prime slot·64byte의 **16384개 scalar 계수**가 위 식과 일치한다. 사용하지 않는32번째 prime slot은0이다. 활성31소수에서는64byte 모두 계수가 비영이며, 행의 mask가0인 부분은 입력이0이므로 합에 영향을 주지 않는다.

## 주소·guard와 기존 실행 경로

모든1747 payload bit를 전수 연결했으며 중복·누락이 없다. 독립2811입력에서 네 행은 정확히 `D<<shift`이고 재결합은 원래 x와 같다. 각 digit의 mask 밖301bit와 최상위 미사용13bit·뒤의 두 guard word64bit를 독립으로 바꿔도 유효 출력은 변하지 않는다.

**d3 wd14는 유효하다.** global word54의 하위19bit를 보존한다. 입력1의 “wd14/15 모두0” 설명을 재사용하면 안 된다. wd15만 mask0이며 global word55를 읽는다. 마지막 계수에서 최대 word offset은 `65536*55=3604480`, 기존 `s->words*4+256` 할당의64 guard word 중 첫 word다(3298–3299행). 이 word 값에 출력이 의존하지 않는다.

원본에 남은 “계수 밖 word는0 계수를 만난다”는 주석은 입력2에 맞지 않는다. **이번 guard 독립성은0 host 계수가 아니라0 입력 mask에 의존한다.** 구현자 문서에도 이 차이를 명시했다. 추가 guard 할당이나 입력 메모리 읽기는 만들지 않았다. 계수당64 logical word를 읽되 d3 시작 주소는 기존 R의41에서40으로 바뀐다. 따라서 실제 memory transaction의 시간 영향은 별도 측정 대상이다.

원판의 shared swizzle 기대식과 실제 stmatrix lane/레지스터 공급 관계를 별도로 연결했다. loader와 cold fill 각각8192u32가 같은32768B에 같은 `(digit,row,word)`로 저장된다. 운영128/188을 포함한10개 grid에서16384개의 `(unit,job)`이 정확히 한 번 처리된다. 188grid는1200개 load segment, 128grid는1024개다. 여러 CTA가 같은 tail unit을 읽고 다른 job을 처리하는 기존 동작을 출력 중복으로 세지 않는다.

GEMM·NTT·최종 store를 포함하는 conv compute 본문은 원판 소스와 동일하다. host 표의 내용 외에 뒤 단계의 차원·정규화·CRT 출력 구조를 바꾸지 않았다.

## 실제 helper 출력과 산술 범위

CUDA에서 추출된 `cv_masked_word/shift/bits/mask/input` 및 `cv_mod`의 함수 본문이 host 검증 C++와 문자열 단위로 같음을 확인했다. 구현자는 실제 C++를 ASan/UBSan으로 실행했다. 검토자는 그 입력·출력과 실제 표를 읽어 독립 큰정수 식으로 **3799입력·942152개 나머지**를 다시 대조했다. 모두 `<2p`이고 기대 나머지와 일치했다. 이는 GPU의 실제 mma/ldmatrix 실행 검증은 아니다.

실제 C++의 한 문장만 변경한 세 변이를 다시 읽고 별도 정답으로 오류를 집계했다.

| 변이 | 입력 수 | 틀린 나머지 |
|---|---:|---:|
| 입력 mask 삭제 | 5 | 868 |
| host 역2승 삭제 | 5 | 558 |
| d3 시작 word41로 복귀 | 5 | 310 |

새 계수도0..p−1이므로 A/B의 byte는 각각0..255다. 64항의 byte 부분합은최대4161600, 조합한 `lo,hi`는최대1069531200으로 `2^31`보다 작다. `n=hi+(lo>>16)`의 상한은1069547519 `<2^30`이고 uint→FP32 반올림 오차는최대32다.

실제31소수·실제 FP32 역수로 다음 유리수 상한을 계산했다. `a`는 FP32로 보관한 `65536/p`다.

```
epsilon <= 65535/p + 32*|a| + n_max*|a−65536/p|
        <= 0.005845765920564641
```

magic-FMA의 정수 반올림을 포함하면 결과는 약 `(0.494154234p, 1.505845766p)` 안이다. FMA에서 더하는 값은 같은 단위 간격1의 FP32 구간 안에 있고, 명시된 `__fmaf_rn`과 원본 `cv_mod` 본문은 바뀌지 않았다. 따라서 새 입력/계수에도 기존 나머지 연산 범위가 적용된다. 실제 계수 곱의 보수적 `|C_k|/M31` 최대도약0.000069949 `<1/32`다. 이 수식은 일반 CUDA 실행 정확성을 대신하지 않는다.

## native 결과와 판정 한계

| 항목 | R | 입력2 |
|---|---:|---:|
| conv 일반 레지스터 | 96 | 96 |
| conv stack/local | 0/0 | 0/0 |
| conv static non-NOP | 1473 | 1513 |
| 입력 SHFL / collective | 0/0 | 0/0 |
| `LDG.E.NA` / `STSM.16.M88.4` 정적 수 | 48/16 | 48/16 |

나머지 `k_f2`, `k_i1`, `k_crt`, `k_crt8`은 원판과 raw 기계어가 같다. 실행파일 SHA256은 `aacd5b970200b886d9bc42beb01802a3859388bd23d42a06f622e20e87ab9830`이다. 입력1의1943개 static non-NOP보다 줄었지만 R 대비40개가 더 있다. 이 차이나96레지스터 유지 자체로 속도를 예측하지 않는다. 새 host 가중치와 d3 주소의 효과까지 같은 GPU 실행에서 비교해야 한다.

이 검토는 **입력2 로컬 관문 통과**다. 아직 전체128곱 GPU 극단·일반 시드·반복 호출과 시간 비교는 하지 않았다. Q48/30소수 마지막 채널을 합치는 별도 단계, 그때 필요한 fallback 조건도 이번 통과에 포함하지 않는다. 현재 입력2 자체는 기존31소수 CRT/fallback을 유지한다.

재현은 고정 산출물이 있는 환경에서 `python3 work/asymmetric_digit/review_masked_input.py`로 수행한다. 새 CUDA·컴파일·GPU 실행 없이 검토 JSON만 쓴다. 소스·실제 host 산출물·native dump·구현자 고정 파일 해시는 JSON에 기록했다.
