# 정확한 4분할 입력: D3 1단계 로컬 관문

`07df798f15e4f64431f964e65b5b5a370c061d68`에 **437/437/437/436비트 입력 추출만** 연결했다. 실제 두 입력 생산자, 호스트 변환 가중치, 추출·나머지 helper와 주소 검사는 통과했다. native `k_conv`는 기존과 같은 **96레지스터, stack/local 0**이며 다른 네 계산 커널은 원판과 raw 기계어가 같다. GPU 전체 정답과 시간은 아직 측정하지 않았다.

이 단계는 31소수, 네 출력의 점별 곱·역변환, 기존 CRT를 유지한다. Q48 CRT와 마지막 채널 생략은 연결하지 않았다. 사용자의 우선순위 지시에 따라 전체 D3 연결은 QICT 결과 뒤 root의 다음 지시까지 보류한다. 서버 접수·순위표 등록·공용 큐 변경은 없다.

## 고정 대상과 재현

- 원판 CUDA SHA256: `a3284910b4a8091e81b1029e759c6362066c6b5b91e288cc870bd08c5176af10`
- 입력 변경 CUDA SHA256: `56f542637d34a275bbc278b7508c6b9ef021b287784629763942a576eb0d5cdd`
- 산출물: `/tmp/fherma-asymmetric-exact-input-20261123`
- 생성기: [`work/asymmetric_digit/exact_input_generate.py`](../work/asymmetric_digit/exact_input_generate.py)
- 검증기: [`work/asymmetric_digit/exact_input_verify.py`](../work/asymmetric_digit/exact_input_verify.py)
- 원자료: [`data/asymmetric_digit_exact_input_20261123.json`](data/asymmetric_digit_exact_input_20261123.json)

저장소 루트에서 다음 두 명령을 실행한다. Docker 이미지 `fherma-cuda-cmake:12.8.1`, 호스트 `clang++`가 필요하다. 생성기는 고정 git 커밋의 원판도 자체 `baseline/` 아래에서 빌드하므로 다른 실험의 임시 빌드에 의존하지 않는다. 공통 고정 도구는 `integrate_q48.py`, 실제 호스트 초기화 추출기는 같은 원판 커밋의 `work/tools/mk_host.py`를 읽는다.

```sh
python3 work/asymmetric_digit/exact_input_generate.py all
python3 work/asymmetric_digit/exact_input_verify.py
```

최종 링크는 native `sm_120a`와 `compute_120` PTX를 포함한다. `build.log`, `sass.txt`, `ptx.txt`, `resources.txt`, `build.json` 및 `host/`의 실제 추출 C++·입출력 파일을 남긴다. 재현 빌드는 GPU 실행을 하지 않는다.

## 실제 입력과 호스트 표 변경

각 계수의 정확한 자릿수는 `D_d = (x >> (437*d)) & ((1<<bits_d)-1)`이다. 입력의 마지막 유효 비트는 1746이며 `bits=[437,437,437,436]`이다.

| 자릿수 | 첫 u32 word | 오른쪽 이동 | 마지막 유효 word의 비트 수 |
|---|---:|---:|---:|
| d0 | 0 | 0 | 21 |
| d1 | 13 | 21 | 21 |
| d2 | 27 | 10 | 21 |
| d3 | 40 | 31 | 20 |

기존과 같이 각 lane은 16개 word 행 중 하나를 읽는다. 같은 16-lane 반 warp 안의 다음 word를 `__shfl_down_sync(0xffffffffu, value, 1, 16)`로 가져온 뒤 funnel shift와 mask를 적용한다. word 0..12는 32비트 모두, word 13은 표의 마지막 비트만 유지하고 word 14/15는 0이다. **d0의 shift 0도 셔플 helper를 무조건 호출한다.** 어느 lane도 집단 셔플에서 빠지지 않는다. native의 mask 분기는 BSYNC 뒤 합류하고, 전체 32개 lane이 호출하되 width 16으로 자릿수 사이 교환을 막는다.

동일 변환을 두 곳에 넣었다. 정상 loader는 32행을 레지스터로 읽은 뒤 변환하고, `CV_FILL0`의 초기 채움은 compute warp가 16행을 읽은 뒤 변환한다. 두 곳 모두 기존 stmatrix 저장과 입력 행 읽기 순서를 유지한다. 소스의 오래된 `cv_bb`/byte-window 설명보다 여기의 정확한 비트 경계가 우선한다. 직접 cp.async 생산자는 비트 변환을 거치지 않으므로 `static_assert(!CV_CPA)`로 컴파일 단계에서 제외한다.

호스트에서 `qbits==1747`을 검사한다. `dsh`는 네 개 모두 0이고, 양쪽 피연산자의 두 가중치 생성 경로 모두 `off=0`, `len=55`를 사용한다. A의 바이트 가중치는 `2^(8k) mod p`, B는 여기에 기존 `gb = (M31/p)^-1 * N^-1 * 2^32 mod p`를 곱한다. 마지막 바이트의 위 비트는 입력 mask가 이미 지운다. 소수·기존 CRT 표와 초기화 dump는 원판과 byte 단위로 같다.

## 주소·소유권과 추가 입력 일

loader와 cold fill의 실제 stmatrix lane 배치를 모델링했다. 두 경로 각각 한 unit의 8,192개 u32 저장이 32,768B를 중복·누락 없이 덮고, `(자릿수,행,word)` 대응이 완전히 같다. 1,024개 논리 unit은 두 피연산자 × 256열 × 두 자릿수 쌍이다. 그 뒤 compute GEMM·NTT·저장 본문은 원판 소스와 같다.

마지막 계수에서 d3의 word 15는 입력 word 55, 즉 첫 guard word를 읽을 수 있다. 최대 전체 offset은 `65536*55=3604480`이며 기존 256B guard 안이다. 이 lane과 word 14는 mask 0이라 값이 버려진다. 무작위 guard 값으로도 결과가 바뀌지 않았다. 이전 d3 시작 word 41에서 40으로 바뀌었으므로 주소 정렬·실제 메모리 transaction의 성능 영향은 별도 GPU 측정 대상이다. **읽는 word 수를 늘리지는 않았다.**

기존 tail 분할은 여러 CTA가 같은 unit을 각각 읽고 서로 다른 job만 처리할 수 있다. 따라서 논리 unit 1,024개를 항상 실제 load 1,024번으로 세지 않는다. 실제 source의 `R/J0/Jt/tb/te/seg` 식으로 10개 grid의 16,384개 unit-job을 전수 확인했고 모두 정확히 한 번 처리됐다.

| grid | 전체 load segment | cold / loader segment | 추가 helper의 warp 호출 / 곱 |
|---|---:|---:|---:|
| 128 | 1,024 | 128 / 896 | 262,144 |
| 188 | 1,200 | 188 / 1,012 | 307,200 |

각 load segment에는 `8192/32=256`회의 warp 셔플 호출이 있다. 이 수는 실제 소스의 기본 `CV_FILL0=1`에 대한 작업량 모형이며 GPU에서 세어 본 실행 횟수는 아니다. 원판도 같은 tail 중복 load를 하며, 새로 추가한 일은 각 load 뒤의 변환이다. 64/140/148/160/192/256/512/1024 grid의 원자료도 JSON에 남겼다.

## 빌드와 native 경로 비용

| 계산 커널 | 원판 → 입력 변경 레지스터 | stack/local | raw 기계어 |
|---|---:|---:|---|
| k_conv | 96 → 96 | 0 / 0 | 변경 |
| k_f2 | 123 → 123 | 0 / 0 | 동일 |
| k_i1 | 80 → 80 | 0 / 0 | 동일 |
| k_crt | 122 → 122 | 0 / 0 | 동일 |
| k_crt8 | 124 → 124 | 0 / 0 | 동일 |

`k_conv`의 static non-NOP는 1,473→1,943(+470)이다. PTX에는 48개 셔플 지점이 있고 native에는 SHFL 96개, WARPSYNC.COLLECTIVE 48개, ENDCOLLECTIVE 48개가 있다. 이는 **fast 48개와 대체 collective 경로 48개**를 합한 정적 수다. 같은 helper에서 두 경로를 모두 실행한다고 계산하면 틀린다.

| 실제 native 분기 | 셔플 수 | fast 변환 명령 | 대체 블록 명령 |
|---|---:|---:|---:|
| loader: guard 0x14d0, fallback 0x61c0, join 0x1ac0 | 32 | 96 | 231 |
| cold: guard 0x2240, fallback 0x7030, join 0x2530 | 16 | 48 | 113 |

fast 변환은 셔플·funnel·AND 각 1개다. 마지막 funnel/AND는 합류 뒤 다른 주소 계산 사이에 놓인다(loader 0x1ae0/0x1b50, cold 0x2580/0x25e0). 표의 fast 수에는 이 두 명령을 포함하며 mask·주소 준비와 분기 자체는 제외했다. 대체 블록 수는 끝의 돌아가는 BRA를 포함하고 합류 뒤 공통 두 변환 명령은 제외했다. 두 열은 같은 범위의 총 실행 비용 비교가 아니다. native에서 어느 경로를 얼마나 타는지는 GPU 미측정이다. 정적 명령 수와 레지스터만으로 전체 시간이나 속도 이득을 예측하지 않는다.

## 정답 검사와 한계

실제 소스의 `cv_exact_slice`, `cv_mod`, 호스트 가중치 생성 코드를 추출한 C++를 ASan/UBSan으로 실행했다. CPU 셔플 모형은 불변인 32-lane 입력 snapshot과 width 16의 경계 규칙을 쓴다. 바이트 GEMM은 실제 packed B를 풀어 정수 누산하고 실제 `cv_mod`에 넣는다.

- 호스트 B의 scalar 가중치 16,384개와 65,536B payload를 별도 모듈러 식으로 검사했다.
- 0, 1, q−1, q−2, 1,747개 single-bit 입력, 무작위 2,048개를 합한 3,799개에서 네 자릿수 추출·재결합을 검사했다.
- A/B × 31소수 × 네 자릿수의 나머지 942,152개가 독립 큰정수 식과 일치했다. 모두 `<2p`였고 관측 최대는 약 `1.500298011p`다.
- 바이트 합의 보수적인 `lo/hi <= 64*255^2*257 = 1069531200 < 2^31` 범위를 유지한다. 실제 `cv_mod` 본문은 변경하지 않았다.
- 실제 helper에서 top mask를 지우는 변이는 5입력에서 558개 나머지 오류, 변환을 통째로 빼는 변이는 744개 오류를 검출했다.

유한 입력 검사만으로 임의 GPU 실행을 증명하지 않는다. 모든 입력 비트의 배선은 정수 slice 식으로 설명되며 기존 compute 본문·비수정 커널의 동일성을 별도로 확인했다. 실제 GPU ldmatrix/mma, warp 스케줄, 전체 128곱 pipeline, 극단 입력·서버 일반 시드와 속도는 아직 실행하지 않았다. 독립 검토는 별도의 `asymmetric_digit_exact_input_review_20261123` 문서와 연결한다. 이 파일의 로컬 관문 통과는 GPU 채점 통과를 뜻하지 않는다.
