# H0 혼합 안내 경로의 명세 독립 검토

2026-11-23. **고정 명세는 기존 오차 계약과 조건부로 양립한다. 실제 CUDA 구현의 정답·동기화·자원·GPU 속도는 미검증이다.** 이 검토는 명세를 구현해 볼 수 있다는 판단이며, 서버 측정이나 후보 채택 관문을 통과했다는 뜻이 아니다.

검토 대상은 [`hybrid_conv_contract_20261123.md`](hybrid_conv_contract_20261123.md), [고정 JSON](data/hybrid_conv_contract_20261123.json), [`conv_contract.py`](../work/hybrid_guide/conv_contract.py)다. 기준 CUDA는 `07df798f15e4f64431f964e65b5b5a370c061d68:solution/solve.cu`이며 현재 master의 이전 소스를 대신 사용하지 않았다. 명세 고정 신호 뒤 세 해시를 직접 대조했다.

| 대상 | SHA256 |
|---|---|
| 명세 MD | `acd972ea58f255031898e529044531ea459bb96c442a7ba3d4c93db79c780388` |
| 명세 JSON | `c686a57fb9c2dfeb87e5122fd5bab34da9bb5adaf9c3a975c2abcd5fd13d9a74` |
| 구현자 검사 코드 | `029a53c10a4a0afc0658501a887dc84f808213d6f2fb1531d6bd7c043cc4b630` |
| 기준 CUDA | `a3284910b4a8091e81b1029e759c6362066c6b5b91e288cc870bd08c5176af10` |

독립 검사 코드는 [`review_conv_contract.py`](../work/hybrid_guide/review_conv_contract.py), 원자료는 [검토 JSON](data/hybrid_conv_contract_review_20261123.json)이다. 입력 추출과 격자 오차, 새 CRT 부호와 byte 행렬, shared 주소를 별도 정수·유리수 모형으로 다시 계산했다. 구현자의 CUDA 코드를 실행한 검사가 아니다. 구현자 기록의 전체 65,536점 CPU 변환 검사는 그 검사 소스와 결과를 읽었으며 독립 GPU 검증으로 세지 않았다.

## 길이·배율·오차 계약

이전 원문 보고서 세 개와 8분할 감사 한 개의 해시, 인증 회전표의 SHA256을 직접 확인했다. 보고서 `d51164…1468`은 이전 `9u/4` 회전 연산자 상한을 철회하고 `3u`로 고쳤다. 검토는 이 수정된 상한을 따른다. `c4aeace…982`의 전체 N odd-root 증명과 H0의 회전·배율을 대조했다.

| 경로 | 복소 길이 | K 지수 `(1+u)^a(1+3u)^b−1` | guide error/M |
|---|---:|---:|---:|
| 이전 전체 길이, 명시 twist | 65,536 | 99 / 52 | 0.42002714300493765 |
| H0 전체 길이, odd-root CT/GS | 65,536 | 96 / 49 | 0.4007154071351336 |
| 이전 반길이 변형 | 32,768 | 93 / 49 | 0.39588747511011135 |
| 이전 반길이 256×128 분할 | 32,768 | 96 / 52 | 0.41519920752670836 |

H0는 마지막 두 값과 별도 `guide.cu`의 자원·속도를 상속하지 않는다. 전체 16단계 복소 CT와 동일 회전의 켤레 GS를 수행한다. 첫 회전은 i다. A는 자릿수/B, B 피연산자는 자릿수/(N·B), 역변환은 무정규화다. 이에 따라 최종 안내 단위는 c/B²가 된다. 1/N을 한 번 더 곱하거나 prime별 `gb`를 안내값에 적용하면 다른 값을 계산한다. 근거는 명세 1절, 검사 코드 L177–199·L237–244·L663–695다.

유리수 재계산으로 더 큰 이전 전체 길이 상한을 적용해도 guide error/M은 **0.42002714300493765**, rank 반올림에 배정한 1/64를 더하면 **0.43565214300493765 < 1/2**다. 네 항 fold의 최대 네 번 반올림과 그 역변환 증폭 `(1+K)`도 포함한다. 입력의 작은 보정을 생략한 항은 `N·(1+3γ)·(δ/B+(δ/B)²)<2^-371`로 별도 더한다.

이 수치는 다음 전제가 유지될 때만 유효하다. 인증표의 복소 회전 오차≤u, 복소 곱의 RN multiply 네 개와 RN add/sub 두 개, butterfly의 개별 RN 합/차, FTZ off, FMA 결합·재결합 금지, 지정된 fold 순서, 마지막 GS까지의 두 성분 유지다. B의 정확한 선배율과 무정규화 역변환은 동차 오차에서 상쇄되며, 이전 underflow 증명은 역정규화의 축소를 할인하지 않아 보수적이다. 명세의 72,089,600 primitive는 기존 2^30 예산 이내지만 **실제 GPU 명령 그래프·중간값·underflow 조건을 검사한 수치가 아니다.**

## 입력 반올림과 실제 주소 변경

고정 입력 계약은 큰 정수의 RN-even 변환이 아니라 `m=floor((v+2^412)/2^413)`인 **2^-24 고정 격자 half-up**이다. 상위 25/25/25/24비트의 추출식은 이 정수식과 같다. 버리는 낮은 412비트의 전체 범위에서 오차 끝점을 확인하면 `|m·2^-24−v/B|≤2^-25`다. centered 보정은 격자의 정수배이므로 이 결과를 바꾸지 않는다. 작은 값에 대한 상대오차 전제는 필요 없다.

`|m|≤2^23`이므로 정수→FP32 변환과 A의 2^-24, B 피연산자의 2^-40 배율은 정확하다. 비영 최솟값도 normal이다. 작은 원래 자릿수가 0이 되거나 tie에서 RN-even과 달라도 허용한 절대오차 안에 있다. 중간 FFT의 subnormal이 없다는 주장은 하지 않는다. 원문 `d51164…1468`의 input conversion 절과 `c4aeace…982`의 grid-first 계약이 정확히 이 절대오차를 허용한다.

독립 검사는 입력 **2,123개·자릿수 8,492개**, 전 1,747 basis bit, 경계 ±1 입력 120개, sticky만 다른 80쌍을 확인했다. RN-even과 다른 tie 20개, 작은 비영 basis가 0이 되는 경우 1,648개를 포함한다. 구현자의 별도 4,061개·16,244행 검사와 합쳐 서로 다른 사례 수로 부풀리지 않았다.

주소 변경에는 구체적인 필수 조건이 있다. 기준 `cv_bb(3)/4`는 **41**이지만 새 d3 시작은 **40**이다. 기존 주소를 남기는 변이에서 입력 `1<<1311`은 새 d2 mask와 d3 시작 사이에 빠진다. 정확한 자릿수는 `[0,0,0,1]`인데 변이의 d3는 0이며 30개 소수 모두에서 틀린다. 고정 명세 L40과 stage contract에 **일반 loader와 CV_FILL0 양쪽 변경**이 반영됐다. 이는 아직 없는 새 CUDA의 구현 조건이고, 현재 운영 CUDA의 버그라는 뜻이 아니다.

그 밖에 d0의 무가중 word15 발행을 global word54로 옮겨 top sign을 얻는 변경도 두 loader 경로에 함께 필요하다. previous sign은 첫 word를 마스킹하기 전에 읽고, 두 full-warp shuffle 뒤 wd15만 flags를 쓴다. byte60은 가중치 0이고 guide 추출은 이 word를 쓰지 않는다. 실제 helper·기계어의 주소와 참여 조건은 다음 검토 대상이다.

## 성분 소유권과 동기화

| 구간 | 고정된 정확성 조건 | 독립 검토 범위 |
|---|---|---|
| conv 계산 | q7의 t2/t3가 동일 좌표 Re/Im, XOR1·mask `0xCCCCCCCC` | lane 집합과 pair 대조. 첫 i-root와 전체 N 단계식 확인 |
| conv 공통 전치 | MMA/ldmatrix/stmatrix는 32 lane 전원, named barrier는 두 warp 64 thread 전원 | 분기한 guide lane만 참여시키면 안 됨. 실제 intrinsic 실행은 미검증 |
| conv 최종 저장 | writer 집합 `0xFF00FF00`, shared gather 이후 Ps30/31 명시 저장 | compute 집합과 다름. `Ps<30`만 쓰는 오류를 명세에서 제거 |
| f2 guide CTA | 네 복소 행을 한 CTA가 소유, 세 layout의 같은 좌표 Re/Im는 XOR1 | 각 layout 2,048개 shared scalar 주소 일대일, 총 3,072개 complex pair 독립 확인 |
| f2 PDL | 네 A 자릿수의 두 성분을 모두 읽고 CTA barrier 뒤 다음 conv 허가 | 새 CUDA와 실제 graph의 read→reuse 순서는 아직 미검증 |
| i1 | 실수 store→sync→read→sync, 허수 store→sync→read→sync를 두 교환에 적용 | 앞 성분의 read 완료 뒤 재사용. guide next-column prefetch 금지 |
| i1→CRT | GS0 뒤에만 허수 폐기, rho 순서 실수 저장, CRT의 전체 i1 완료 대기 | 실제 early trigger만으로 완료를 간주하면 안 됨 |

f2의 새 `r=lane>>3`, component/sl 정의는 원판 `F2Rows`와 다르다. 명세가 새 명시 주소 helper를 요구하고 기존 helper를 무검토 재사용하지 않는 점을 확인했다. shared 용량 32KiB 안에 들어간다는 사실은 bank conflict·메모리 명령·상주 블록 수를 증명하지 않는다. 세 layout의 순열, conv의 phi와 i1의 rho가 고정됐어도 실제 128곱·여러 호출의 재사용 안전성은 CUDA/graph 검토가 필요하다.

## M30 몫 복원과 q 축약

M30에 맞추어 정확한 `gb=R·N^-1·(M30/p)^-1 modp`, 입력 가중치, γ, CRT 기저를 다시 만들어야 한다. 안내에는 prime별 gb·REDC·모듈러 gsn을 적용하지 않는다. CRT는 **P30 float를 실제로 load**하지만 정수 나머지 합은 P0…29만 계산한다. kp30 하나로 두 범위를 함께 줄이면 guide를 잃는다.

고정 encoding은 `b=18120−k`다. `E+bM−18120M=c`, `G_d=+M B^d modq`, `Cfix=−18120ΣG_d modq`를 한 묶음으로 대조했다. 이전 보고서의 `k+18000` 표와 섞으면 안 된다. P31은 `b|(1u<<16)` 전체 u32를 정의해 low/high rank byte, 상수 1, 상위 0을 모두 고정한다. P30 네 byte의 행렬 가중치는 0이다.

네 자릿수의 실제 폭 437/437/437/436을 보존한 계수 상한은 `|c|/M≤17999.570360592435`다. FFT 오차용 느슨한 W 상한을 rank 크기 상한으로 대신 쓰지 않았다. `0≤y_p<4p`이면 안전한 k 범위는 −18,000…18,120, b 범위는 **0…36,120**으로 unsigned16 안에 든다.

독립 정수 모형에서 4,096개 계수 복원과 1,024개 네 자릿수 q 결과를 확인했다. byte 행렬도 생성기를 호출하지 않고 대수식에서 다시 만들어 해시 `304072cf…5be9`, 28개 mask와 Cfix 소유자를 대조했다. 전체 int32 column 상한 **8,992,575**, scalar 합 **1,783비트**, q 축약의 `(S/q)·δ` **60비트**가 일치한다. 이 범위는 기존 1,787비트/64비트 축약 한도 안에 든다.

논리 tile 243은 재현했지만 CUDA MMA 수나 감소한 시간을 뜻하지 않는다. 실제 fragment 배정·정수 누산·carry·최종 출력 ownership은 만들어진 CUDA로 검증해야 한다. rank의 FP32 두 누산기·scale·차·정수 반올림이 1/64 예산을 지키는지도 그때 확인한다.

## 아직 열려 있는 구현 관문

1. 새 loader와 CV_FILL0의 d3 word40, d0 word54, 경계 mask/flags, raw sign 추출, 모든 lane의 shuffle 참여를 실제 helper에서 확인한다.
2. q7 float 경로와 공통 matrix intrinsic·pair barrier, 인증 twiddle 주소, RN/FTZ/FMA, 레지스터 수와 spill을 native/PTX에서 확인한다.
3. f2 새 교환 helper와 CT/GS, all-A-read 뒤 PDL, B 두 성분의 덮어쓰기, i1 shared 재사용과 허수 수명을 실제 graph/여러 호출에 대조한다.
4. 새 M30 host 초기화와 CRT fragment·rank 오차·unsigned16·Cfix·q 축약을 독립 정답과 비교한다.
5. 구현 비용을 판단한 뒤 GPU 극단/일반 정답, 균등 순서 속도 비교 여부를 결정한다. 이 명세 검토만으로 새 측정이나 가속을 권고하지 않는다.

제거되는 정확한 소수 한 채널과 함께 추가 비용도 남아 있다. 고정 명세는 128곱당 복소 butterfly 805,306,368개, 추가 논리 global traffic 768MiB를 센다. conv 공통 INT8 MMA는 P28/P29 때문에 유지된다. 이 비용과 아직 모르는 자원 비용은 삭제하지 않았으며 시간으로 환산하지 않았다.

재현: `python3 -B work/hybrid_guide/review_conv_contract.py`. 현재 고정 명세에서 추가 차단 반례는 찾지 못했다. **판정은 `SPEC_CONDITIONALLY_COMPATIBLE_IMPLEMENTATION_GATES_OPEN`이다.** 실제 구현 관문은 모두 열린 상태다.
