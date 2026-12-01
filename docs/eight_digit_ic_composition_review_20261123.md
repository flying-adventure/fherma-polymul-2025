# QIC 결합판 독립 검토

2026-11-23. **고정 QIC의 로컬 결합 검토를 통과했다. GPU 정답과 속도는 아직 미검증이다.** 입력 I와 CRT 배정 C를 Q의 산술·상수에 맞게 결합했는지를 검토한 결과이며, S에서 관측한 IC의 이득을 Q에 더한 속도 예측은 하지 않는다. FIC/FMIC는 이번 native 검토 대상이 아니다.

대상은 `/tmp/fherma-eight-qic-20261123/src/solve.cu`, SHA256 **`62a2e68b86e74f15dd29cc92804137985bec097452b2b34008ce1b8c273714ef`**다. 기준 Q는 `631c6a1252ae5741d5f527ce2234cae987ae7afd`, 소스 SHA `a5c5c75b5d0ba7442abb4575db3ef95c339362bfa931f256d710064028659788`를 사용한다. 실제 기준 파일의 해시와 전체 결합 결과를 대조했다.

근거 문서는 [`eight_digit_ic_composition_20261123.md`](eight_digit_ic_composition_20261123.md), 검사 원자료는 [검토 JSON](data/eight_digit_ic_composition_review_20261123.json)이다. 독립 재현 코드는 [`review_ic_composition.py`](../work/eight_digit/review_ic_composition.py)다. 구현자 소스·공용 기록·큐를 수정하거나 새 실험을 접수하지 않았다.

## 실제 변경 경계

기준 Q에 기존 I/C의 순수 source 변환을 두 순서로 적용해 **I(C(Q))=C(I(Q))=실제 QIC 소스**임을 직접 확인했다. diff는 입력 helper 분리와 두 생산 경로의 load/pack 분리, `c8_nt`의 타일 소유권 변경뿐이다. host 초기화·graph 전체, `cv_mod`, pointwise/역변환, shared 재사용·PDL, CRT reduction/carry가 Q와 같다.

실측 I의 입력 helper와 QIC의 `e8_load/e8_pack` 함수는 byte 일치하며, 실제 ASan/UBSan 입력 시험에 추출된 함수도 같은 본문이다. C는 Q에서 생성한 CRT 상수와 mask를 그대로 두고 작성 warp만 바꾼다. S의 소수나 CRT 상수를 Q로 복사하지 않았다.

## 입력 비트와 warp 참여

고정된 실제 e8_meta/e8_masks로 각 출력 bit가 어느 원래 입력 bit에서 왔는지 상징적으로 대조했다. 기대 배선은 `ceil(1747d/8)`의 독립 조각 경계와 비어 있는 byte의 부호 배치에서 계산했다. **2,048개 출력 bit, 24개 flag byte**가 전부 일치한다. 이 검사는 유한 난수 샘플뿐 아니라 해당 mask/OR 배선의 모든 입력 bit 조합에 적용된다.

d0 word7의 payload mask는 0이고 own sign의 source word도 아니다. 그 발행만 word54로 바꾸어 top sign bit1746을 얻어도 다른 출력 bit에 영향이 없다. global load는 한 계수당 64word, 모든 입력 주소는 **0…54**다. 8-lane 구간 안의 own/previous sign 교환 source가 해당 조각에 남고, 두 32-lane 생산 경로 모두 같은 반복에서 pack을 실행한다. 전체 mask `0xffffffff`를 부분 lane 분기에서 실행하는 변경은 없다.

구현자의 별도 실제 helper 검사 5,847입력·374,208word, 전1,747 basis와 ASan/UBSan 기록도 읽었다. 그 횟수를 이번 독립 상징 배선 검사와 합쳐 새 GPU 시험 수로 보고하지 않는다.

## Q의 산술·상수 보존

host/tables.bin **전체**를 Q와 byte 비교했다. 순수30비트 소수 16개, gb/회전/입력 가중치/CRT 표뿐 아니라 Q 전용 digit_df·quadratic_alpha·digit_scale 세 배열까지 동일하다. 전체 SHA256은 **`9cd5ca88268477533264b44176c6ae4e0572801e758815f3e2fa7c0489d77d40`**다. 표 parser도 마지막 세 배열까지 읽고 trailing data가 없음을 확인했다.

p 범위는 1,010,565,121…1,071,513,601이며 모두 p<2^30, 4p<2^32다. I는 byte 값을 바꾸지 않으므로 INT8 입력과 lo/hi 범위도 Q와 같다. 보수 lo/hi<2^31에서 `cv_mod` 몫 오차를 유리수로 재계산한 상한은 **0.024967954515993786**, 출력은 약(0.475032,1.524968)p이고 u32 안에 든다. Q의 기존 pointwise에서 A<p, B<2p, 합 B의 reduction과 +2p 보정을 바꾸지 않았다.

구현자 자료의 pointwise·quadratic 경계·DFT4·cv_mod·최종 GS 검사와 초기화 검산은 보존된 Q 산술에 새 입력 helper를 연결한 CPU 검사다. 이번 검토는 실제 source/표/native 동일성을 통해 기존 Q의 검토 범위와 연결했다. 31비트 소수를 쓰는 F/FM의 별도 2p 안전 경로가 QIC와 같다고 일반화하지 않는다.

## CRT 소유권과 native 비교

실제 `c8_nt`와 28개 mask를 추출해 16계수×56word, **896개 u64 중간 출력**을 전수 열거했다. 중복·누락은 없고 각 warp의 fragment 한도도 지킨다. K 순서와 누산 산술은 그대로다. MMA는166, A LDS.64는120으로 소스 모형을 재현했으며 실제 CRT native가 실측 C와 같다는 점도 별도로 확인했다.

| 커널 | 독립 대조 결과 |
|---|---|
| conv | 실측 I의 NOP 포함3,552개 명령 중5개 상수 base만 +2,816B. 다른 명령은 일치 |
| f2 | Q와 raw 기계어 일치 |
| i1 | Q와 raw 기계어 일치 |
| k_crt | Q와 raw 기계어 일치 |
| k_crt8 | 실측 C와 raw 기계어 일치 |

conv의 다섯 차이는 `0x210→0xd10`, `0x290→0xd90`이고 Q의 추가 df/alpha/scale 상수 **256+512+2048=2816B**와 맞다. 이를 raw binary 전체 일치라고 쓰지 않았다. 실제 표 byte 동일성과 helper 동일성으로 새 주소가 같은 입력 metadata를 가리키는 조건도 대조했다.

보존된 resource 기록은 conv96reg/stack0/local0, f2 128reg/32Bstack, i1 80reg/stack0, k_crt122reg/stack0, k_crt8 106reg/stack0이다. f2의 **32B stack과 1GiB 논리 spill 왕복/128곱**, A의8GiB 임시 왕복, 늦은 PDL은 Q에서 그대로 남는다. stack0·spill0이나 실제 두 블록 상주로 잘못 보고하지 않는다.

구현자의 CRT192출력·세 슬롯 재사용9회 검사는 actual host fragment/lane 산술 모형이다. 직렬 carry fallback이 0회였다는 한계도 유지한다. source/native 보존으로 새로운 수학·동기화 변경을 찾지 못했지만 새 GPU 스케줄에서의 경쟁 검사를 수행한 것은 아니다.

판정은 **`PASS_LOCAL_COMPOSITION_REVIEW_GPU_GATE_REQUIRED`**다. 다음 GPU 비교를 하더라도 극단·독립 정답·전체 출력 일치가 먼저이며, QIC와 실측 IC를 같은 실행에서 비교해야 새 산술의 효과를 분리할 수 있다. 소스·표·기계어 검토 통과를 가속으로 읽지 않는다.

재현: `python3 -B work/eight_digit/review_ic_composition.py`.
