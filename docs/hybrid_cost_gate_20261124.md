# H0 실제 비용 관문 — 2026-11-24

**판정: 전체 H0 구현·GPU 접수를 보류한다. 첫 conv 자원 프로브도 0-spill 관문을 통과하지 못했다.** 구현 가능성과 가속 가능성은 별개다. 현재 고정 H0에서 실제로 줄어드는 정수 작업은 제한적인데, 추가 안내 계산을 상쇄할 증거가 없다. 이번 결론은 이 배치·연산 그래프의 보류이며 모든 혼합 정수/부동소수점 방법의 불가능 주장이 아니다.

기준은 R `07df798f15e4f64431f964e65b5b5a370c061d68`, source SHA `a3284910…5176af10`이다. [고정 H0 계약](hybrid_conv_contract_20261123.md), 실제 R native, [기존 제거 진단](hybrid_guide_20261123.md), CUDA12.8.1 공식 occupancy 헤더를 대조했다. 재현은 [cost_gate.py](../work/hybrid_guide/cost_gate.py), 수치·해시는 [JSON](data/hybrid_cost_gate_20261124.json)이다. 이 감사는 신규 CUDA를 만들거나 GPU 작업을 예약하지 않았다.

## 삭제되는 작업과 실제 발행 단위

| 구간 | R → 고정 H0 | 가속 예산으로 쓸 수 없는 항목 |
|---|---|---|
| conv | quad8·unit1024·unit당 job16 유지. 곱당16,384 quad-job | q7의 정확한 P28/P29 때문에 공통 MMA와 정수 CT/cv_mod warp 발행이 남음 |
| f2 | 정확한992CTA → 정확한960+guide64=1024CTA | 정수32CTA를 지우지만 전체 CTA는32개 늘어남 |
| i1 | 정확한496CTA → 정확한480+guide16=496CTA | guide가 두 성분을 마지막 GS까지 운반하므로 CTA 수는 줄지 않음 |
| CRT | 정확한31개 → 정확한30개+real guide1개/자릿수 | prefetch는 여전히124word/계수. 안내값도 실제로 읽어야 함 |

conv는 P30의 수학적 scalar 작업이 없어져도 같은 warp의 P28/P29에 같은 정수 명령이 필요하다. 따라서 conv의 제거 credit은 **정수 warp 명령0, MMA0**으로 둔다. 공통 MMA는 곱당 `16,384×2warp×32=1,048,576`회다. q7의 두 guide lane은 원래 공통 전치·MMA·pair barrier에 참여하면서 별도 FP 경로도 실행한다. 빈 P31 lane 하나가 이 복소 계산을 무료로 수행하는 구조가 아니다.

실제로 빼는 f2/i1 작업은 소수 한 개의32+16CTA, 그 안의 정수 butterfly4,194,304개/곱과 pointwise16N wide product·4N REDC다. conv까지 포함한 수학적 scalar butterfly 삭제량6,291,456을 전부 native 정수 명령 절약으로 세면 과대평가다.

고정 H0의 추가량은 복소 butterfly6,291,456개, 복소 spectral product16N, γ 배율6N, 네 항 fold다. 단위 회전의 할인을 하지 않은 일반 RN 연산 장부는 입력 배율을 포함해72,089,600개다. 이것은 **일반형 장부이며 구조적 최소나 native 발행 수가 아니다.** q7의 warp-job4,096개/곱에 대해 일반형 첫8단계만 따로 세면 job당 FMUL128·add/sub192·성분 SHFL64가 추가된다. 이 수를 ms로 환산하지 않는다.

고정 성분 배치에서 늘어나는 global 주소 payload는6MiB/곱,768MiB/128곱이다. conv A/B 저장+2MiB, f2 A/B 읽기+2MiB, f2 결과 저장+1MiB, i1 두 성분 읽기+1MiB다. i1 최종 저장과 CRT 읽기는 R과 같다. 실제 DRAM 요청·캐시 효과·시간은 별도이며 표 읽기와 spill은 이 장부에 없다.

## CRT의13개 감소가 주는 실제 한계

고정 H0 byte 표를 R table2의 warp 배정에 적용하면 다음과 같다. 새 CUDA CRT는 아직 만들지 않았으므로 컴파일 결과가 아니라 실제 mask와 배정에서 계산한 관문값이다.

| 항목 | R | H0, 같은 배정 |
|---|---:|---:|
| MMA 합 |256|243|
| warp별 MMA |32씩8개|32/32/32/32/25/32/29/29|
| A LDS.64 |160|160|
| 최대 B fragment |64u32|64u32|
| warp번호 mod4로 합친 최대 MMA |64|64 (`57/64/61/61`)|

13/256 감소를 CRT 시간5.08% 감소로 바꿀 수 없다. warp번호 mod4로 묶는 배정 모형에서는 가장 큰 구획의 MMA 수조차 줄지 않는다. 이는 GPU의 실제 혼합 CTA 배정이나 시간을 보장하는 주장은 아니다. 임의의 이상적인 재배정에도243개를 네 구획에 나눈 산술 하한은61개지만, 그 배정의 주소·fragment·SASS·시간은 확인하지 않았다. 따라서 현재 계획의 CRT 시간 절약 credit은0이며, 추후 실제 증거가 생기면 바꾼다.

정수 rank는30항으로 한 항 줄지만 guide의 읽기·배율·차·정수 반올림과16비트 보정이 추가된다. 기존 byte 사본 저장 일부가 없어질 수 있다는 사실도 전체 rank가 싸졌다는 증거는 아니다.

## 확인한 자원 경계와 첫 프로브 결과

CUDA 공식 `cuda_occupancy.h` SHA `d076afac…d3f6c`를 CPU에서 직접 실행해 경계를 확인했다. 32thread warp·warp당256register 할당·네 구획의 CTA 시작 검사를 사용한다.

| 커널 형태 | 필요한 경계 | 넘었을 때 공식 register-only 상한 |
|---|---:|---:|
| conv576thread |96reg 이하|97reg부터1→0블록/SM|
| f2/CRT8 256thread |128reg 이하|129reg부터2→1블록/SM|
| i1 256thread |80reg 이하|81reg부터3→2블록/SM|

conv97reg의 실제 블록 할당은59,904개로 SM 총65,536개보다 작아도, CTA 시작 구획 검사에 걸린다. 총합만으로 여유가 있다고 판단하면 안 된다. R의 반올림된 shared는 conv99,456B, f2 50,304B, i1 9,216B, CRT8 40,448B다. conv의100KiB 한도 여유는2,944B다. 이는 단독 자원 계산이며 혼합 GPU 상주 측정이 아니다.

첫 프로브 `/tmp/fherma-hybrid-conv-probe-20261124/src/solve.cu`, SHA `1aa803cf65b464e9802289c3db0aa30374eaae2ffc6e123e248dcd49af663254`의 실제 native를 확인했다.

- conv96reg이지만 **stack32B, ptxas spill store44B/load40B**다. LOCAL:0은 spill0을 뜻하지 않는다.
- P/UP 조건을 포함한 정적 non-NOP는 R1498→5567(+4069)이다. static 코드 크기를 실행 횟수나 시간 증가율로 읽지 않는다.
- FADD504, FMUL268, SHFL.BFLY128, SHFL.IDX192, STL11, LDL9+LDL.LU1이다. 반복·분기별 동적 수명 감사 없이84B를 모든 thread·곱 수에 곱하지 않는다.
- 공통 IMMA32와 다른4커널 raw 기계어는 유지된다. conv의 dynamic shared98,304B, static/shared1056B도 유지된다.

미리 정한 첫 관문은 **96reg 이하, stack/spill0, 기존 shared, 다른4커널 동일, 정확한 RN·비FTZ·collective 참여**다. 현재 프로브는 spill 조건에서 중단한다. 이 빌드의 입력·주소 검사와 문서만 보존하고 f2/i1/CRT 전체 연결이나 서버 채점으로 확장하지 않는다. 같은 코드를0-spill로 만들더라도 그것만으로 가속 가능성 관문을 통과하지는 않는다.

## 실측 예산을 적용하는 범위

`bench-hybrid-guide / cf7a9c4`의 같은 실행에서 r/r2=11090/11095µs, 마지막 소수의 f2/i1 grid만 뺀 q/q2=10984/10983µs였다. 중복 차이 전체 조합은 **106~112µs**다. 이 비정답 진단은 conv/CRT·그래프 의존관계를 유지했으며, 제거 가능한 작업의 현재 실측 규모를 보여 준다. 모든 혼합 설계의 엄밀한 가속 상한은 아니다.

새 안내 경로의 노출된 비용과 입력/CRT 변경 비용이 그 제거 이득을 소모한다. 추가 CRT·겹침 이득을 입증하지 않은 현재 상태에서는 112µs를 넘는 새 비용을 다른 곳이 만회한다고 가정할 근거가 없다. 별도 guide의2.084~2.086ms는 커널·배치·복소 길이가 달라 혼합 conv의 비용으로 그대로 청구하지 않았다.

동일한 정수 CTA 비용과 같은 상주 조건에서 **f2 자체**가 빨라지려면 `64×guide CTA service < 32×삭제한 exact CTA service`, 즉 guide CTA당 SM 점유 비용이 exact의 절반 미만이어야 한다. 이는 전체 파이프라인의 필요충분조건이나 명령 수→시간 변환이 아니다. 단지 줄어든32개와 추가64개의 실제 배치를 빠뜨리지 않는 비교식이다. R992와 H01024는2블록/SM·188SM에서 모두 세 wave 범위지만 각각2.638/2.723 capacity-wave다. guide 때문에 통합 f2가129reg가 되면 정확한30소수까지 같은 낮아진 상주 한도를 적용받는 위험이 있다.

새 증거 없이 H0를 “다음 가속1순위”로 두지 않는다. 재개에는 현재 spill을 없애는 구체적인 로컬 설계와, 추가 작업을 상쇄할 실제 경로·자원 또는 같은 실행의 전체 이득 증거가 필요하다. 현재 자료는 그 조건을 충족하지 못한다.

재현: `python3 work/hybrid_guide/cost_gate.py`. 기존 R·H0 산출물을 읽고 reviewer 전용 CPU 계산과 이 감사의 JSON만 갱신한다.
