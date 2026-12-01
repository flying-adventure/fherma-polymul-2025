# H0: 기존 conv 주소에 FP32 안내 변환의 첫 8단계를 넣는 계약

2026-11-23. **대수와 주소 모형은 성립한다. 실제 CUDA 구현, 상주 자원, GPU 정답과 속도는 아직 검증하지 않았다.** P30/P31의 공간이 있다는 사실만으로 복소 변환이 생기지는 않는다. 이 문서는 그 공간을 쓰려면 추가해야 할 계산·교환·배율과, 기존 코드를 그대로 쓰면 틀리는 조건을 고정한다. 새 서버 작업이나 순위표 등록은 하지 않았다.

기준은 `07df798f15e4f64431f964e65b5b5a370c061d68:solution/solve.cu`다. 원본 SHA256은 `a3284910b4a8091e81b1029e759c6362066c6b5b91e288cc870bd08c5176af10`이며, 현재 master 소스를 기준으로 삼지 않는다. 실제 stride는 **PS=34**다. 검사 코드는 [`work/hybrid_guide/conv_contract.py`](../work/hybrid_guide/conv_contract.py), 고정 결과와 주소·배율 식은 [`data/hybrid_conv_contract_20261123.json`](data/hybrid_conv_contract_20261123.json)에 있다.

## 1. 상속하는 증명과 상속하지 않는 구현

출발점은 [`data/hybrid_lift_research_20261123.json`](data/hybrid_lift_research_20261123.json)의 혼합 경로 감사 보고서 `c4aeace…982`와 [`data/hybrid_lift_certificate_20261123.json`](data/hybrid_lift_certificate_20261123.json)의 **전체 N 복소 변환** 오차식이다. 보고서 원문 네 파일의 해시와 인증 회전표의 해시를 검사 코드에서 다시 확인한다.

- N=65,536, B=2^437, q=2^1747−δ, δ=9,699,327, γ=2δ=19,398,654이다.
- 30개 정확한 나머지는 P0…P29, 복소 안내값의 실수·허수는 P30/P31이다.
- `work/hybrid_guide/guide.cu`는 별도 N/2 복소 변환의 구현이다. 그 커널의 속도나 더 작은 N/2 오차값을 이 혼합 전체 N 경로의 증거로 쓰지 않는다.
- `T[t,j]=exp(πi(2·bitreverse16(t)+1)j/N)`를 계산하는 16단계 CT와, 동일 회전을 켤레로 바꾼 역순 GS를 사용한다. 공간 방향의 음순환 twist는 이 odd-root 회전에 들어 있다. 별도 twist나 untwist 곱을 더하지 않는다.
- A 안내 입력은 자릿수/B, B 안내 입력은 자릿수/(N·B) 단위다. **역변환은 무정규화**이며 출력 안내값의 단위는 정확한 자릿수 곱 c/B²다. 역변환에 1/N을 또 곱하거나 정확한 소수 경로의 `gb`를 안내값에 적용하면 틀린다.

## 2. 입력의 정확한 분해와 고정 격자 반올림

원래 정수를 437/437/437/436비트의 r0…r3로 나누고 각 최상위 비트를 s0…s3라 하면 다음 값을 정확한 소수 경로에 넣는다.

```
d0 = r0 − B*s0 + δ*s3
d1 = r1 − B*s1 + s0
d2 = r2 − B*s2 + s1
d3 = r3 − (B/2)*s3 + s2
Σ d_d*B^d = a − s3*q
```

이 항등식은 자리올림을 이어 계산할 필요가 없다. 다만 기존 byte 경계의 분해와는 다르므로 **30개 정확한 소수의 입력 가중치, γ 상수, gb와 CRT 기저도 모두 다시 만든다.** 단지 31번째 소수를 빼는 변경이 아니다.

기존 64바이트 입력 행을 유지한다. 유효 payload의 양 끝을 마스킹하고 byte61/62/63에 own sign/previous sign/최상위 sign을 둔다. 가중치는 각각 −2^digit_bits, +1, +δ이며 d0의 previous와 d1…3의 최상위 보정은 0이다. byte60의 가중치는 모든 자릿수에서 0이다.

| d | 첫 global word | 첫 비트의 word 내 위치 | own sign의 상대 word/bit | previous sign | 마지막 유효 bit |
|---:|---:|---:|---|---|---|
| 0 | 0 | 0 | 13 / 20 | 없음 | global436 |
| 1 | 13 | 21 | 14 / 9 | 첫 word의 bit20 | global873 |
| 2 | 27 | 10 | 13 / 30 | 첫 word의 bit9 | global1310 |
| 3 | 40 | 31 | 14 / 18 | 첫 word의 bit30 | global1746 |

기존 d3 시작은 `cv_bb(3)/4=164/4=41`이지만 새 시작은 **word40**이다. 일반 loader와 `CV_FILL0` 양쪽에서 바꾸어 byte163의 bit7, 즉 전역 bit1311을 포함해야 한다. 기존 주소41을 남기면 그 bit는 새 d2의 상단 마스크와 d3의 시작 주소 사이에서 빠진다.

d0의 원래 상대 word15는 payload가 아니므로 그 발행 주소를 **global word54**로 바꾼다. bit18에서 s3를 얻는다. 이를 일반 loader와 `CV_FILL0` 양쪽에 똑같이 적용한다. word15의 아래 byte60은 여전히 가중치0이며 위 세 바이트를 보정값으로 교체한다. d3의 상대 word15는 global55를 읽을 수 있으나 유효 payload와 안내값은 이를 사용하지 않는다. 기준 장치 할당은 입력 뒤에 256바이트 여유가 있다. 다른 계수의 값이 그 무효 byte에 있어도 결과에 영향을 주지 않아야 한다.

실제 loader의 lane은 `(dl=lane>>4, wd=lane&15)`다. 같은 입력 행의 own sign과 마스킹 전 첫 word를 얻는 두 `shfl_sync`는 모든 32 lane이 동일하게 실행한 뒤 wd15만 플래그를 쓴다. d0의 s3는 그 lane이 이미 읽은 word54에서 얻는다. previous sign을 얻기 전에 첫 word를 마스킹하면 안 된다. 검사 코드는 이 행 단위 값 계약을 확인했으며, 아직 새 CUDA loader의 shuffle 기계어를 확인한 것은 아니다.

안내값 입력은 큰 정수를 일반적인 RN-even 부동소수점 수로 바꾸는 방법이 아니다. 작은 정수에 대한 상대오차 가정도 쓰지 않는다. 작은 보정 δ·s3와 이전 sign을 제외한 centered digit를 v라 하고,

```
q_digit = floor((v + 2^412) / 2^413)
guide_A = exact_float(q_digit) * 2^-24
guide_B = exact_float(q_digit) * 2^-40
```

로 고정한다. 이는 **2^-24 격자에 대한 half-up 양자화**이고 `|q_digit·2^-24 − v/B| ≤ 2^-25`다. `|q_digit|≤2^23`이므로 그 뒤의 정수→FP32 변환과 두 거듭제곱 배율은 정확하다. 동률에서 RN-even과 다를 수 있어도 허용한 절대오차 상한은 같다.

구현용 추출은 `first=437*d+412`, 폭은 d0…2가25비트, d3가24비트다. packed 행의 해당 두 u32를 funnel하여 폭만큼 마스킹한 z에서 `((z+1)>>1) − ((z>>(width−1))<<(width−1))`을 구한다. 버리는 bit411 이하의 sticky는 위 half-up 정수몫을 바꾸지 않는다. 작은 비영 자릿수가 0으로 양자화되는 것도 이 절대오차 계약 안에 있다. 비영 안내 입력의 최솟값은 A=2^-24, B=2^-40이므로 초기 입력에 subnormal은 없다.

전 1,747개 basis bit, 별도 경계 ±1 150건, sticky만 다른 50쌍, RN-even과 다른 동률30건, 0으로 양자화되는 작은 단일 bit1,648건을 포함해 **4,061개 입력·16,244행**에서 packed 가중 열과 안내 추출을 확인했다. 무가중 byte가 마스킹으로 달라지는 것은 실패로 취급하지 않는다. 중간 FFT의 subnormal을 이 샘플로 전수 검증했다는 뜻은 아니다.

정확한 입력 행렬은 64개의 u8×u8 합이다. 각 byte 합은 최대4,161,600<2^22, `cv_mod`에 들어가는 lo/hi는 최대1,069,531,200<2^31이다. 선택한 30개 소수는 모두 `(2^29.5,2^30)` 안에 있어 기존 `cv_mod`의 범위 증명을 유지한다. P30/P31의 float bits는 `cv_mod`와 Shoup에 보내지 않는다.

## 3. conv의 실제 소유권과 첫 8단계

warp에서 `q=warp>>1`, `hf=warp&1`, `g=lane>>2`, `t=lane&3`, `P=4q+t`다. q7, 즉 warp14/15의 t2는 실수, t3는 허수를 맡는다. 같은 `(hf,g)`의 두 lane이 같은 16개 원소를 가진다. `π(g)`는 g의 bit0/1 교환이고,

```
oldλ = 8*hf + π(g)
λ = oldλ XOR ((oldλ & 4) << 1)
초기 j1 = 16*u + λ, u=0…15
원래 계수 j = 256*j1 + i0
```

이다. 초기 안내 실수는 이 j1의 packed 행에서 직접 읽고 허수는 0으로 둔다. packed word w의 shared byte 주소는 입력 buffer 시작에서

```
b*CV_BUF + dl*256*64 + j1*64
  + 16*(((w>>2) XOR (j1>>1)) & 3) + 4*(w&3)
```

다. 공통 INT8 MMA는 exact P28/P29 때문에 **32 lane 전원이 계속 실행한다.** 안내 lane은 그 결과를 쓰지 않고 위 값을 넣는다. 따라서 기존 quad packing을 유지하는 한 MMA 명령을 하나 줄였다고 세지 않는다.

처음 4단계는 local u의 bit3,2,1,0 순서다. local 단계 s=0…3에서 root index는 `k=2^s+(u>>(4−s))`, 회전은 인증표 `phase[bitreverse16(k)]`다. 다음 조건이 필수다.

- 첫 단계의 회전은 **i**다. 이를 1로 둔 실수 butterfly는 처음부터 다른 변환이다.
- 안내 계산만 분기한다면 component 교환은 XOR1, 참여 mask는 **0xCCCCCCCC**다. half warp만 실행하면서 mask=0xffffffff를 쓰지 않는다.
- 복소 곱은 RN 실수 곱4개와 RN 합/차2개, butterfly의 나머지 합/차도 RN으로 고정한다. FMA 결합, 재결합, FTZ는 허용하지 않는다.

첫 전치는 기준 `stmatrix/ldmatrix.x4` 주소를 그대로 운반용으로 쓸 수 있다. float bits를 u32로 옮기는 작업이며 계산은 아니다. `lr=lane&7`, `L3=lane>>3`, `lrow=π(lr)+8*((hf^(lr>>2))&1)`일 때 q의4KiB 타일 기준 byte 주소는 다음과 같다.

```
sa0 = 256*L3 + 16*(lrow ^ L3)
sa1 = 256*L3 + 16*(lrow ^ L3 ^ 4)
la  = 256*lrow + 16*(L3 ^ (lrow&3))
lb  = (lrow>>2)&1
la0 = la + 64*lb; la1 = la + 64*(lb^1)
store = sa[w4&1] + 1024*w4
load  = la[w4&1] + 128*(w4>>1)
```

각 matrix m의 row r, word t는 lane `4r+t`의 register m에서 lane `8m+r`이 제공한 주소+4t로 간다는 PTX lane 모형에 대입했다. 총1,024word의 전치가 일대일이고, 전치 후 같은 lane의 local u가 **j1=16λ+u**를 가진다. 이 intrinsic은 32 lane 전원, named barrier `1+q`는 두 warp64thread 전원이 참가해야 한다.

다음 4단계는 `k=(16<<s)+(λ<<s)+(u>>(4−s))`, s=0…3이고 회전은 같은 인증표다. T0/T4의 기존 uint2 두 필드는 안내 lane에서 cos/sin bits로 해석한다. 기존 표 크기 안에 들어가지만 초기화와 load별 index는 안내 전용으로 생성해야 한다.

출력에서는 작성자가 바뀐다. `to=g&3`, `lbo=g>>2`, `Ps=4q+to`이며 physical row는 `m=16*(8hf+2v+lbo)+4t+j`다. 논리 변환 행은

```
φ(m) = (m&4) ? 248−4*(m>>3)+(m&7) : 4*(m>>3)+(m&7)
global word = (d*34+Ps)*N + (m//16)*4096 + 16*i0 + (m%16)
```

다. 기준 staging/gather 식을 모형으로 대조해 네 성분1,024word와 안내512word가 모두 맞았다. 안내 store lane 집합은 **0xFF00FF00**, 대응 작성자들은 XOR4다. 현재 gather는 shared에서 이미 대응 성분을 읽으므로 여기서 별도 component shuffle을 추가할 필요는 없다.

kp=30으로 바꾼 뒤 기존 `Ps<kp`만 남기면 안내512word/열이 모두 사라진다. **정확한 Ps<30과 안내 Ps30/31의 저장을 명시적으로 분리**한다. 이를 피하려고 kp=32로 올려 안내값을 정수 residue loop에 넣지 않는다. nq=ceil(30/4)=8이므로 q7의 작업 단위·pair barrier·입력 buffer 완료 통지는 계속 필요하다.

## 4. f2의 나머지 8단계와 자릿수 곱

기존 f2는 한 P를 한 CTA가 소유한다. P30과 P31을 별도 CTA로 돌리면 complex 곱에 필요한 다른 성분이 같은 블록에 없다. 다음 소유권으로 바꾸어야 한다.

- grid=(32,32). y0…29는 정확한 소수, y30/31은 각각32개 **두 성분을 함께 읽는** guide CTA다. `rg=blockIdx.x+32*(y−30)`으로0…63을 만든다. grid.x=32를 유지해 기존 정확한 경로의 dsb 식을 바꾸지 않는다.
- guide lane은 `r=lane>>3`, `comp=lane&1`, `sl=(lane>>1)&3`, `w=tid>>5`다. physical row m=`4rg+r`, 논리 prefix J=`φ(m)`이다. XOR1 성분쌍은 같은 단계·같은 i0를 가지며 전체 warp가 mask0xffffffff로 교환한다.
- L1: i0=`32u+4w+sl`, L2: `32w+4u+sl`, L3: `32w+8sl+u`다. local u는0…7이다.
- virtual row vr=`2r+comp`를 써 shared word=`256*(i0//32)+32vr+((i0&31)^(4vr))`로 둔다. 각 layout이2048scalar 주소를 정확히 한 번씩 덮는다. 네 buffer는 기존32KiB 용량에 들어간다.

**guide는 새로운 명시적 scalar/vector shared 주소 helper를 쓴다.** lane의 의미가 달라 기존 `F2Rows/f2_rows/f2_st8/f2_ld8`를 그대로 호출하지 않는다. vector화하려면 정렬·lane 주소를 추가 검증해야 한다. 주소 일대일 확인을 conflict-free나 native 메모리 명령 수의 증거로 읽지 않는다.

정방향은 L1에서8…10 → L1 store/CTA barrier/L2 load →11…13 → L2 store/warp barrier/L3 load →14…15다. 역방향은 이 순서를 거꾸로 실행하며 회전을 명시적으로 conjugate한다. 새 네 행 묶음에는 기존8행의 보수 짝이 없으므로 원판 `gsn`/보수 행 twiddle 재사용을 가져오지 않는다. 전역 단계 st8…15에서 root index는

`k=2^st+(J<<(st−8))+(i0>>(16−st))`

이며, 동일한 `phase[bitreverse16(k)]`를 쓴다. 공유 stw의 기존8×257 uint2 용량은 네 행의 cos/sin을 담기에 충분하다. 실제 표 발행과 레지스터 사용량은 아직 확인하지 않았다.

네 출력은 `Z_d=Σ_(i+j=d) AiBj + γΣ_(i+j=d+4) AiBj`다. **16개의 복소 곱/주파수**와6개의 wrapped complex γ 배율을 수행한다. 실수·허수에 따로 실수 곱을 하는 방법이나 소수별 자릿수 root를 가져오는 방법은 이 계약에 포함되지 않는다.

PDL의 다음 conv 허가는 **네 A 자릿수의 두 성분을 모두 읽고 그 뒤 CTA barrier를 지난 후**에만 발생한다. A 결과를 보관하는 register/shared의 수명이 끝나기 전에 재사용하지 않는다. B의 두 성분도 모두 읽은 뒤 같은 P30/P31 평면에 결과를 덮어쓴다. 정확한 CTA와 guide CTA 모두 이 완료 계약을 지켜야 한다. 기존 graph의 conv→f2, f2→다음 conv, f2→i1, i1→CRT 및 j+2 재사용 의존관계는 유지한다.

## 5. i1의 허수 수명과 CRT로 넘기는 배치

i1 grid=(16,31)에서 P0…29는 정확한 경로, P30 CTA만 두 안내 성분을 함께 처리한다. warp의 d=`w&3`, i0=`(2bx+(w>>2))*8+column`이며 기존 mirrored lane `l=(lp&1)?31−(lp>>1):lp>>1`을 유지한다. 각 lane이 실수·허수8개씩 쥔다. guide에는 다음 열 prefetch를 두지 않는 계약이다.

초기 j1=`8l+j`에서 GS7…5를 계산하고, 첫 shared 교환 후 j1=`(l&7)+64*(l>>3)+8j`에서 GS4…3, 둘째 교환 후 j1=`l+32j`에서 GS2…0을 계산한다. 회전은 `conj(phase[bitreverse16(2^st+(j1>>(8−st)))])`이며 정규화는 없다.

기존 `sb[8][256]` 8KiB를 **성분별 순서로 재사용**한다. 두 교환 모두 다음 순서를 지킨다.

```
real store → syncwarp → real read → syncwarp
imag store → syncwarp → imag read → syncwarp
```

실수와 허수의 이전 layout 값은 store 전에 각 lane의 register에 있어야 한다. 앞 성분의 read가 끝나기 전에 다음 성분을 쓰면 안 된다. 이 두 교환의 source 식512word를 대조했다. 각 warp는 자기 열만 처리하므로 current column을 읽은 뒤 in-place 저장할 수 있다. 입력 columns와 출력 columns를 CTA 사이에서 교환하지 않는다.

**GS0이 끝난 뒤에만 허수를 버린다.** 실수는 P30에 기존 정확한 결과와 같은

`ρ(j)=32*(j>>5)+2*(j&7)+((j>>3)&1)+16*((j>>4)&1)`

순서로 저장한다. P31은 최종 저장할 필요가 없다. CRT의16계수 타일 내 읽기 위치 `2*(r&7)+(r>>3)`와 이 순서가 일치한다. conv/f2/i1의 두 성분131,072scalar 주소와 i1의 실수65,536출력을 전수 대조했다. i1의 조기 PDL trigger와 별개로 CRT의 `pdl_wait`가 **i1 전체 완료 후** 안내값을 읽게 해야 한다.

## 6. M30의 정확한 몫 보정과 새 byte 행렬

M은 선택한30개 소수의 곱이며900비트다. 정확한 입력 preconditioner는 `gb[p]=R·N^-1·(M/p)^-1 mod p`, R=2^32 mod p로 다시 만든다. 이는 정확한 경로의 pointwise REDC와 역변환 N을 상쇄한다. 안내 B의 정확한1/N과 별개이며, 안내값에는 gb/REDC/모듈러 gsn을 적용하지 않는다. 기존 i1처럼 `0≤y_p<4p`를 허용하고

```
E = Σ y_p*(M/p)
z = Σ y_p/p
k = round(z − guide*(B²/M))
c = E − k*M
```

를 사용한다. 실제 FP32 합/곱/반올림의 오차를 1/64 안에 두는 기존 두 누산기 계약을 유지한다. rank 범위는 보수적으로 −18,000…18,120이다. guide를 읽는 P30은 정수 sum 루프에 넣지 않는다.

이 문서는 기존 연구 보고서의 `k+18000`와 다른 encoding을 **하나로 고정**한다.

```
b = 18120 − k                     # unsigned16, 0…36120
c = E + b*M − 18120*M
G_d = +M*B^d mod q
Cfix = −18120*ΣG_d mod q
```

P30 행의 네 byte에 대한 행렬 가중치는 모두0이고, 그 float는 rank 계산에만 쓴다. **CRT prefetch는 P30도 실제로 load해야 한다.** 기존 kp30으로 제한한 prefetch/discard 루프와 정수 rank loop의 범위를 분리하고, 정수 rank loop만30으로 둔다. P31 control word는 `b | (1u<<16)` 전체 u32로 써 byte0/1을 b의 little-endian 두 byte, byte2를1, byte3을0으로 정한다. 새 양의 G_d와 Cfix를 쓴다. 예전 P31 byte1 상수나 byte2의 G3 복사는 그대로 쓸 수 없다. 입력 byte와 행렬 byte는 모두 unsigned8이다.

검사 코드가512×224byte scalar 행렬과 새 K mask를 실제 계산한다. Cfix는 output ntile별로 이미 활성인 P31 K-step을 우선 선택해 둔다. 결과는 **logical MMA tile243**이며, 기존256 native MMA와 직접 비교할 수 있는 컴파일 결과가 아니다. warp 배정, active tile당 실제 instruction, A 읽기, B fragment register, reduction을 다시 검토해야 한다.

이 행렬의 보수적 전체 int32 column sum은8,992,575, scalar 합 S는1783비트 이하, `(S/q)*δ`는60비트 이하로 기존1787비트/64비트 축약 범위에 들어간다. 별도 작은 정수 음순환 곱80계수와 M30 rank320건, byte 행렬80출력을 대조했다. rank high byte를 빼거나 Cfix를 빼면 각80개 검사에서 틀렸다. 이는 실제 CUDA CRT fragment·lane reduction을 검증한 결과는 아니다.

## 7. 오차 계약

입력 양자화의 d=2^-25를 변환의 상대오차와 섞지 않는다. `S=N(1/2+d)^2`, 입력 독립 항 `Qinput=N(d+d²)`, W=`1+3γ`를 사용한다. guide에서 생략한 보정의 기여는 `N·W·(δ/B+(δ/B)^2)<2^-371`로 별도 더한다.

전체16단계의 merged odd-root는 `K=(1+u)^96(1+3u)^49−1`, u=2^-24다. 기존 더 큰 `Kold=(1+u)^99(1+3u)^52−1`를 사용해도, fold rounding의 역변환 증폭까지 포함한

`W·[S·{Kold+(1+Kold)·γ4}+Qinput]+2^-32+Eomitted`, `γ4=4u/(1−4u)`

상한이 성립한다. B의1/N 선배율과 무정규화 역변환은 동차 항에서 상쇄된다. underflow는 기존 더 큰2^-32 예산을 유지한다. 이 계약의 primitive 상계72,089,600은 기존 예산2^30보다 작다.

- 보수적인 guide error/M 상한: **0.42002714300493765**.
- rank용1/64를 더한 상한: **0.43565214300493765 < 1/2**.
- merged K로 계산한 더 작은 합은0.4163404071351336이나, 승인 관문에는 앞의 큰 상한을 사용한다.

인증표의 complex 회전 오차≤u, 각 복소 곱의4 multiply+2 add/sub RN, FTZ off, 재결합 금지, 지정된 네 term fold가 모두 전제다. 최종 real part 오차는 complex norm 오차 이하이므로 마지막 GS 뒤의 허수 폐기는 안전하다. **새 GPU instruction graph가 이 전제를 만족하는지는 아직 검사하지 않았다.**

## 8. 추가와 제거를 함께 센 비용

아래는 곱1개당 논리 작업량이며 native instruction 수나 실행시간 예측이 아니다. unit root 특수화는 할인하지 않았다.

| 구간 | 추가되는 작업 | 없어지는 작업·그 한계 |
|---|---|---|
| 입력 | 경계 mask/부호 추출/flags, 고정 격자 양자화, 정확한 배율. 두 full-warp flag gather라면16,777,216 lane shuffle 연산 | d0 무효 word15 발행을 word54로 바꿔 global word 수는 유지 가능. 실제주소·명령 발행 비용은0이 아님 |
| conv | 2,097,152 complex butterfly, component shuffle4,194,304 lane 연산, 안내 high-bit shared u32읽기1,048,576 | 정확한 소수1개의 scalar 변환/나머지 연산. P28/P29가 같은 quad에 남아 INT8 MMA 명령은 그대로 |
| f2 정변환 | 2,097,152 complex butterfly와 새로운 shared helper | 정확한 소수1개의 정변환 |
| 자릿수 곱 | 1,048,576 complex 곱,393,216 complex γ 배율,786,432 complex 합. 다른 component를 재사용해도 최소1,048,576 lane 교환이라는 제시 경로 | 정확한 소수1개의 modular pointwise 곱 |
| f2 역변환 | 1,048,576 complex butterfly. f2 정·역 합의 component 교환6,291,456 lane 연산 | 정확한 소수1개의 역변환 |
| i1 | 1,048,576 complex butterfly, 두 성분 shared 순차 교환·장벽, guide prefetch 제거 | 정확한 소수1개의 마지막 역변환. CTA 수는 그대로지만 한 CTA의 guide 일이 늘어남 |
| CRT | guide scale/차/반올림,16bit complement, 새 M30/Cfix/table/mask·소유권 | 정수 residue 합1개 감소. 논리 tile243은 계산했으나 native 감소·A 읽기 절약은 미확정 |

총 guide complex butterfly는 **6,291,456/곱, 805,306,368/128곱**이다. 일반 butterfly 하나는 실수 RN multiply4개와 add/sub6개로 센다. 정확한 scalar NTT 한 채널을 없애는 일보다 안내 채널의 계산이 복잡하다는 점을 숨기지 않는다.

논리적 global traffic 증가는 **6MiB/곱, 768MiB/128곱**이다. conv의 A/B 저장+2MiB, f2의 A/B 읽기+2MiB, f2의 B 저장+1MiB, i1의 B 읽기+1MiB다. i1 최종값은120 residue+4 real guide로 기존124word와 같고 CRT도 자릿수당30 residue+1 guide를 읽어 raw word 수가 같다. 이는 실제 DRAM traffic이 아니며 새 table load와 spill은 포함하지 않았다.

conv는 기존576thread·96register·약96KiB shared의 구속을 받는다. 두 성분을 lane으로 나누면 배열 길이를 늘릴 필요는 없으나 안내 load주소, 회전, flag, 분기 때문에 spill이 생길 수 있다. f2는 기존 shared 용량 안에 주소를 넣었지만 scalar/vector 교환의 bank 동작·명령 수를 아직 모른다. i1은 shared를 늘리지 않고 두 component register를 쥐므로 기존 launch bound의 register 제한에 걸릴 수 있다. **용량 모형을 native 상주 증거로 쓰지 않는다.**

## 9. 재현한 검사와 구현 전 관문

재현 명령은 다음 하나다. NumPy가 설치된 로컬 전용 환경을 사용하며 CUDA 빌드나 서버 접수는 하지 않는다.

```sh
/tmp/fherma-hybrid-numeric-env/bin/python -B work/hybrid_guide/conv_contract.py
```

source hash와11개 source anchor, 전치/output1,024word, 작은 첫8단계1,536complex output, 전체65,536점의 실제 conv 주소 경로를 검사한다. 전체16단계 reference와 **65,536개 결과가 비트 일치**한다. 별도 complex128 DFT와의 최대 차이는5.383914365550326e-6이고, full inverse 후 입력 복원의 최대차이는3.725290298461914e-8이다. 이는 지정된 CPU floating graph와 주소 모형 결과다.

반례도 고정했다. 입력 row128의 단항식에서 첫 회전 i를1로 바꾸면 틀리고, 첫8단계에서 허수를 버리면 정보를 잃는다. kp30의 기존 store predicate는 안내값을 전부 버린다. P별 CTA를 그대로 둔 f2는 component 교환을 할 수 없다. B의1/N을 역변환에서 또 적용한 변이31건, CRT high byte/Cfix 제거 변이 각80건을 검출했다.

다음 실제 산출물의 관문은 다음 순서다.

1. 일반 loader와 cold fill의 **같은** masks/flags/globalword54 주소, source byte range와 shuffle 참여를 추출한 실제 helper로 검증한다. 입력 half-up 계약을 RN-even 상대오차로 바꾸지 않는다.
2. conv q7의 안내 load→복소 CT→공통 전치→복소 CT→mixed store를 만든 뒤 RN/FTZ/table/index를 PTX/SASS와 대조한다. named barrier와 matrix intrinsic은 전원 참여, component shuffle만 지정 mask다. 기존96reg 관문에서 spill·주소 lifetime을 확인한다.
3. f2 guide scalar/vector helper의 세 layout과 CT/GS 단계, 모든 A read 뒤 PDL trigger, 두 성분 B 재사용을 실제 helper/graph로 대조한다. i1에서는 두 component read 완료 뒤 shared 재사용과 최종 GS0 뒤 imaginary 폐기를 검사한다.
4. M30의 gb·정수 잔여범위·complement16bit·Cfix·new masks를 실제 CRT 초기화/fragment/reduction으로 검증한다. logical243을 실제 native MMA·공유읽기·레지스터로 다시 센다.
5. 그 결과로 전체 비용을 판단한 뒤에만 GPU 비교 여부를 결정한다. H0는 구현 전 관문이며 지금 가속을 예측하거나 새 측정을 접수할 근거로 삼지 않는다.

앞의 주소·대수 문제는 해결 가능한 계약으로 좁혔다. **속도상 이득이 남는지는 여전히 열려 있으며**, full complex 계산과768MiB 추가 논리 traffic, 새 loader 교환, 자원 위험을 제거하지 않은 상태다.
