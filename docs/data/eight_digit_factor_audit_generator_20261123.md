# 8분할 mixed-prime factorization: 제공 원문 범위 독립 감사

작성일: 2026-11-23

## 1. 범위 및 결론

이번 감사는 사용자가 대화로 제공한 (1) Python factor model과 (2) CUDA 생성기의 원문을 대상으로 한다. 이전 보고서의 단순한 메시지 기반 수학 감사보다 범위를 넓혔지만, 접근이 막혔던 기존 경로를 다시 읽거나 권한을 바꾸지 않았다.

다음은 제공되지 않았다: import 대상 `model`, `generate`, `verify_host`의 전체 원문, 기반 `solve.cu`, 실제 CUDA의 `cv_mod`·`redc64`·`csub`·`shoup` 본체, `gq` 정의, `tw1i` 생성·원본 k_i1 stage0, 새 CPU 검산 하네스와 로그. 따라서 **제공된 모델·생성기의 정적/산술 감사**이며 전체 GPU 프로그램이나 미제공 함수의 검증이라고 주장하지 않는다.

결론:

- 모델의 mixed basis, sqrt 세 번, digit FFT8 factorization은 수학적으로 성립한다.
- 제공 생성기는 이전에 우려한 두 핵심 범위·스케일 문제를 실제로 수정한다. A쪽 점곱 입력을 canonical로 줄인 뒤 REDC에 넣고, B의 gb에서 기존 1/N을 버리지 않고 1/(8N)으로 바꾼다.
- beta=theta^(-d)2^t_d는 digit inverse 이후 k_i1에 적용된다. 이전에 경계했던 잘못된 digit-frequency 위치로의 이동은 이 생성기에서 보이지 않는다.
- cv_mod의 제시된 두-factor 오차식에서 u32 안전성을 도출하는 대수와 숫자는 맞다. 단, 실제 cv_mod가 없으므로 반올림 factor의 전체 포함 여부 및 그 코드와의 연결은 확정할 수 없다.
- `basis['roots'][P]['omega8']`를 검사한 Python 모델과 달리, 생성기는 `gq`에서 omega를 다시 만든다. 모델의 omega 검증이 이 별도 생성 경로의 차수 검증을 대신하지 않는다.
- 최종 scale 융합은 positive GS 및 해당 tw1i 원소가 맞을 때 정확하다. 원본 k_i1 stage0의 부호·테이블 연결은 제공 범위 밖이다. 정수 곱수만으로 GPU 속도를 결론 내릴 수 없다.

기존 모델 실행·수정, CUDA 생성기 실행, 서버 접수·등록, GPU 실행은 하지 않았다. 제공된 `run()`은 JSON을 쓰고 생성기는 solve.cu를 쓰므로 그대로 실행하지 않았다. 이 보고서만 새로 저장했다.

## 2. 제공된 CPU 검산 결과의 의미

사용자 제공 별도 추출 CUDA의 CPU 검산 결과:

| 대상 | 보고된 검사 수 | 보고된 환경 |
|---|---:|---|
| 점곱 | 262144 | ASan/UBSan 통과 |
| cv_mod | 3200000 | ASan/UBSan 통과 |
| CT/GS | 9408 | ASan/UBSan 통과 |
| 최종 융합 출력 | 50176 | ASan/UBSan 통과 |
| 상수 | 8192 | ASan/UBSan 통과 |
| CRT 바이트 | 121856 | ASan/UBSan 통과 |

이는 이번 세션에서 재실행한 결과가 아니라 **사용자 제공 시험 결과**이다. 실제 테스트 소스·입력·binary·로그는 제공되지 않았다. 따라서 sanitizer 설정이나 전체 입력 커버리지를 독립 확인했다고 쓰지 않는다.

수치상 9408=16*49*4*3이고, 50176=16*49*4*8*2여서 7개 경계값 쌍·4개 twiddle·세 butterfly 및 8개 scale의 조합 수와 일관된다. 이는 가능한 구조의 일관성 확인이지 하네스가 정확히 그 구조임을 확인한 것은 아니다.

ASan/UBSan은 실행된 CPU 입력에서 강한 실용 증거지만 unsigned wrap은 원래 정의된 연산이므로 sanitizer만으로 잔여 정확성이 증명되지는 않는다. GPU의 인덱싱·동기화·실제 intrinsic/FMA·컴파일 옵션·자원·속도도 별도다. 아래 all-input 결론은 시험 횟수가 아니라 범위와 대수로 증명한다.

## 3. 소수, sqrt 및 모델의 omega

상수는 Rw=2^32, CY=32*9699327=310378464이다. 모델의 탐색 범위 k=1..16383은 p<2^31을 덮고, 30비트 small과 지정 31비트 large를 분리한다. 이 범위의 primality 검사를 위한 사용된 Miller–Rabin bases는 충분하다. 앞선 독립 계산에서도 선택된 소수는 trial division으로 확인했다.

혼합 기저는 다음과 같다.

    1070727169 1065484289 1062862849 1060765697
    1048707073 1034813441 1015283713 1010565121
     999161857  985661441  958922753  924844033
     922877953  911081473  899678209 2147352577

log2(M)=479.3804617813845, Hmax/M=0.305326154233315365…이다.

### sqrt 세 번

eighth 후보는 CY^((p-1)/8)=1을 만족한다. F_p^*의 차수 L=p-1은 8의 배수다. CY=g^(8a)이므로 첫 sqrt의 두 지수는 4a와 4a+L/2로 둘 다 4의 배수다. 두 번째 sqrt의 두 지수도 짝수다. 따라서 세 번의 sqrt는 부호 선택과 무관하게 가능하다.

모든 선택된 p에서 CY는 0이 아니다. 제공 sqrtmod가 a=0을 허용하지 않는 것은 이 용도에서는 문제가 아니다. 앞선 독립 참조 계산은 각 소수의 모든 8개 부호 분기를 확인했고 모두 서로 다른 8제곱근이었다. 실제 모델도 theta^8=CY를 정확히 assert한다.

모델은 g를 quadratic nonresidue로 선택한다. omega=g^((p-1)/8)이면 omega^4=-1이므로 primitive 8th root다. 모델의 assert도 이를 직접 확인한다.

### 새 연결 검토: 생성기는 다른 omega 경로다

CUDA 생성기는 모델의 `roots[*]['omega8']` 대신 `powmod(gq,(p-1)/8,p)`를 쓴다. 제공 부분에는 gq 정의와 omega^4=-1 확인이 없다.

- gq가 primitive field generator 또는 적어도 quadratic nonresidue이면 맞다.
- gq가 단지 primitive 2N-th root라는 조건만 가지면 부족하다. 예를 들어 p=985661441에는 v2(p-1)=22가 있다. order 2^17의 gq를 사용하면 (p-1)/8이 2^19의 배수여서 이 식의 omega는 1이 된다.

따라서 모델의 assert가 CUDA의 별도 omega 생성까지 검증한 것으로 간주해서는 안 된다. gq의 실제 정의 또는 해당 생성 경로의 omega^4=p-1 검사가 필요하다는 **연결 조건**이다. gq가 제공되지 않았으므로 실제 버그라고 단정하지 않는다. 이 감사에서는 코드를 변경하지 않았다.

## 4. 정수 표현과 all-input CRT margin

이전 대화의 e, WIDTH, weight와 일치한다는 전제하에, 독립적으로 계산한 bound는 다음과 같다.

    e=[0,219,437,656,874,1092,1311,1529,1747]
    w=[219,218,219,218,218,219,218,218]
    t=[0,0,1,1,2,3,3,4]
    log2 Hmax=477.66888486256846.

carry-free 식은 sum d_i*2^e_i=a-q*s7을 준다. delta 및 +1 carry flag는 정확 입력 경로에 남아야 한다. 모델의 H와 weight 정의 자체는 import 대상으로 원문이 제공되지 않았지만 위 고정 설계에 대해서는 앞선 독립 정수 계산으로 확인했다.

S=sum y_l(M/p_l), y_l ≡ C_d(M/p_l)^(-1) mod p_l이면

    S=C_d+v*M, z=sum y_l/p_l=v+C_d/M.

모델의 rankerr는 Fraction으로 계산되고 mixed의 half-integer assert도 정확한 유리수 비교다. 조건부 FP32 상계

    eps_rank=64*((1+2^-24)^20-1)+2^-120
            ≈ 0.0000762939885135

를 쓰면 margin은 약 0.194597551778171이다. 2^-120은 표시상 미미하며 누락된 연산 하나를 덮는 guard로 사용할 수 없다.

실제 rank 함수는 제공되지 않았다. 20-factor 상계를 적용하려면 unsigned cast, reciprocal 상대오차, 곱, 합산 깊이를 모두 포함해야 한다. reciprocal을 이미 반올림한 p에서 다시 계산하면 factor 하나를 더 잡아야 할 수 있지만 21로 넓혀도 이 기저의 큰 margin 때문에 결론은 유지된다.

생성기의 p31 최종 출력은 [0,2p31), 나머지는 최악 [0,4p)이다. 따라서 z<62이고 64 상계는 보수적이다. d>0의 최종 출력은 Shoup를 거쳐 작은 소수에서도 [0,2p)다. d=0의 top branch만 30비트 쪽에서 [0,4p)일 수 있다. **모든 출력이 2p라는 전역 주장은 하면 안 된다.**

새 M으로 cofactor inverse와 CRT 정수/float 양쪽을 함께 구성해야 한다. 해당 기반 generate/CRT 함수는 제공되지 않았으므로 그 생성 결과까지 독립 확인하지 않는다.

## 5. small16 반례와 코드의 사소한 엄밀성 문제

eligible 30비트 소수 16개만 쓰면 Hmax/Msmall=0.776612075952302343…이다. 마지막 prime은 844234753이다.

모델은 r_i=2^(w_i-1)-1의 모든 공간 계수가 같은 두 입력을 구성한다. s_i=0이며 입력은 [0,q)에 속한다. 공간 계수 N-1에서 negacyclic wrap 부호가 모두 양수이므로 attainable 식은 실제 C0를 준다. 이 C0는 Msmall/2보다 크며 ratio가 표시 정밀도에서 위 상계에 가깝다. nearest rank가 원하는 C0 대신 C0-Msmall을 반환하는 반례다.

범위는 **이 표현·eligible 기저·중앙 nearest-rank 복원**이다. 다른 16-prime 표현이나 guide·다른 복원 구간까지 불가능하다는 뜻은 아니다.

사소하지만 엄밀성상 `assert attainable>math.prod(...)/2`는 Python `/` 때문에 float 비교다. `2*attainable>math.prod(...)`라면 정확 정수 비교가 된다. 반례가 경계에서 매우 멀어 현재 결론을 흔들지는 않는다. 모델 파일은 수정하지 않았다.

## 6. 제공 모델의 FFT8·csub·REDC는 범위 증명이 닫힌다

### csub

0<=x<Rw, 0<m<Rw일 때 min(x,(x-m) mod Rw)는 x>=m이면 x-m, 아니면 x다. 따라서 x<2m이면 canonical interval [0,m)를 준다.

### FFT8

bit reversal의 교환 1↔4, 3↔6은 맞다. stage별 E는 0,1,2,3만 쓰며 E=0은 곱을 생략한다. 각 e8_db는 U를 canonical로 만들고, V는 unity 또는 Shoup 뒤 canonical로 만든다. 그러므로 U+V와 U+p-V는 항상 [0,2p)다.

CUDA의 e8_dfft 입구에서 csub(x,2p)는 작은 소수의 [0,4p) 값을 [0,2p)로 줄인다. p31 입력이 이미 [0,2p)라면 그대로 둔다. 이 입구 정리는 Python fft의 입력 전제와 연결된다.

### REDC: 이전 우려가 실제 수정되었다

실제 제공 호출은 `redc64((u64)csub(a[d],p)*b[d],p,pinv)`다. digit FFT 출력은 두 쪽 모두 <2p이고, A쪽만 추가 csub하여 <p로 만든다. 따라서

    T < 2p^2 < p*Rw    (모든 선택된 p<Rw/2).

제공 Python redc와 같은 subtractive Montgomery 식이면

    m=T_low*p^(-1) mod Rw
    v=T_high-high(m*p)+p

이고 T_high<p, high(m*p)<p라서 0<=v<2p<Rw다. uint32 중간 wrap은 최종값이 이 구간에 있으므로 최종 low word를 손상하지 않는다. p31에서 양쪽을 lazy로 곱하던 이전 반례는 **이 호출에는 적용되지 않는다.**

실제 CUDA redc64 본체는 제공되지 않았다. 이 식과 같은 pinv 부호·형식인지까지는 범위 밖이다. 사용자 제공 262144 점곱 통과는 그 연결을 지지하는 CPU 증거다.

## 7. 제공 CT/GS/gsn과 stage0

p31은 2p=4294705154<Rw, 4p=8589410308>Rw다.

### CT

큰 소수 branch는 U와 **Shoup 이후 V**를 각각 canonical로 만든다. 합·차는 <2p<Rw다. 이전에 경계했던 ‘raw 입력만 canonical, Shoup 결과는 lazy’ 문제가 해소되어 있다.

작은 소수 branch는 U<4p를 csub(U,2p)로 <2p로 줄이고 Shoup(V)<2p와 더하므로 <4p<Rw다. 이 branch에는 기존 CT의 U,V<4p 전제가 필요하다.

### GS 및 gsn

큰 소수는 두 입력을 canonical로 만든 뒤 합 <2p, 차 U+p-V 또는 V+p-U <2p를 만든다. Shoup 입력·출력 모두 u32다. 작은 소수는 입력이 <2p일 때 합·차가 <4p<Rw이고 출력은 <2p다.

따라서 작은 소수 GS에 CT의 <4p 출력이 축소 없이 직접 들어가도 된다는 뜻은 아니다. FFT 및 NTT 단계 사이의 전제 연결은 별도다. f2의 digit inverse 이후 값은 <2p이므로 제시된 경로에서는 해당 연결이 맞는다.

### e8_ct0

큰 소수는 입력 <2p면 두 번 csub로 안전하다. 작은 소수 branch는 입력 <2p를 요구하며 출력은 <4p다. cv_mod의 제시된 (0.47195p,1.52805p) 계약은 첫 변환 stage0의 이 전제를 충족한다. 다른 치환 지점의 실제 입력 생산자는 기반 solve.cu가 없어 확인하지 못했다. 함수 이름 stage0 자체가 범위 증명은 아니다.

## 8. 정규화·상수 fold의 실제 위치

alpha_i=theta^i*2^(-t_i), beta_d=theta^(-d)*2^t_d이다. 두 DFT의 점곱과 비정규화 역DFT는 digit convolution의 8배를 낸다. B의 Rw/8과 Montgomery의 Rw^(-1)이 이를 상쇄한다.

    alpha_i*alpha_j*beta_d
      =theta^(i+j-d)*2^(t_d-t_i-t_j)
      =delta^wrap*2^(5wrap+t_d-t_i-t_j)
      =delta^wrap*2^epsilon_ij.

제공 모델의 expected와 일치한다. 공간 negacyclic NTT는 digit 축과 독립이다.

CUDA host patch는 기존 `inv(mp)*inv(N)*Rw`를 `inv(mp)*inv(8*N)*Rw`로 바꾼다. 따라서 **기존 1/N 및 CRT cofactor inverse를 버리지 않는다.** 이전 보고서에서 제기한 normalization 누락 가능성은 이 제공 코드로 해소된다. 여기서 기반 R이 Rw=2^32라는 계약을 전제한다.

f2는 digit inverse를 끝낸 후 xa에 돌려놓고 공간 inverse를 진행한다. i1의 마지막 단계에 beta가 적용된다. 따라서 beta를 digit inverse 전으로 잘못 옮기는 순서는 아니다. beta는 digit별 상수라 같은 digit의 공간 inverse와 교환할 수 있다.

입력 theta 삽입은 기존 2^(-t_d) weight 처리 직후다. 그 v 처리 루프가 모든 raw-byte·-2^w·+1·delta flag 열에 공통 적용되는지는 import 대상 generate 코드가 없어 직접 확인하지 못했다. 사용자 제공 8192 상수 검산은 이 연결의 중요한 증거지만 실제 검사식은 제공되지 않았다.

## 9. cv_mod 보편 범위: 숫자는 확인, 실제 연산 식은 미제공

주어진 좁은 범위는 다음 계약으로 도출된다.

- 정확 정수 X의 quotient를 q=X/p라 한다.
- approximate quotient의 오차가 eps 이내이고 마지막 integer 선택이 nearest라서 |qhat-q|<=1/2+eps이다.
- 최종 값이 **V=X-qhat*p+p**다.

그러면

    (1/2-eps)p <= V <= (3/2+eps)p.

이는 이전 보고서의 ‘trunc quotient, +p 없는 잔차’ 반례와 다른 알고리즘이다. nearest와 +p를 실제로 쓰는 계약이면 그 반례를 새 cv_mod 실패라고 주장해서는 안 된다.

### 제시된 수치 재계산

pmin=899678209이다. 제시된 숫자는 qmax 약 156433.305와 일치한다. 예를 들어 보수적 Xmax=2^47+2^31, qmax=Xmax/pmin를 쓰면

    eps = qmax*((1+u)*(1+2u)-1)+65535/pmin
        ≈ 0.02804529858299064.

Xmax=(2^31-1)*(2^16+1)을 쓰면 약 0.02804529856996495이다. 따라서 제공된 0.02804529856은 근삿값으로 읽어야 하며, 엄밀 상계로 출력할 때는 **0.028045299처럼 바깥쪽으로 올림**하면 된다.

정확 유리수 비교로 다음을 확인했다.

    eps < 0.028045299
    0 < V < 2p
    V <= floor((1.5+0.028045299)*2147352577)
      = 3281252010 < 2^32.

따라서 두-factor 계약 및 위 Xmax가 맞으면 사용자 제공의 (0.47195p,1.52805p), 정수 최대 3.28125201e9는 안전하다. 하위 16비트 누락을 65535/pmin로 잡는 것은 보수적이다.

### 아직 닫히지 않은 부분: factor 배정

실제 cv_mod 식이 없으므로 (1+u)와 (1+2u)가 어떤 연산을 포함하는지 확정할 수 없다.

- 두 번째 factor가 이미 전체 approximate division/multiply의 오차를 포함하면 제시된 식을 쓸 수 있다.
- integer→float, reciprocal 상대오차 2u, 별도 RN 곱셈이 세 독립 오차라면 (1+u)^2*(1+2u)-1이 필요하다.
- reciprocal 오차가 u이고 별도 cast와 RN multiply가 있다면 보수적으로 (1+u)^3-1을 쓸 수 있다.

예를 들어 reciprocal 2u에 별도 RN 하나를 추가한 보수적 eps는 약 0.0373694518370이고 최대 실수 출력은 약 3301274254.21로 여전히 u32 및 2p 안이다. 즉 **추가 오차 factor 하나는 좁은 숫자의 증명을 바꾸지만 이 설계의 u32 안전성 자체를 무너뜨리지는 않는다.**

단, 실제 입력 X의 signedness와 Xmax, low-word 조립, quotient의 nearest 변환, +p, 실제 reciprocal 계약은 해당 코드에서 확인해야 한다. 그 본체는 제공되지 않아 함수 수준의 보편 안전 인증은 이 감사 범위 밖이다. CPU 3200000 통과는 이를 대체하는 보편 증명이 아니다.

## 10. 최종 GS fusion: 맞는 식과 원본 연결 조건

제공 코드의 큰 소수 경로는 U,V를 canonical로 만든 뒤

    top = beta*(u+v)
    bottom = (beta*w)*(u-v)

를 Shoup로 계산한다. 작은 소수에서는 u,v<2p, sum과 차+2p<4p<Rw이고 큰 소수에서는 <2p<Rw여서 Shoup 입력이 안전하다. d=0은 beta=1이므로 top 곱을 생략한다.

scale.z는 beta*tw1i[P*256+1].x mod p이고 그 합성값으로 Shoup quotient도 새로 만든다. u64 두 상수 곱은 p^2<2^62라서 안전하다. Shoup quotient끼리 잘못 곱하는 구현은 보이지 않는다.

다만 생성기는 원본 stage0 body를 정확히 일치 검사하지 않고 두 marker 사이를 잘라 바꾼다. 다음 연결을 확인해야 한다.

1. 원본 마지막 bottom이 w*(u-v)인가? gsn형 w*(v-u)이면 부호 또는 w를 바꿔야 한다.
2. 마지막 w가 정확히 tw1i[P*256+1].x이고 j 및 공간 tile에 독립적인가?
3. scale이 저장되는 x의 digit/공간 순서가 원래 출력 순서와 같은가?

제공된 Python 모델의 fused 테스트는 의도한 positive GS 식을 검증하지만 원본 solve.cu의 그 위치가 동일 연산인지를 증명하지는 않는다. 사용자 제공 50176 출력 시험이 실제 기저 stage 연결까지 대조했다면 강한 추가 증거다. 그 비교식이 제공되지 않았으므로 이 보고서는 연결을 확정하지 않는다.

## 11. 실제 소스 수준 비용: 맞는 수치와 빠진 비용

### digit FFT

length8 radix2 한 번의 12 butterfly 중 비자명 twiddle은 5개다. 두 forward와 한 inverse이므로 15/prime/full-frequency, 전체 16개 소수에서는 240이다. 점곱은 8*16=128 REDC/full-frequency다. 같은 eight-digit schoolbook 64*16=1024 raw products와의 감소량이다.

15 Shoup 외에 36 butterflies의 기본 합·차, canonical 감산, bit reversal, register load/store, 분기와 데이터 이동이 있다. 1024/128=8을 전체 속도 배수로 해석하면 안 된다.

### final GS 추가 7/2

제공 새 루프는 pair 하나에서 8개 digit의 bottom 8 Shoup와 d>0 top 7 Shoup를 수행한다. 기존 bottom 8 Shoup를 대체한다고 보면 pair당 추가 7, 공간 coefficient당 7/2가 맞다. 단위는 **8-digit 묶음 전체의 공간 위치당**이다. digit scalar 하나당 평균은 7/16이다.

이는 기존 최종 pair에 이미 하단 Shoup가 있음을 전제로 한 논리 연산 수다. 원본이 하단 w=1 곱을 아예 생략했다면 비교 기준이 달라져 추가가 7까지 커질 수 있다. 실제 마지막 twiddle의 연결은 앞 절의 범위 밖이다. GPU 컴파일러의 ternary predication, register pressure 및 SASS instruction 비용도 이 숫자와 같다고 보장되지 않는다.

### 새 상수 테이블

c_e8df는 2*16*3*sizeof(uint2)=768 bytes, c_e8scale은 8*16*sizeof(uint4)=2048 bytes로 총 2816 bytes다. 기존 constant-memory 전체 용량·cache·로드 및 새 register 요구량까지는 계산하지 않았다.

### CRT K step과 사용자 제공 121856 bytes

8*16개의 u32 residue는 512 byte columns이고, rank 8개와 Cfix 1개를 더하면 logical K=521이다. K32 정렬이면 padded K=544다. 1747비트의 219바이트 결과를 N8 정렬하면 224바이트이고

    544*224=121856

로 사용자 제공 검산 바이트 수와 정확히 일치한다. 따라서 해당 배치라면 rank+Cfix의 추가 K32 한 step은 실제 비용이며 이미 이 총량에 반영된다.

또한 8192=2(A/B)*8(digit)*16(prime)*32(input columns)라서 입력 상수 수와 일관된다. 다만 실제 table 원문이 없어 원소 폭이나 검사 대상의 완전성을 이 등식만으로 확정하지 않는다.

121856은 dense padded matrix 크기와 맞는 숫자이지, nonzero MMA tile 수나 sparse 생략 가능량이 아니다. model.crt_masks 원문/결과가 제공되지 않아 실제 sparse tile 비용은 재계산하지 못했다. shifted E_i의 숫자 bit-length와 비영 구간 폭, rank 음수 상수·Cfix의 조밀성은 별도로 세어야 한다.

## 12. 엄밀한 상태 구분

### 제공 코드로 확인한 사항

- mixed basis의 선택 및 exact Fraction margin 검사 구조.
- sqrt 세 번과 모델 omega primitive assertion.
- FFT8의 bit reversal, 5 nontrivial twiddle/변환 및 canonical butterfly.
- A canonical·B<2p를 사용하는 REDC 진입 범위.
- p31 CT에서 Shoup 결과까지 canonical로 만드는 수정.
- GS/gsn의 큰 소수 범위와 e8_ct0의 조건부 범위.
- B의 inv(8N) 유지, digit inverse 뒤의 beta 적용 순서.
- 합성 scale에 대해 새로 Shoup precompute하는 구조.

### 제공 범위 밖 또는 조건부인 사항

- 실제 cv_mod 코드와 제시된 두-factor 오차 계약의 일치.
- gq의 성질 및 생성기가 별도로 만든 omega의 차수.
- base k_i1의 최종 부호·twiddle·인덱스와 fused replacement의 동일성.
- generate의 input flag 전열에 theta/gb가 적용되는 구체적 루프.
- 실제 CUDA redc64와 모델 redc의 부호/형식 일치, 전체 공간 NTT 인덱싱.
- model.crt_masks의 실제 sparse MMA 비용과 새 CPU 하네스의 검사식.

이것들은 ‘실제 버그 확정’ 목록이 아니라 이 메시지에 제공되지 않은 연결의 범위다. 현재 제공 코드에서 확정적인 factorization 또는 수정 REDC의 수학 오류를 발견했다고 주장하지 않는다.

## 13. 문헌과 성능 주장 경계

새 광범위 문헌조사는 하지 않았다. 앞선 턴에서 전문을 읽은 1차 자료의 적용 범위만 유지한다.

David Harvey, Faster arithmetic for number-theoretic transforms, arXiv:1205.2926v2.

- https://arxiv.org/html/1205.2926v2
- https://arxiv.org/abs/1205.2926
- 읽은 범위: §2 Algorithm2/Theorem1, §3 Algorithm3/Theorem2 및 Shoup input<beta 확장, §4 Algorithms4–5/Theorems3–4, §5 성능 적용 한계.

Shoup input<Rw, p<Rw/2의 scalar 곱과 p<Rw/4를 요구하는 Harvey lazy butterfly를 구별했다. p31의 canonical/one-canonical REDC 조건과 cv_mod의 구체 수치는 이 문제에 대한 별도 유도다. 문헌이 이 CUDA 후보의 GPU 성능을 증명한다고 쓰지 않는다.

CUDA 후보 생성기와 추출 CPU 검산이 존재한다는 것과 GPU에서 실행·정확성·속도를 검증했다는 것은 다르다. 사용자 제공 상태상 GPU 실행/속도 검증 결과는 없다. 서버 등록·접수나 기존 모델 수정도 이 감사에서 하지 않았다. 문제별 factorization·mixed RNS·상수 융합을 world-first라고 주장하지 않는다.
