# 8분할 mixed-prime: 실제 CUDA 제공 절 대조 최종 보완 감사

작성일: 2026-11-23

## 1. 범위, 원문 식별 및 이전 보고서와의 관계

이번 문서는 이전 감사의 수학·범위·비용 분석을 유지하면서, 사용자가 추가 제공한 실제 CUDA 세 절로 미확인 항목을 보완한다. 새로 대조한 범위는 modular arithmetic 함수들, gq/psi 및 twiddle/gb/digit scale 생성, k_i1 역변환·최종 GS와 저장 경로다. 사용자 설명으로 invp/pm 호출 계약과 조각6 K32 packing도 제공받았다.

사용자 신고 전체 CUDA SHA-256:

    1adf0db2f8417c918144a8825d0d9daf3e9c2a01b172f69e9a5dc407090fc92b

이 값은 **사용자 제공 전체 소스 식별값**이다. 전체 파일 바이트가 제공된 것은 아니므로 이 SHA를 독립 재계산했다고 주장하지 않는다. 보고서 자신의 SHA는 별도로 저장 후 검증한다.

이전 제공원문 감사 보고서 SHA:

    99a83e5e183be193722494fc9fb8b3aaf6218b28152bde98594502ff31c5ef7b

그 보고서의 미확인 사항 중 cv_mod의 실제 식, gq의 성질, R의 의미, 최종 GS의 부호·twiddle 연결은 이번 원문으로 해소되거나 아래처럼 구체화된다. 이전 보고서를 폐기하거나 기존 파일을 수정하지 않았다. 기존 경로 권한 변경·우회, 모델 실행/수정, 서버 접수/등록, GPU 실행은 하지 않았다.

## 2. 최종 판정과 명시적 정정

제공된 국소 함수와 테이블 식에서, 명시한 입력 범위 및 표준 helper 계약하에 새 산술 오류는 발견하지 않았다. 특히 다음을 확인했다.

1. 실제 cv_mod는 단순 floor/trunc quotient 축소가 아니다. FMA magic-bit nearest 선택과 +p 복원을 사용하므로, 이전의 다른 알고리즘에 대한 과대몫 반례를 현재 코드 버그로 적용하면 안 된다.
2. 실제 FMA에는 별도 RN 곱셈이 없다. 이전의 ‘reciprocal·cast 외에 세 번째 RN이 빠졌을 가능성’은 이 함수에는 적용되지 않는다.
3. 실제 H=hi+(lo>>16)의 최댓값을 사용하면 eps=0.02804529855693966…이다. 따라서 제공된 **0.02804529856은 엄밀한 상계로 유효**하다. 이전 보고서에서 더 큰 임시 Xmax로 계산하고 해당 숫자를 단순 근삿값으로만 읽으라고 했던 우려는 여기서 정정한다.
4. gq는 단순한 공간 2N-th root가 아니라 quadratic nonresidue로 선택된다. 따라서 psi와 digit omega의 차수는 모두 보장된다. 다른 gq 선택의 반례는 현재 코드 반례가 아니다.
5. 마지막 twiddle은 w0=psi^(-N/2), w0^2=-1이다. 실제 최종 GS의 부호와 scale.z가 일치하며 기존 하단 Shoup가 비자명하다. 논리 산술 기준 추가 7/2 Shoup의 비교 조건이 충족된다.
6. 조각6은 뒤 여유가 없어도 앞 byte0..2를 flag로 쓰므로 K32에 들어간다. ‘뒤 여유 0이므로 불가능’이라는 결론은 틀리다. 다만 전체 경계 마스크 구현은 제공 범위와 구별해야 한다.

이는 전체 GPU 커널 실행·정확성·속도 인증이 아니다. 남은 구체적 범위는 마지막 절에 적었다.

## 3. 유지되는 정수 표현·기저·CRT 결론

파라미터는 q=2^1747-9699327, N=65536, CY=32*9699327이며

    e=[0,219,437,656,874,1092,1311,1529,1747]
    t=[0,0,1,1,2,3,3,4]

이다. 이전 독립 정수 감사에서 확인한 carry-free identity와 weighted coefficient bound를 유지한다.

    log2 Hmax = 477.66888486256846
    log2 M    = 479.3804617813845
    Hmax/M    = 0.305326154233315365…

혼합 기저는 다음 15개 30비트 소수와 마지막 p31이다.

    1070727169 1065484289 1062862849 1060765697
    1048707073 1034813441 1015283713 1010565121
     999161857  985661441  958922753  924844033
     922877953  911081473  899678209 2147352577

pmin=899678209, pmax=2147352577이다. 동일한 정확 residue를 사용하는 CRT에서

    S=sum y_l(M/p_l)=C_d+vM,
    z=sum y_l/p_l=v+C_d/M

이므로 FP32 rank 오차 64*((1+2^-24)^20-1) 약 0.0000762939885135를 포함해도 half-integer margin은 약 0.194597551778171이다. 실제 rank 합산식·순서는 이번 세 절에 포함되지 않아 그 구현과 20-factor 예산의 연결까지 새로 검증한 것은 아니다.

eligible 30비트 소수 top16만 사용한 중앙 nearest-rank 표현은 유효한 상수입력 C0/M≈0.776612075952302343…에서 실패한다는 이전 반례도 유지한다. 이 주장을 다른 digit 표현·보조정보·다른 복원 구간 또는 모든 16-prime 방법의 불가능성으로 넓히지 않는다.

## 4. cv_mod의 실제 연산을 끝까지 해석

Rw=2^32, u=2^-24라고 하자. 함수 API의 전제는

    0<=lo,hi<2^31,
    pmin<=p<=pmax,
    invp=(float)(1.0/(double)p),
    invp16=invp*65536.f,
    pm=0x4B400001u*p (mod Rw)

이다. 이 전제하에 다음은 모든 lo,hi에 대한 범위·잔여 증명이다.

### 4.1 정수 X와 단 한 번의 uint→float

정확한 정수를

    X=lo+hi*2^16,
    A=hi+(lo>>16),
    L=lo & 65535

라 두면 X=A*2^16+L이고 0<=L<=65535다.

    Amax=(2^31-1)+32767=2147516414 <2^32.
    X0max=Amax*65536=140739635707904.

따라서 A 계산에서 u32 overflow가 없고 __uint2float_rn은 unsigned A를 올바르게 변환한다. A가 2^31을 조금 넘을 수 있으므로 signed cast로 바꾸면 안 된다.

### 4.2 invp16 오차와 FMA의 역할

p는 binary64에서 정확히 표현된다. binary64 division의 오차와 FP32 cast를 합쳐도 invp의 상대오차는 2u보다 작다. 65536 곱은 정상 범위의 2의 거듭제곱 배율이라 정확하고 추가 반올림이 없다.

f=RN32(A), rho=invp16라 하고 h=f*rho를 수학적 정확 곱으로 두면

    |h-A*2^16/p|
      <= (X0max/pmin)*((1+u)*(1+2u)-1).

실제 함수는 h를 먼저 FP32로 반올림하지 않는다. __fmaf_rn(f,rho,12582912.f)가 정확 곱과 덧셈을 한 번만 반올림한다. 이 FMA를 별도 MUL+ADD로 바꾼 분석이나 구현은 같은 계약이 아니다.

X/p와 h의 차이에는 생략한 L/p도 있으므로

    eps=(X0max/pmin)*((1+u)*(1+2u)-1)+65535/pmin
       =0.02804529855693966…
       <0.02804529856.

마지막 strict inequality는 BigInt 유리수 교차곱으로 확인했다. 이전의 더 큰 가상 Xmax=2^47+2^31을 쓸 필요가 없으며, 실제 Amax를 사용한 제공 숫자가 맞다.

### 4.3 magic FMA는 단위 간격에서 nearest 정수를 만든다

M0=12582912=1.5*2^23이고 FP32 bit pattern은 B0=0x4B400000이다. h>=0이며 보수적 최대 h는 약 156433.333015 미만이다. 따라서 M0+h는 [2^23,2^24) binade 안에 완전히 머문다. 이 구간의 FP32 간격은 정확히 1이다.

그러므로 FMA 결과 t는

    t=M0+k, k=nearest_even(h)

이고 __float_as_uint(t)=B0+k다. 이는 float 값을 integer로 cast하는 것이 아니라 일정 binade의 mantissa bit 차이를 추출하는 기법이다. ties도 M0가 짝수이므로 nearest-even과 일치한다.

### 4.4 pm이 magic bit와 +p를 동시에 복원한다

pm=(B0+1)*p mod Rw이므로 함수 반환 low word는

    X + (B0+1)p - (B0+k)p
      = X+p-kp  (mod Rw)

이다. 이름을 V로 두자. |k-X/p|<=1/2+eps이므로

    (1/2-eps)p <= V <= (3/2+eps)p.

따라서 0<V<2p<Rw이고 최종 low word는 단순 congruence만 맞는 것이 아니라 **그 범위의 정확한 정수 V**다. hi<<16, pm, 정수 곱의 중간 wrap은 이 최종 범위 증명 때문에 안전하다.

제공 eps와 바깥쪽으로 더 느슨한 eps<0.028045299를 사용해 정확 정수 비교로도

    V <= 3281252010 <4294967296

을 확인했다. 즉 제공된 (0.47195p,1.52805p) 및 최대 약 3.28125201e9는 안전하다. p31에서 4p가 u32를 넘는 것과 모순이 없다. 이 함수는 실제로 2p보다도 작은 구간을 만든다.

### 4.5 다른 quotient 반례와의 구별

k가 floor(X/p)과 다르다는 사실은 이 함수의 버그가 아니다. 필요한 것은 shifted nearest remainder가 u32 범위 안에 있다는 점이다. 이전에 설명한 ‘trunc한 과대 quotient를 빼고 unsigned 잔차를 한 번 감산하는 함수’는 +p와 magic nearest가 없는 다른 알고리즘이다. 현재 cv_mod를 그 반례로 반박하지 않는다.

FP32 quotient 선택이 들어가지만 결과 residue는 정확하다. 이 오차가 부동소수점 convolution 오차처럼 이후 계수에 누적되는 것은 아니다.

함수 주석의 p 구간과 error<0.02, (0.48p,1.52p)는 옛 계약을 적은 것이다. 이번의 넓은 2u reciprocal 증명은 (0.47195p,1.52805p)를 사용한다. 주석을 현행 보편 증명과 구별해야 하며 주석 불일치 자체를 함수 반례라고 하지 않는다.

## 5. csub, Shoup, REDC 및 CT/GS

### csub와 Shoup

u32 x,m에서 min(x,x-m)는 unsigned wrap을 이용한 한 번의 조건부 감산이다. 0<m<Rw, x<Rw일 때 x>=m이면 x-m이고 아니면 x다.

ws=floor(w*Rw/p), 0<=w<p, a<Rw이면 Shoup의 참 잔차는

    0<=a*w-floor(a*ws/Rw)*p<2p<Rw.

따라서 코드의 unsigned low-word 식은 올바른 lazy residue다. ‘any a’는 u32 전체를 뜻한다. u32를 넘는 수까지 허용한다는 뜻은 아니다.

### 실제 redc64와 모델

pinv=p^(-1) mod Rw라는 모델 계약하에 실제 함수는

    hi-high((lo*pinv mod Rw)*p)+p

로 모델과 정확히 같은 subtractive REDC다. T<p*Rw이면 hi<p, high(m*p)<p라서 0<=v<2p<Rw이고 v≡T*Rw^(-1) mod p다.

이전 제공 생성기는 digit FFT의 A를 csub(a,p)로 canonical로 만들고 B<2p와 곱한다. 따라서 T<2p^2<p*Rw가 성립한다. 양쪽 lazy를 그대로 곱하던 반례는 현재 호출에 적용되지 않는다. 실제 pinv 저장값이 이 양의 역원 계약과 일치해야 한다는 전제는 남는다.

### CT/GS와 stage0

큰 소수 CT는 U와 Shoup 결과 V를 모두 canonical로 만들고 합·차를 <2p에 둔다. GS/gsn도 두 입력을 canonical로 만든다. 작은 소수의 CT<4p, GS<2p 계약과 digit FFT 입구의 csub(x,2p) 연결은 이전 감사대로 맞다.

cv_mod가 <2p이므로 그 출력을 받는 e8_ct0의 입력 계약도 충족한다. 다른 stage0 치환 위치의 producer 전체는 제공되지 않았으므로 전체 데이터흐름 인증까지 확장하지 않는다.

p31을 포함해 2p<Rw라는 사실이 핵심이다. 4p를 만들지 않는 수정은 실제 함수에 존재한다.

## 6. gq/psi/omega/root 테이블: 이전 공백 해소

실제 gq loop는 gq^((p-1)/2)=-1을 직접 만족시킨다. 따라서

    psi=gq^((p-1)/(2N)), psi^N=-1

이고 psi의 차수는 정확히 2N이다. 실제 bad root 검사도 이를 확인한다.

또한

    omega=gq^((p-1)/8), omega^4=-1

이므로 digit8 DFT의 primitive root다. p-1의 2-adic valuation이 17보다 큰 소수에서도 성립한다. 앞 보고서에서 든 ‘gq가 공간 2N-th root일 뿐인 경우’는 실제 loop와 다르므로 현재 코드의 문제로 남겨두지 않는다.

tw1f와 tw1i는 ordinary root에 대한 Shoup 표다. Rf/Ri의 mf는 x*(2^32 mod p) mod p이므로 Montgomery 표다. 두 표현을 혼동하지 않는 현재 생성식이 확인된다. R을 2^32 mod p로 저장해도 유한체에서 Montgomery radix와 동치다.

선택된 16개 소수에 대해 독립 BigInt 계산으로 psi^N=-1, omega^4=-1, 마지막 w0^2=-1, gb의 아래 normalization identity를 전부 확인했다. 각 소수의 NR gq는 순서대로

    11,3,7,3,5,3,3,3,5,3,3,5,5,5,7,5

였다. 이는 전체 생성 파일 SHA 검증이나 GPU 실행을 의미하지 않는다.

CY의 8제곱근 theta에 sqrt를 세 번 적용할 수 있다는 이전 증명도 그대로 유지한다. 다른 theta 선택을 가정해 현재 테이블이 틀렸다고 하지 않는다. 입력 theta와 출력 inverse theta가 일관되면 어느 8제곱근도 올바른 factorization을 준다.

## 7. gb와 digit 복원 스케일

호스트에서 mp=product_(o!=P) primes[o] mod p이며, 제공 코드는

    gb=mp^(-1)*(8N)^(-1)*(2^32 mod p) mod p

를 계산한다. independent BigInt 참조에서 모든 소수에 대해

    gb*mp*(8N) ≡ 2^32 mod p

를 확인했다.

digit inverse의 비정규화 인자 8, 공간 inverse의 N, 점곱 REDC의 2^(-32)가 이 gb와 상쇄되어 CRT가 요구하는 mp^(-1) residue를 남긴다. 1/N이나 CRT cofactor inverse가 사라지지 않았다.

alpha_i=theta^i*2^(-t_i), beta_d=theta^(-d)*2^t_d이면

    alpha_i*alpha_j*beta_d
      =CY^wrap*2^(t_d-t_i-t_j)
      =delta^wrap*2^(5wrap+t_d-t_i-t_j)

로 원래 unequal-width weighted output과 일치한다. beta는 앞서 제공된 f2 digit inverse 이후 i1에 적용되고, 최종 저장 전에 residue 자체를 복원하므로 rank 앞에 적용해야 한다는 조건도 충족한다.

입력 flag weight까지 alpha와 gb가 적용되는 전체 생성 loop는 아직 전문이 제공되지 않았지만, 이 상수의 대수와 i1 적용 위치는 확인했다.

## 8. 실제 i1 마지막 GS와 추가 7/2 Shoup

brv가 16-bit reversal이라는 표 정의에서

    tw1i[P*256+1].x=psi^(-brv(1,16))
                      =psi^(-32768)=psi^(-N/2)=w0.

따라서 w0^2=-1이고 w0는 1이 아니다. 실제 i1은 t0=tw+1을 읽고, scale.z에도 정확히 beta*w0를 넣는다. 마지막 연산은

    top=beta*(u+v),
    bottom=(beta*w0)*(u-v)

이다. 앞 단계에서 호출하는 것은 positive gs이며 최종 식도 positive GS다. f2의 gsn과 혼동할 이유가 없다. d=0은 beta=1이라 top 곱을 생략한다.

작은 소수에서는 u,v<2p, sum과 difference+2p<4p<Rw이므로 Shoup에 안전하다. 큰 소수에서는 u,v를 canonical로 줄여 sum과 difference+p<2p<Rw다. d=0 top은 작은 소수에서 <4p, 큰 소수에서 <2p다. 나머지 branch는 Shoup를 거쳐 <2p다.

기존 마지막 GS에는 비자명 하단 w0 Shoup가 있다. 이를 beta*w0 Shoup로 대체하고 d>0의 top 7개에 추가 Shoup를 적용하므로, 8-digit 묶음의 공간 pair당 추가 7개, 공간 coefficient당 7/2가 맞다. digit scalar 하나당 평균은 7/16이다.

이는 소스 논리 산술 수다. 컴파일러의 predication·실제 SASS·레지스터·테이블 로드·범위 보정 비용이 7/2라는 뜻은 아니다. scale.z가 때로 trivial해지는 최적화 여부와 관계없이 비교 기준의 기존 w0가 비자명함은 증명된다.

t0를 읽고 마지막 본문에서 scale.z를 쓰는 것은 의미상 누락이 아니다. scale.z가 beta*t0.x이기 때문이다. t0의 불필요한 로드가 실제로 제거되는지, register/load 비용이 남는지는 SASS 없이는 단정하지 않는다.

## 9. K32 조각6: 앞 3바이트 재사용은 가능

조각6의 시작 e6=1311, 폭 w6=218이다. 원본 word40의 시작은 bit1280이므로 local offset은 31이고 digit 구간은 local bit31..248이다. 32-byte window 전체는 bit0..255다.

따라서 data는 byte3..31의 29개 byte column을 사용하고, 앞 byte0,1,2는 digit에 속하지 않는다. flags6={0,1,2}로 이 세 column을 쓰면 **뒤쪽 여유가 0이어도 29+3=32**다. 이전의 byte-start 배치와 동일한 물리 정렬이라고 가정하거나 뒤 여유만으로 K32를 부정하면 안 된다.

raw source의 낮은 24비트를 지우고 flag를 넣는 것은 이 세 column과 원본 인접 digit의 충돌을 막는다. 정수 r6 추출에서는 두 partial boundary의 외부 bit도 마스킹하거나 동등한 보정으로 상쇄해야 한다.

- byte3에서는 MSB 한 비트만 digit6에 속한다. 직접 mask하는 구현의 data 부분은 byte3 & 0x80이다.
- byte31에서는 LSB 한 비트만 digit6에 속한다. 직접 mask하는 구현의 data 부분은 byte31 & 0x01이다.

그러한 구현의 word mask 예는 첫 word의 data mask 0x80000000, 마지막 word의 data mask 0x01ffffff다. 첫 word의 low24에는 flag를 별도로 삽입할 수 있다. 이 방식이면 byte3 weight 2^(24-31)=2^-7에 MSB 128을 곱해 digit LSB 1을 정확히 복원한다. 마스크 대신 flag/weight 등을 이용한 대수적으로 동등한 보정도 가능하며, 특정 마스크 명령이 반드시 있어야 한다는 뜻은 아니다.

‘낮은24비트 마스킹’ 설명만으로 byte3 low7과 마지막 byte high7의 처리 또는 동등 보정까지 보였다고 할 수는 없다. 전체 packing code가 미제공이라 이 처리가 이미 존재하는지 여기서는 단정하지 않는다. 이는 **K32 공간 불가능 판정이 아니라 실제 bit 배선의 범위 한계**다. theta/gb/flag weight의 전체 적용 loop도 같은 이유로 아직 완전 대조 대상이 아니다.

## 10. 비용, CRT 크기와 남은 옛 주석

digit FFT 한 번은 12 butterfly 중 비자명 Shoup 5개다. 두 forward와 한 inverse는 15/prime/full-frequency이고 16개 소수에서 240이다. raw pointwise Montgomery products는 같은 eight-digit schoolbook 기준 1024에서 128로 줄어든다. 36 butterfly의 합·차 및 canonicalization, register·shuffle·load·표 비용은 별도다.

c_e8df와 c_e8scale는 합계 2816 bytes를 추가한다. 최종 추가 Shoup는 앞 절의 조건이 실제로 충족되므로 논리 기준 56/spatial-position이다. 이를 REDC와 같은 단위로 합쳐 전체 속도 비율을 만들 수 없다.

8*16 u32 residue의 512 byte columns, rank8과 Cfix1을 합한 logical K521을 K32 정렬하면 K544다. output219 bytes를 N8 정렬하면224이고 544*224=121856으로 제공된 CRT 검사 바이트 수와 일치한다. dense 크기이지 실제 sparse MMA 생략 수는 아니다.

### 새로 주의할 옛 CRT bound 주석

제공 i1의 끝 주석에 있는 ‘124*2^32*q+509*q’는 4*31 residue를 설명하던 값이다. 현재 residue word 수는 8*16=128이다. 따라서 **124라는 계수를 새 구조의 증명으로 그대로 인용하면 안 된다.** fp32 31-term margin 주석도 현재 기저의 rank 증명이 아니다.

조건부로 새 CRT가 128개 u32×[0,q) weight와 9개 byte×[0,q) rank/constant 항의 비음수 합이라면 보수적으로

    S<(128*Rw+9*255)q=(128*Rw+2295)q<2^1787

를 얻는다. 또한 그 quotient 상계에 delta를 곱해도 2^64보다 작다. 즉 이 조건에서는 56-word와 k*delta u64라는 마지막 결론을 유지할 수 있다. 그러나 실제 CRT의 signed/bias/Cfix 상수·누산 코드가 이번 절에 없으므로 이 조건부 대체 bound가 곧 실제 구현 인증인 것은 아니다.

주석의 0.08 ms/0.13 ms도 이번 mixed 후보를 새로 GPU 측정한 결과가 아니다. 현 후보의 속도 근거로 가져오지 않는다.

## 11. 시험과 이번 증명의 구별

사용자 제공 별도 CPU/ASan/UBSan 통과 결과:

    cv_mod 3200000
    점곱 262144
    최종 GS 출력 50176
    CRT 바이트 121856

이것은 사용자가 보고한 시험이며 본 세션에서 하네스·binary·로그를 받아 재실행한 결과가 아니다. 앞선 메시지의 CT/GS 9408 및 상수8192 보고와도 구별해 보존한다.

이번에 독립 수행한 계산은 다음이다.

- 실제 Amax에 대한 eps 정확 유리수 비교 및 u32 출력 상계.
- magic float bit pattern, 단위 binade 유지 및 pm 상쇄식.
- 16개 소수의 gq/psi/omega/w0/gb identity BigInt 재계산.
- K32 조각6의 bit/byte 위치와 조건부 CRT overflow bound 계산.

cv_mod 증명은 API 입력 box lo,hi<2^31 전체에 대한 것이다. 시험 3200000개를 그 보편 증명으로 대체하지 않았다. 정확한 quotient가 아니라 범위가 맞는 shifted residue라는 성질을 증명했다.

## 12. 아직 미확인인 항목을 구체화

1. 전체 CUDA 파일 바이트가 없으므로 사용자 신고 SHA를 독립 대조하지 못했다. 이 보고서는 제공 세 절과 앞서 제공한 모델·생성기 범위만 감사했다.
2. lo/hi를 실제로 만드는 MMA accumulator 조립 전체와 모든 cv_mod 호출이 lo,hi<2^31 계약을 만족하는지의 caller-level 연결은 미제공이다.
3. K32 전체 gather/경계 마스크·flag 삽입·모든 입력 weight에 theta/gb를 접는 실제 loop는 전문이 없다. 조각6 용량은 가능하지만 모든 bit 배선을 검증한 것은 아니다.
4. pinv=p^(-1) mod2^32, ws=floor(w*2^32/p), brv의 bit reversal 등 helper/상수 계약은 모델 및 표 의미로 사용했다. 해당 초기화 전부와 실제 테이블 bytes의 독립 대조까지 했다고 하지 않는다.
5. i1의 국소 최종 GS 부호·scale 연결은 해소했다. 그러나 RCW/RCS/I1_CPW, sa/sw/sc 정의, CTA·warp 배치, 전체 load/store/swizzle 범위와 race는 세 절만으로 인증하지 못한다.
6. 제공 i1에는 V&1의 시험 입력, V&4의 연산 bypass, V&2의 store 제한 분기가 있다. 이번 산술 감사는 정상 분기다. 실제 정상 launch가 해당 시험 플래그를 쓰지 않는지의 instantiation/호출부는 제공되지 않았다.
7. 전체 rank float accumulation, CRT bias/Cfix·carry·최종 q reduction 및 실제 sparse 타일 비용은 여전히 제공 범위 밖이다. 새 구조에 old124/509 주석을 그대로 쓰지 말아야 한다.
8. GPU 실행·정확성·race·컴파일 자원·SASS·총속도는 미검증이다. CPU sanitizer 통과와 구별한다.

이 목록은 확인되지 않은 부분의 정확한 범위이며 실제 오류가 확정되었다는 뜻은 아니다. 반대로 해결된 cv_mod/root/gb/국소 최종 GS 항목을 계속 ‘원문 없음’으로 남기지도 않는다.

## 13. 문헌·신규성·최종 상태

새 광범위 문헌조사는 하지 않았다. 이전에 전문을 읽은 David Harvey, Faster arithmetic for number-theoretic transforms, arXiv:1205.2926v2의 §2–4를 scalar Shoup와 lazy butterfly 전제 구별에만 사용한다.

    https://arxiv.org/html/1205.2926v2
    https://arxiv.org/abs/1205.2926

p<Rw/2인 Shoup와 p<Rw/4를 요구하는 lazy butterfly를 구별하고, p31의 canonical 경로 및 이 cv_mod magic-FMA 증명은 제공된 식에 대해 별도 유도했다. 다른 sqrt 선택이나 다른 quotient 복원법의 반례를 실제 코드의 오류로 오인하지 않는다.

**최종 상태:** 제공된 실제 함수 계약하에 cv_mod 보편 범위, NR 기반 roots, gb normalization, 국소 최종 GS scaling 및 논리 7/2 추가 Shoup를 확인했다. 앞3바이트를 쓰는 조각6 K32도 공간상 성립한다. 남은 범위는 위의 전체 caller/packing/CRT/launch 및 GPU 통합 검증이다. 코드·모델·서버는 변경하지 않았으며 GPU 속도나 world-first를 주장하지 않는다.
