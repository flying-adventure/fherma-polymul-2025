# 8분할·15×30비트 + 1×31비트 factorization 독립 산술 감사

작성일: 2026-11-23

## 0. 감사 범위와 차단 사항

**중요: 요청된 로컬 원문 세 파일은 모두 파일 접근 정책에 의해 읽기가 거부되었다.** 따라서 아래 결과는 사용자 메시지의 설계를 대상으로 한 독립 수학·범위 감사이지, 해당 Python 모델이나 JSON/Markdown 내용을 읽고 대조한 코드 감사가 아니다.

[blocked] 원문 대조 및 원문 SHA 확인:
- `<local>`
- `<local>`
- `<local>`

허용 경로에서 독립 BigInt 참조 계산을 수행했다. 기존 모델 수정, GPU 구현·실행, 서버 접수·등록은 하지 않았다. 따라서 특정 코드 행의 버그나 현재 구현의 통과 여부를 주장하지 않는다. 원문을 읽을 수 있는 권한 또는 허용 경로에 놓인 원문 사본이 있어야 차단된 코드 감사를 완료할 수 있다.

## 1. 요약 판정

1. 제안된 혼합 기저의 소수·8제곱근 존재·CRT 여유는 확인된다. log2(M)=479.3804617813845, Hmax/M=0.305326154233315365…이다.
2. CY의 8제곱잉여 조건을 확인한 뒤 sqrt를 세 번 하는 방법은 선택된 모든 소수에서 가능하다. 각 단계의 ± 선택도 전부 가능하다. 참조 계산에서 각 소수마다 8개 서로 다른 최종 근을 얻었고 전부 theta^8=CY를 만족했다.
3. 30비트 eligible 소수 16개만 쓰는 기저에는 유효한 상수입력 반례가 있다. 단, 불가능 주장은 **이 표현의 중앙 nearest-rank 복원**에 한정한다. 모든 16-prime 방식의 불가능성은 아니다.
4. theta^d 2^(-t_d), 2회 digit-DFT와 1회 비정규화 역DFT, B의 Montgomery R/8, theta^(-d)2^(t_d)의 조합은 대수적으로 맞다. 공간 NTT의 1/N과 CRT preconditioner는 별도로 유지해야 한다.
5. p31에 4p-lazy u32 일정을 그대로 쓰면 틀린다. CT/GS뿐 아니라 digit DFT, Montgomery 점곱 입력, folded stage0, 변환 축소, 최종 출력까지 범위를 연결해야 한다.
6. raw product 1024→128과 15 Shoup/prime/frequency는 해당 radix-2 그래프에서 맞다. 최종 GS의 추가 7/2 Shoup는 **기존 비자명 하단 Shoup가 있는 최종 butterfly**에 융합할 때의 수치다. 항상 성립하는 무조건적 비용 상한은 아니다.
7. 실제 `cv_mod`는 [blocked]이다. 다만 단순 FP32 몫 추정이 1 과대평가되는 구체적 반례가 있으므로, 한 방향 보정만으로 충분하다고 가정할 수 없다.

## 2. 기저와 근의 독립 재계산

N=65536, delta=9699327, CY=32 delta=310378464이다. 각 후보는 p=1 mod131072이고 CY^((p-1)/8)=1 mod p인지 검사했다. 이 조건에서 가장 큰 30비트 소수 15개와 지정 p31을 재계산했다. 선택된 16개는 별도의 trial division으로도 소수임을 확인했다.

다음 theta와 omega는 이번 독립 참조 계산에서 생성한 값이다. 읽지 못한 모델의 실제 테이블 값이라고 주장하지 않는다. omega는 theta와 별도로 만든 primitive 8th root이다.

| p | 참조 theta, theta^8=CY | 참조 omega, omega^4=-1 |
|---:|---:|---:|
|1070727169|953250637|989608748|
|1065484289|753335844|321377791|
|1062862849|130725805|706332808|
|1060765697|52015005|283572643|
|1048707073|787455576|32000216|
|1034813441|977928724|885758939|
|1015283713|326265774|271869591|
|1010565121|835192352|249772156|
|999161857|228766504|974063825|
|985661441|546309575|638176233|
|958922753|823534215|121841004|
|924844033|774929026|488711599|
|922877953|265274183|296799674|
|911081473|6366449|354660060|
|899678209|784737613|637839995|
|2147352577|2119017313|324740324|

주의: theta는 CY의 8제곱근이고, digit DFT에 필요한 omega는 1의 **원시** 8제곱근이다. 둘을 혼동하면 안 된다. theta의 임의 거듭제곱이 원시 omega를 준다고 가정할 수도 없다.

### sqrt 세 번이 모든 부호 분기에서 가능한 이유

F_p^*의 차수를 L=p-1, 생성자를 g라 하자. 8|L이고 CY=g^(8a)이다. 첫 제곱근의 지수는 4a 또는 4a+L/2이며, L/2가 4의 배수여서 둘 다 4제곱잉여다. 두 번째 제곱근도 지수가 짝수여서 두 부호 모두 제곱잉여다. 따라서 세 번째 sqrt까지 항상 가능하다.

선택된 p는 2^17|p-1이므로 필요한 8|p-1보다 강하다. 독립 참조 계산은 각 소수에서 2^3개 부호 분기를 모두 전개했고, 최종 8개가 서로 다르며 모두 CY의 8제곱근임을 확인했다. 실제 모델의 sqrt 함수·반환값·테이블 연결은 원문 차단으로 확인하지 못했다.

## 3. carry-free 정수 표현과 HPS 여유

지수와 폭은 다음과 같다.

    e = [0,219,437,656,874,1092,1311,1529,1747]
    w = [219,218,219,218,218,219,218,218]
    t = [0,0,1,1,2,3,3,4]

사용자의 carry-free 식은 내부 ±carry가 망원합으로 지워져 sum(d_i 2^e_i)=a-q s7을 준다. d0의 delta s7을 제외한 나머지 +1 항도 실제 정수 잔여식에 포함해야 한다. 모든 부호는 raw r_i의 topbit여야 하며 순차 carry를 적용한 뒤 다시 구한 부호여서는 안 된다.

D0=2^218+delta, Di=2^(w_i-1)을 쓰고, k=(i+j) mod8에 대해

    epsilon_ij = e_i+e_j-e_k-1747*wrap ∈ {0,1}
    H_k = N sum_(i+j mod8=k) D_i D_j 2^epsilon_ij delta^wrap

를 정확한 정수로 계산했다. log2 H_k는 다음과 같다.

    477.66888486256846
    476.7944157671889
    476.79441584155984
    475.7944159159307
    475.7944160150918
    475.20945396059585
    473.2094552992704
    454.32192809488737

혼합 기저 M에 대해 Hmax/M=0.305326154233315365…이다. 따라서 y_l ≡ C_k (M/p_l)^(-1) mod p_l이고 S=sum y_l(M/p_l)이면

    S = C_k + v M
    z = S/M = v + C_k/M.

FP32 z 계산 오차가 epsilon_f일 때 |C_k|/M+epsilon_f<1/2이면 round(z_hat)=v가 모든 입력에서 성립한다.

u=2^-24, 사용자가 제시한

    epsilon_f = 64*((1+u)^20-1)
              ≈ 0.0000762939885135

를 적용하면 총 거리는 약 0.305402448221829이고 반정수까지의 여유는 약 0.194597551778171이다. 이는 통계적 성공률이 아니라 입력 전체의 결정적 여유다. 정확한 정수 비교로 Hmax/M<0.306 및 epsilon_f<0.000077도 확인했으므로 표시 소수의 반올림에 의존하지 않는다.

p31 출력이 [0,2p31), 나머지가 [0,4p_l)이면 z<15*4+2=62라서 64 상계는 보수적이다. 이 경우 rank는 0..62에 들어가며 기존 0..64 바이트 예산도 안전하다.

### FP32 상계의 조건

20-factor 상계에는 unsigned y→FP32 변환, reciprocal 상대오차 ≤2u, RN 곱셈, 비음수 16항 합산의 반올림을 포함해야 한다. 실제 덧셈 순서가 그 깊이 이내인지 확인해야 한다. 정확한 p에서 RN(1/p)를 만든 테이블이면 reciprocal 오차 ≤u다.

반면 p를 먼저 FP32로 바꾸고 RN reciprocal을 취한 결과의 보수적 상대오차는 (1+u)/(1-u)-1이지 엄밀하게 항상 2u 이하는 아니다. 이 경우 한 factor를 추가해 21 정도로 잡아도 큰 여유 때문에 결론은 바뀌지 않는다. 원문 없이 해당 테이블 생성법을 확정하지 않는다.

## 4. small16 실패: 주장 범위와 실제 반례

8제곱근이 있는 30비트 후보 중 가장 큰 16번째는 844234753이다. 이 16개만 쓰면 Hmax/Msmall=0.776612075952302343…이다.

상계 초과만으로 실제 실패를 주장하지 않고, 다음 유효 입력을 구성했다. 모든 공간 계수에서 두 입력 모두

    r_i = 2^(w_i-1)-1, s_i=0

로 놓는다. 입력 정수는 [0,q)에 속한다. 이때 d_i=r_i이다. 두 상수 다항식의 negacyclic 곱에서 공간 계수 N-1은 모든 N개 항이 양수이므로 digit output 0은

    C0 = N sum_(i+j mod8=0) d_i d_j 2^epsilon_ij delta^wrap

이다. 정확한 정수 계산으로 2*C0>Msmall을 확인했으며 C0/Msmall은 표시 정밀도에서 0.776612075952302343…이다. 따라서 z=v+C0/Msmall에 nearest를 적용하면 v+1을 선택하여 C0-Msmall을 복원한다. 원하는 C0가 아니다.

결론 범위: **이 unequal-width 표현, eligible-prime 집합, 부가정보 없는 중앙 nearest-rank 복원**에서 top16 small basis가 실패한다. 이를 모든 16×30비트 RNS, 다른 digit 표현, guide/범위 비트 추가, 다른 복원 구간의 불가능성으로 일반화하면 안 된다. 이전에 모든 friendly prime 중 큰 16개를 사용한 비-factorized 방식의 성공도 모순이 아니다.

## 5. factorization·Montgomery·정규화 순서

혼동을 피하려고 공통 digit radix를 Bc=2^219, Montgomery radix를 Rw=2^32로 구별한다.

    e_i = 219i-t_i
    alpha_i = theta^i 2^(-t_i) mod p
    beta_k  = theta^(-k) 2^(t_k) mod p
    theta^8 = CY = 32delta mod p.

primitive omega로 digit DFT를 정의하자. 두 forward DFT의 점곱에 비정규화 inverse DFT를 적용하면 cyclic digit convolution의 8배가 나온다. B 쪽에 Rw/8을 넣고 점곱에서 Montgomery REDC를 한 번 적용하면 Rw와 8이 모두 상쇄된다. 여기서 Rw/8=2^29이며 공통 radix Bc/8을 뜻하면 안 된다.

출력 k의 계수는

    alpha_i alpha_j beta_k
      = theta^(i+j-k) 2^(t_k-t_i-t_j)
      = 2^(5wrap+t_k-t_i-t_j) delta^wrap
      = 2^epsilon_ij delta^wrap.

즉 원래 weighted C_k와 정확히 일치한다.

독립 참조 계산에서 16개 소수 각각에 대해 64개 digit 기저쌍 (i,j)의 8개 출력을 전부 대조했다. A에 alpha, B에 alpha*Rw/8, 점곱에 Rw^(-1), 비정규화 inverse DFT, beta를 적용한 결과가 원래 weighted bilinear tensor와 전부 일치했다. 이는 해당 유한체 대수 합성의 완전 기저검사이지 실제 CUDA butterfly 코드·범위의 검증은 아니다.

### 빠뜨리면 틀리는 상수

- 공간 inverse NTT가 비정규화라면 1/N은 별도로 필요하다. B 전처리 Rw/8이 기존 gb의 1/N이나 CRT cofactor inverse를 대체하는 것이 아니라 필요한 요소와 곱해져야 한다.
- 예: 공간 역변환이 비정규화이고 gb에 (M/p)^(-1)/N을 흡수하는 설계라면 B의 전체 공통 인자는 Rw/(8N)*(M/p)^(-1)이다.
- digit inverse에도 1/8을 적용하면 Rw/8과 중복되어 결과가 1/8로 축소된다.
- beta는 rank 입력 y와 CRT 정수 합 S 양쪽에 동일하게 반영되어야 한다. CRT 정수 weight에만 흡수하고 z=sum y/p를 그대로 두면 안 된다.
- alpha는 raw-byte weight뿐 아니라 -2^wi, +1, delta flag weight까지 전부 곱해야 한다.
- theta의 선택을 바꾸면 alpha와 beta를 함께 바꿔야 한다. forward A/B와 inverse의 omega·부호·bit reversal도 일치해야 한다.
- Shoup의 floor(W*Rw/p)와 Montgomery의 W*Rw mod p는 서로 다른 테이블 표현이다. 상수 융합 때 혼용하면 안 된다.

## 6. p31 u32 범위: canonical 조건의 정확한 위치

p31=2147352577에 대해

    Rw  = 4294967296
    2p  = 4294705154 < Rw
    4p  = 8589410308 > Rw.

따라서 p<Rw/4를 전제로 한 4p-lazy 일정은 쓸 수 없다. signed int32와 unsigned int32의 비교·곱셈·변환도 구별해야 한다.

### Shoup 자체는 가능

0≤W<p, W'=floor(W*Rw/p), 0≤x<Rw이면

    q = floor(W' x/Rw)
    0 ≤ Wx-qp < p + xp/Rw < 2p < Rw.

따라서 1 HI+2 LO의 Shoup는 p31에서도 lazy [0,2p) 출력을 낼 수 있다. 정규화가 필요하면 추가 조건부 감산한다. W'는 unsigned 32비트여야 한다.

### 안전한 CT

여기서 U는 비곱셈 branch, V는 twiddle 곱셈 결과라고 명확히 정의해야 한다.

1. U를 [0,p)로 줄인다.
2. V=Shoup(w,Y)를 계산하고 V도 [0,p)로 줄인다. Y 자체는 [0,2p)여도 Shoup 입력으로 안전하다.
3. U+V, U+p-V를 사용하면 둘 다 [0,2p)이고 모든 중간값이 u32에 들어간다.

raw 입력 U,Y만 canonical로 만들고 **Shoup 결과 V를 lazy로 둔 채** U+V를 계산하는 것은 충분하지 않다. 합이 3p에 접근할 수 있다.

### 안전한 GS와 folded stage0

두 입력 U,V를 먼저 [0,p)로 줄이고

    s=U+V, d=U+p-V, out=(s,Shoup(w,d))

로 계산하면 두 출력은 [0,2p)다. [0,2p) 입력을 그대로 더하면 4p에 접근하여 overflow한다. folded stage0가 REDC 결과 두 개를 받아 GS를 수행한다면 REDC 결과에도 이 canonical 조건을 적용해야 한다.

carry-aware 대체 알고리즘을 별도로 증명하는 것은 가능하지만 기존 4p 일정의 무조건 재사용은 아니다. 4*p, p<<2, signed sign-bit 비교 같은 표현도 함께 재검토해야 한다.

### Montgomery 점곱에도 별도 조건이 필요

표준 양의 REDC는 T<p*Rw이면 출력 <2p이고 T+m*p<2*p*Rw<Rw^2여서 u64 누산도 안전하다.

- 두 피연산자가 canonical이면 T<p^2이므로 안전하다.
- p31에서 한쪽 <p, 다른 쪽 <2p만 보장해도 T<2p^2<p*Rw라서 충분하다.
- **양쪽이 [0,2p)라는 사실만으로는 부족하다.**

실제 정수 반례: a=b=2p-1=4294705153, T=a*b=18444492351204753409. m=(-T*p^(-1)) mod Rw로 계산한 비보정 REDC는 5368315910으로 Rw를 초과한다. T+m*p도 65비트가 필요하다. carry를 버린 u64 합 또는 u32 반환값은 잘못될 수 있다.

따라서 CT/GS를 수정하는 것만으로 digit DFT 출력의 lazy 값을 받아 수행하는 점곱까지 자동으로 안전해지지 않는다. 한쪽 canonical 등 REDC 진입 범위를 보장해야 한다. 30비트 쪽도 양쪽 4p 입력을 무조건 곱하면 안 된다. p<Rw/4에서 한쪽 canonical·다른 쪽 <4p이면 T<4p^2<p*Rw라는 별도 안전 조건은 쓸 수 있다.

### 이전 no-HI power-of-two restoration 재사용 금지

이전 a<<t 기반 복원은 p<2^30과 충분히 큰 p라는 조건을 사용했다. 새 30비트 풀에는 그 하한보다 작은 소수가 있고, p31은 p<2^30 자체를 위반한다. 이번 beta=theta^(-d)2^t의 일반 Shoup에 그 옛 경로를 무심코 재사용하면 안 된다.

## 7. cv_mod FP32 근사 축소: 확인되지 않은 고위험 지점

실제 함수는 원문 접근 차단으로 검사하지 못했다. 다음은 특정 현행 코드의 버그 단정이 아니라, 근사 몫과 보정 방향을 증명해야 한다는 반례다.

p=2147352577, x=p-1=2147352576에서

    inv = RN_FP32(1/p)
    qhat = trunc(RN_FP32(RN_FP32(x)*inv))

를 계산하면 qhat=1이다. 정확한 floor(x/p)는 0이고 잔차 x-qhat*p=-1이다.

그러므로 잔차를 u32로 wrap한 다음 r>=p일 때 한 번 빼는 보정만으로 충분하다고 할 수 없다. 예컨대 -1을 unsigned화한 뒤 p를 한 번 빼면 2147614718이 되어 올바른 x가 아니다. 과대추정 시 add-p를 포함한 borrow/carry 처리, 편향된 quotient 설계, signed 범위 또는 더 넓은 잔차 증명이 필요하다.

감사해야 할 실제 계약은 입력 x의 signedness·최대값, reciprocal 생성 방식, RN/approx 연산 종류, quotient 변환, 잔차 폭, 과대·과소추정 보정 횟수다. 이들 없이 p31 cv_mod의 안전 판정은 [blocked]이다.

## 8. 상수 융합 순서와 비용

### 15 nontrivial Shoup

표준 radix-2 length-8 DFT 하나는 12 butterflies이고, unity를 제외한 twiddle 곱은 5개다. 두 forward와 한 inverse이므로 15개라는 수치는 맞다. inverse의 1/8은 앞의 B 처리에 흡수되어야 한다.

이 수치는 digit FFT의 덧셈·뺄셈·canonicalization·shuffle·로드를 세지 않는다. theta 입력 weight가 기존 conversion 상수표에 흡수되더라도 테이블·데이터 배치·레지스터 비용이 사라지는 것은 아니다.

### beta를 최종 공간 GS에 융합

같은 digit d의 공간 GS 출력이

    (u+v, w*(u-v))

라면 beta_d를 곱한 결과는

    (beta_d*(u+v), (beta_d*w)*(u-v)).

하단 w Shoup를 beta_d*w Shoup로 바꾸고 상단에 beta_d Shoup를 추가할 수 있다. beta_0=1이므로 비자명 출력 스케일은 최대 7개 digit이다. N/2 쌍에 대해 추가 횟수는 7N/2 per prime이다.

따라서 **전체 8-digit 묶음의 공간 위치 하나당** 7/2 추가 Shoup라는 단위가 맞다. scalar digit coefficient 하나당으로 표현하면 평균 7/16이다.

다만 이것은 하단에 기존 비자명 Shoup가 실제로 있을 때의 비용이다. 최종 stage가 w=1이라 기존 곱을 생략했다면 하단도 새 곱이 되어 최대 7N, 즉 7 per prime/spatial-position으로 증가할 수 있다. 표준 merged odd-root의 해당 마지막 twiddle이 비자명인 경우에는 7N/2를 적용할 수 있지만, 실제 커널 위치는 원문으로 확인하지 못했다. 기존 두 출력에 모두 스케일 곱이 있었다면 추가량은 더 작아질 수도 있다.

p31에서 u,v를 canonical로 만든 뒤 sum/difference<2p를 Shoup에 넣으면 융합 출력도 <2p다. beta_d*w의 Shoup quotient는 합성 상수로 정확히 새로 계산해야 한다. quotient 테이블끼리 단순 곱하는 것은 안 된다.

### 이동 가능한 선형축과 이동하면 안 되는 위치

beta_d는 digit별 상수라 같은 digit의 공간 역NTT와는 교환할 수 있다. 따라서 digit inverse가 완료된 뒤의 공간 최종 GS로 옮기는 것은 대수적으로 안전하다.

그러나 diag(beta)와 digit inverse DFT는 일반적으로 교환하지 않는다. digit-frequency lane에 beta_d를 붙여놓고 output digit 스케일과 같다고 간주하면 틀린다. 두 종류의 역변환이 코드에서 교차 실행된다면 인덱스의 의미를 추적해야 한다. mod p 상수 결합이 가능하더라도 기존 lazy 범위와 ordinary/Montgomery 영역은 다시 증명해야 한다.

### 비용을 비교할 때 유지할 항목

같은 16-prime eight-digit 표현의 schoolbook 64 products/prime/frequency와 비교하면 raw product 수는 1024→128이다. 대신 digit FFT는 240 Shoup/full-frequency, 조건부 GS 융합은 56 Shoup/spatial-position을 추가한다. 후자는 최종 하단 곱이 없으면 112까지 달라질 수 있다. 서로 다른 비용 단위인 REDC와 Shoup를 단순 합쳐 speedup 비율을 만들 수 없다.

DFT 3회에는 36 butterflies, 즉 기본 합·차 72개와 범위 보정이 있다. p31 canonicalization, folded stage0 재배치, register pressure, prime별 dispatch, 추가 표, shuffle, CRT rank 8바이트와 Cfix의 K padding, 메모리 이동을 별도로 세어야 한다. 실제 CTA 배치에 따라 분기 비용도 달라진다.

## 9. CRT·byte tile에서 그대로 남는 검토 사항

- M과 M/p, CRT cofactor inverse, gb, rank 보정, bias/Cfix 모두 새 16개 혼합 기저로 재생성해야 한다.
- beta 복원 뒤의 같은 y를 z=sum y/p와 정수 CRT 두 경로에 사용해야 한다.
- 중앙 복원식은 C_k=sum y_l(M/p_l)-rank_k*M이다. 2^e_k 최종 재결합과 rank*M*2^e_k 항을 모두 포함해야 한다.
- signed rank 상수를 q의 양수 보수로 바꾸면 sparse 상수가 조밀해질 수 있다. Cfix 역시 별도 실제 타일 수를 세어야 한다.
- source byte 시작점을 floor(e_i/8)로 잡으면 digit 길이는 [28,28,28,28,28,28,29,28]이어서 logical 32-byte tile에 flag 3개가 들어간다. 그러나 4-byte aligned source 시작이면 [28,31,30,30,29,28,32,31]이 되어 digit6에 flag 공간이 없다. 모델의 K32 주장은 실제 마스킹·gather·padding 계약과 연결해야 한다.
- boundary byte 마스크, 원시 topbit 추출, 안전한 마지막 source load도 유지해야 한다. theta와 gb를 접은 weight는 flag 열에도 적용한다.

## 10. 실제 읽은 1차 문헌과 적용 경계

새 광범위 문헌조사는 하지 않았다. 필요한 범위 정리를 위해 다음 저자 논문 전문을 읽었다.

David Harvey, “Faster arithmetic for number-theoretic transforms”, arXiv:1205.2926v2, 2013-09-25.

- 전문 URL: https://arxiv.org/html/1205.2926v2
- 기록 URL: https://arxiv.org/abs/1205.2926
- 읽은 절: §1, §2 Algorithm 2/Theorem 1, §3 Algorithm 3/Theorem 2 및 Shoup T<beta 확장, §4 Algorithms 4–5/Theorems 3–4, §5의 성능 적용 한계.
- §2는 p<beta/2인 canonical butterfly를 분석한다. §3은 Shoup 곱 입력이 T<beta까지 가능함을 명시한다.
- §3의 2p-lazy butterfly와 §4의 4p-lazy butterfly는 p<beta/4를 가정한다. p31에는 이 전제를 적용할 수 없다.
- §4의 Montgomery butterfly도 p<beta/4를 전제로 한다. 본 보고서의 p31 canonical/one-canonical REDC 조건은 별도 유도이며 그 theorem을 확장 적용했다고 주장하지 않는다.
- §5는 특정 CPU 실험이다. RTX GPU의 시간·승률을 뒷받침하지 않는다.

혼합 소수의 CRT 대수 자체에는 동일 bit-width 조건이 없다. 다만 기계어 범위 최적화는 소수별로 다르다. digit DFT factorization, lazy arithmetic, mixed RNS와 문제별 상수 융합을 world-first라고 주장하지 않는다.

## 11. 최종 상태

수학상 조건부 통과: mixed basis의 margin, sqrt 세 번, factorization 및 Rw/8 정규화, 복원 beta의 필요성.

확정된 위험: p31 4p-u32 overflow, 양쪽 lazy Montgomery 점곱의 실제 overflow 반례, 단순 cv_mod 몫의 과대추정 반례, beta를 digit inverse 전으로 잘못 이동하는 경우, 최종 stage에 기존 Shoup가 없을 때 7/2 비용을 적용하는 오류, 이전 no-HI restoration의 새 기저 무조건 재사용.

[blocked] 실제 factor_model.py, JSON, 설계 Markdown과의 일치 여부, 현재 cv_mod/CT/GS/folded stage0/비용 계산의 구현 대조. 원문 접근이 없으므로 이 부분을 검증 완료로 보고하지 않는다.

아직 GPU 구현·속도 검증 결과를 제시하지 않는다. 원시 곱수만으로 총속도 또는 서버 채택 가능성을 단정할 수 없다. 기존 모델과 서버는 이 감사에서 수정하거나 등록하지 않았다.
