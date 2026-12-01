# 문헌 검토 범위와 현재 계획의 연결 감사

2026-11-23 21:37 KST의 저장소·로컬 조사 기록 기준이다. **최신 카탈로그 46편에는 본문 확보 흔적과 구체적인 검토 절·적용 메모가 모두 있다. 그렇다고 관련 논문을 전부 찾았거나 모든 방법을 구현했다는 뜻은 아니다.** 현재 계획은 이 조사 이후 나온 8분할의 실제 병목을 고치는 실행 계획이며, 문헌 전체 후보를 빠짐없이 순위 매긴 목록은 아니다.

이 감사의 확정 집계 범위는 `gpu_literature_catalog_20261123.md`의 46편이다. 과거 `papers.md`, `research_*.md`에는 접선 FFT·Circle STARKs·ECFFT 등 별도 문헌이 더 있다. 그 전체 서지를 이번에 다시 확정 집계하지 않았으므로 **프로젝트 전체 논문 수가 46편이라고 말하면 안 된다.**

## 확인한 수와 확인하지 않은 범위

|구분|확인한 범위|
|---|---:|
|최신 카탈로그 연구 문헌|46편, 정규화 제목46개; 명백한 중복 없음|
|유효 PDF와 절별 메모가 연결된 문헌|34편|
|PDF 대신 보존된 본문 텍스트·도구 응답과 절별 메모가 연결된 문헌|12편|
|검토 절과 구체적 적용 판단이 있는 카탈로그 항목|46/46|
|별도 공식 문서|4그룹; PTX8.7/8.8은 한 그룹|
|기존 PDF manifest의 검증 대상|9편 = 대학 도서관 IEEE5 + 공개4; 위34편의 부분집계|
|원문 미확보로 명시된 별도 문헌|WAIFI 장1편; 정정문 확인과 본문 확보를 구분|
|기존 시작 목록|11문서의212 URL; 논문 수·원문 검토 수가 아님|
|모든 페이지 정독·전 세계 관련 문헌 전수조사|증명하지 않음|

관련 Aside 세션과 하위 조사 세션24개의 로컬 기록을 읽고, 실제 PDF에 `pdfinfo`와 제목 대조·SHA-256 검사를 했다. 본문 텍스트는 저장 파일 또는 `messages.jsonl`의 웹 가져오기 응답에 남아 있다. 연구 보고서6개도 기존 해시와 모두 일치했다. **다운로드 사실만으로 읽었다고 판정하지 않았다.** 원문 확보와 함께 보고서의 정확한 절/알고리즘/표 번호, 적용 또는 제외 이유가 존재하는지를 대사했다.

이는 기존 원문 검토 기록의 감사다. 이번 작업에서46편을 전 페이지 다시 읽은 것은 아니다. 실제 원문 표와 본문 일부를 재확인했으며, 예를 들어 TensorFHE+ Table XII는 PDF를 렌더링해서 확인했다. 원문34편과 본문12편 각각의 경로·해시·응답행, 검토 메모의 경로·해시는 [원자료](data/literature_coverage_audit_20261123.json)의 `sources`에 ID별로 보관했다. 구독 PDF 자체는 저장소에 복사하지 않았다.

14편 산술 보고서 +15편 Tensor 보고서 +11편 시스템 보고서 +7편 도서관 보고서 +후속2편을 그대로 더하면49가 된다. HEXL, Maverick, TensorFHE+가 보고서 사이에 겹치므로3편을 빼서46편이다. 카탈로그는 이 중복을 이미 제거했다. 출판판과 프리프린트는 같은 작품의 판본으로 다루며, Stream-K의 긴 프리프린트와 짧은 포스터도 구분한다.

## 원문·일부 검토·선별·미접근의 구분

카탈로그46편 밖의 자료를 하나의 ‘읽음’ 숫자로 합치지 않는다.

|상태|기존 기록의 예|판정|
|---|---|---|
|방법 일부 검토 또는 정량 근거 제외|Modified Split-Radix, Ju–Solomonik 쌍선형 합성곱, NTT Mini, Dissecting Blackwell|앞의 세 개는 방법/식 중심, 마지막은 실제 절을 읽었지만 대상·단위 문제로 정량 예측에서 제외했다. 초록만 본 자료와 같지 않다.|
|범위 선별|Ozaki2.5, FHECore, 다중정밀도 systolic 배열, 정수 기반 부동소수 행렬곱 오차 분석|본문 파일이 있더라도 상세 검토 메모가 없으면46편의 방법·평가 검토 수에 추가하지 않는다.|
|초록·인용 추적|WASP, GhOST, Memento, PtNTT, When NTT Meets Karatsuba, split-radix DGT/Kyber|일부는 완전한 서지조차 아닌 묶음 이름이다. 이 여섯 레이블을 확정 논문 여섯 편이라고 세지 않는다.|
|본문 미확보|WAIFI DOI `10.1007/978-3-032-27574-5_19`|정정문 `_25` 확인을 원래 장을 읽은 것으로 바꾸지 않는다. root가 새로 진행하는 재접근 결과는 이 로컬 감사 뒤의 별도 증거다.|
|후속 조사에만 있음|Klemsa·Percival·Brent–Percival–Zimmermann·Brisebarre 등 FFT 오차 문헌|`hybrid_lift_research_20261123.json`에 별도 절·수정 보고서가 있다.46편은 이 후속까지 합친 전체 총수가 아니다.|

파일 확장자만으로 세면 잘못된다. 실제로 관련 폴더의 `.pdf` 파일6개가 PDF 형식 검사를 통과하지 못했다. Sugizaki의 실패 다운로드에는 별도 유효 본문 텍스트가 있고, Blackwell Pollard-rho에는 별도 유효 미러 PDF가 있다. WAIFI의 실패 파일에는 이런 본문 대체 증거가 없다. Pollard-rho의 정식 서버 PDF와 미러가 byte-identical인지는 기존 기록대로 미확인이다.

## 방법에서 코드와 실험으로의 연결

아래의 ‘실패’는 특정 구현·조합에 한정한다. 논문의 방법 전체가 불가능하다는 뜻으로 사용하지 않는다. 모든 카탈로그 ID는 최소 한 행에 연결했으며 자세한 근거 경로는 JSON의 `method_mapping`에 있다.

|ID|방법·문헌|현재 코드 및 정확한 검증 범위|
|---|---|---|
|M01|지연 나머지·Shoup·정규화 상수 접기 — A01, A03, A04, A06, B02, C08|**이미 사용**. Shoup·지연 나머지·정규화 상수와 conv/f2 융합은 기존 코드의 기반이다. 새 최적화로 세지 않는다.|
|M02|Plantard·BetterBarrett·특수 소수 축소 — A05, A07, A10, A13, B15, D07|**종류별로 다름**. 일반 Plantard/BetterBarrett 전체 구현을 시험한 것은 아니다. GPU에서 실패한 것은 런타임4항 sparse Shoup/K²RED다. 작은 법·정규화 입력의 식을 현재4p 지연 입력에 그대로 옮기지 않는다.|
|M03|불완전 NTT·Karatsuba/Toom·자릿수 다항식 분해 — A02, A11, A12, A14, B14|**일부 실패·일부 미구현**. 공간 NTT 한 단계 생략은 완전 비용 비교에서 우위가 없고 GPU 전체판은 없다. 자릿수 축의 F/FM/Q는 다른 후속이다. Winograd8/16·6곱·학교식8분할의 특정 실패로 계열 전체를 배제하지 않는다.|
|M04|변환·곱·역변환 융합과 온칩 중간값 — A04, B01, B02, B03, B12, D02, D03|**기본 융합 사용, 후속 일부 실패**. conv+앞변환, f2의 변환+곱+역변환은 이미 있다. i1+CRT와4/5평면 판은 실제로 느렸다. 기존 평면을 쓰는 M/FM은 다른 조합이다.|
|M05|고정 바이트 가중치·상수 위상·root 순서 접기 — B04, B05, D04|**가중치 사용, 일부 결합 미구현**. conv_frag에 바이트 가중치가 이미 있다. 큰 B표에 stage0 위상을 넣던 기존판은 표를 제거할 때46µs 빨라졌다. 고정상수 INT8 국소leaf의 실제 포장·복원 비용은 미검증이다.|
|M06|정확한 저정밀 조각·동일 자릿값 누산·국소 보조 RNS — B06, B07, B08, B09, B10, B11, B13|**일부 원리 사용, 새 형식은 모형만**. FP16 길이16의4,096내적과 보조8법의8,199복원을 검사했다. 실제 GPU 포장·누산·복원은 미검증이다. 고정상수 INT8은 논리8MMA여서 FP16의9개를16→9 절약이라 부르지 않는다.|
|M07|producer/consumer 전체 소유권·전치·bank 배치 — A08, B05, C05, C06, D02, D03, D04, D06|**일부 사용·실패, 전체 재배치 미검증**. 미러와 ldmatrix/stmatrix 배치는 있다. 두 소수 warp와512스레드/private 판은 퇴보했다. I와C는 f2/i1 전체 역변환축·소유권을 바꾸지 않는다.|
|M08|작업 묶음·마지막 wave 균형·캐시 거리 — C02, C03|**특정 구현 실패**. kb0는 끝 어긋남을 줄였지만 전체119~151µs 느려졌다. conv-rank 후속도 관문에 실패했다. 재사용 거리와 추가 작업을 세지 않은 sweep 반복은 근거가 없다.|
|M09|실제 의존 사슬의 명령 순서와 레지스터 한도 — C04, C07, D05|**일부 이미 사용**. 기존 f2는 독립 Shoup 네 사슬의 HI를 먼저 발행한다. 단순 교대는 새 제안이 아니다. I의 행 미리읽기는 별도 비교 대상이며 CuAsmRL 자체를 현재 도구로 실행한 것은 아니다.|
|M10|타일 준비 신호·PDL·마지막 소비자 수명 — C01, C06|**PDL 사용, 새 타일 진행은 미구현**. 시작 허용과 데이터 준비·동시상주는 다르다.4평면 누락 간선은 반례로 수정했고4/5평면 판은 느렸다. 기존3평면에서 의존이 끝난 작은 타일을 넘기는 전체판은 없다.|
|M11|CPU IFMA/AMX·타일 포장·CPU/GPU 합류 — A03, C08, C09, C10, D01|**IFMA/병행 사용, 현재 AMX 실패**. AMX 입력변환은1곱6.216→7.813ms,2곱12.368→15.501ms로 퇴보했다. CPU2 후속도12.332~12.394ms다. CPU·GPU·합류 중 늦은 경로를 줄여야 분담 확대에 의미가 있다.|
|M12|입력 비트 경계·소수 수·출력별 복원량 공동 설계 — B08, B09, B13, B14|**증명·구현·실패를 분리**. 새 정확4분할의 넷째 출력30소수는 모형상 가능하다. 균형8분할16소수 S는 GPU 정답을 통과했지만16.769ms로 느렸다. F/FM/Q·I/C는 별도 후속이다.|
|M13|생성 시 다중 워드 곱의 불필요한 항 제거 — A09|**산술·컴파일만**. CRT 곱트리와 flat 올림 탐침의 정답·컴파일은 있다. 전체 CUDA 복원과 GPU 가속은 미검증이다. 큰 유한체 NTT 배율을 전체1747비트 곱에 옮기지 않는다.|
|M14|논문 수치·연산 형식의 적용 경계 — D05, D06, D07|**직접 이식 근거 없음**. carryless 곱은 정수 곱이 아니다. TensorNTT의18.71µs는 배치128 전체 곱이 아니며 법·복원·측정 경계가 불명확하다. Goldilocks shift 축소도 현재 법의 연산이 아니다.|

중요한 구분은 두 가지다. 공간 NTT의 마지막 단계를 생략하는 불완전 NTT와, 계수의 자릿수 축을8점 또는 이차 인수로 바꾸는 현재 F/Q는 동일한 구현이 아니다. 그리고 단독 논문의 ‘연산을 줄였다’는 사실은 SM120의 포장·정규화·공유 교환·레지스터·PDL 대기까지 포함한 전체 시간 절약을 보장하지 않는다.

## 오래된 기록에서 발견한 오류·과도한 해석

아래는 수정 전 스냅샷의 지적이다. root가 `papers.md`의 첫 두 항목을 바로 수정하고 있으므로, 이후 읽을 때는 해당 수정과 이 감사 기록을 함께 본다.

|문서·위치|문제|교정|
|---|---|---|
|`papers.md` TensorFHE+ 수치|초록에 적힌 ResNet 최대1.69배를 본문 대조 없이 사용|원문 초록·도입 자체가 그렇게 보고한다. 그러나 PDF12쪽/인쇄623쪽 Table XII의 동일 A100 행은 ResNet94.9→70.8초로1.340배, LR14.1→8.3초로1.699배다. dnum=3 ResNet62.1초는 다른 설정이다. 조작이라고 부를 문제가 아니라 초록·본문의 모순을 분리해야 한다.|
|`papers.md` TensorFHE 설명|두 GEMM과 Hadamard를 ‘GEMM3개’로 표현|밀집 행렬곱 두 단계 + 가운데 원소별 곱이다.|
|`papers.md` SM120 FP64 설명|FP64 Tensor Core가 조금은 있다는 옛 표현|현재 사용 가능한 SM120 명령 경로로 FP64 Tensor Core·Hopper WGMMA·SM100 tcgen05를 가정하면 안 된다. 최신 명세와 컴파일 검토를 우선한다.|
|`research_exotic_arithmetic.md` 접선 FFT 판정|8점 Winograd 실패면 다른 변환도 끝이라는 일반화|그 구현의 비용 교환이 나빴다는 결과이며 다른 배열·분해의 불가능 증명이 아니다.|
|`research_round4.md` ‘수학 쪽은 막힘’|당시4자릿수/현재 소수/기존 오차 요구를 전체 수학으로 확대|새 균형8분할·16소수의 범위와 FP32 안내복원의 조건부 오차 증명은 다른 가정에서 가능성을 확인했다. 그 구현의 속도는 다시 측정해야 한다.|
|`algorithm_coverage_20261122.md` 8분할 행|19:53 접수 뒤 결과 대기로 남음|20:13 정답 통과·16.769058ms, 같은 실행에서R보다5.545~5.622ms 느림으로 갱신해 해석해야 한다.|
|`research_gpu_ntt_2024_2026.md` 원문 공백|Peregrine/MNEMOS/TensorFHE+/UniNTT 미확보라고 남음|후속 PDF·검토 메모로 해소됐다.|
|`literature_inventory_20261123.json` canonical_sources|212를 작품 중복 제거 수로 오해할 수 있음|DOI `10.1145/3773656.3773673`의 doi.org/dl.acm.org 두 URL, ePrint2025/768의 abs/PDF 두 URL이 따로 있다.212는 URL 수다.|
|초기 arithmetic 조사 보고서|rank-four 역가중치 공짜 흡수와 옛H₃식|`arithmetic-latest-correction.md` 및 최종 root 보고서를 우선한다. CRT의 E와 v 둘 다 계약을 보존해야 하며 H₃=N(2d²+2de)다.|

따라서 ‘모두 원문에서 확인한 수치’라는 옛 포괄 문구를 그대로 답변 근거로 삼으면 안 된다. 반대로 원문 PDF 일부에 문제가 있거나 한 해석이 수정됐다는 이유로46편 전체가 초록만 읽은 조사였다고 결론 낼 근거도 없다.

## 현재 계획에 빠진 조건부 후속 다섯 개

이 목록은 즉시 서버에 다 넣으라는 제안이 아니다. 현재 준비된 M, I/C, F/FM 비교를 유지하면서, 결과가 나왔을 때 다음 검증 관문을 명확히 고르기 위한 백로그다. 논문의 다른 GPU 가속률을 예상 ms로 환산하지 않는다.

### 1. 빠른 기존 R의 CRT 작업 배정

현재 계획의 C는 느린8분할 S의 CRT를 바꾸는 후보다. 빠른 R의 실제 마스크에 대해서는 별도 비용 검토가 필요하다. R의 GEMM A 읽기160개는 ‘여덟 warp 모두 GEMM, warp당 최대4타일·40MMA’ 조건에서 이미 하한이다. 동일 조건의 단순 타일 순열을 반복하지 않는다.

동료의 새 P7은 일곱 warp에4타일씩 몰아 LDS144·MMA256을 보존한다. 896개 출력 word의 소유권 검산은 통과했으나, 최대 B fragment는64→80레지스터, 구획쌍 MMA는64→72로 악화한다. **컴파일·spill·상주 자원·불균형 비용부터 확인하며 GPU 가속은 아직 미확인**이다. root가 다른 담당자에게 이 로컬 관문을 위임했다. 옛 kx1a나 현재 표2+올림을 그대로 반복하는 변경도 아니다. 연결 문헌: HyTiS·Hexcute·동일 자릿값 누산·형식과 복원 공동 최적화. 세부는 동료의 `literature_method_to_code_20261123.md`에 있다.

### 2. 30소수와남는2슬롯을쓰는FP32안내값 통합

현재 계획의 공백: 최신계획은8분할교정후다른구조재선정만적고혼합슬롯후속의관문을명시하지않는다. 근거는 별도3안내커널은2.084~5.098ms로탈락했지만기존32슬롯마지막2칸을쓰는대수/스케일조건은별도독립검토됐다.

먼저 확인할 것: 정수/복소lane의같은소유권·FTZ/재결합금지·복소상수·최종v보정·덮어쓰기장벽을포함한전체비용과정확성부터. 별도FFT실패판재접수는하지않는다. 소수하나생략의106~112us진단을모든통합안의엄밀상한이나자동이득으로취급하지않는다. 상태는 **대수검토있음; 실제CUDA/전체CRT미구현**다. 연결 문헌: B08, B09, B13, 후속Klemsa/Percival/Crandall–Fagin 원문감사.

### 3. f2→i1의전체소유권과역변환축 재배치

현재 계획의 공백: I는입력읽기,C는CRT타일,M은A보관이라전체역변환배열계약을바꾸지않는다. 근거는 Peregrine의역변환축역순과Hexcute의producer/consumer동시제약을실제미러주소에적용할여지가아직증명되지않았다.

먼저 확인할 것: 한공유교환부터모든store/load/ldmatrix/stmatrix의전단사와수명·32Bsector/LSU발행량·추가shuffle/주소명령을함께센다. 기존고정warp작업집합의하한을피하려면주인변경을명시한다. conv-owner·i1-dense·4/5평면은실제실패했다. 동일주인에순열만바꾸거나추가평면만늘리는판은반복하지않는다. 상태는 **전체소유권후보미구현**다. 연결 문헌: B05, C05, C06, D02, D04.

### 4. 현재Shoup codelet과고정상수INT8/FP16 국소leaf 완전비용 대조

현재 계획의 공백: 새국소형식의수학검사뒤실제포장·변환·복원비용을비교하는구체관문이최신계획에없다. 근거는 길이16국소정확성은검사됐지만INT8고정상수논리8MMA대FP16 9MMA라단순곱횟수우위는없다. 표크기/소유권/복원차이만추가근거가될수있다.

먼저 확인할 것: 8/9MMA를실제native명령·shuffle·center/pack·최종모듈러복원까지세어기존codelet과동일계약으로비교. 전단계비용우위가없으면GPU접수안함. TensorFHE의밀집전체NTT나16→9약한기준으로속도를예측하지않는다. 상태는 **정수모형만있음; GPU국소판미구현**다. 연결 문헌: B04, B05, B06, B08, B11.

### 5. CPU2분담을살릴경우의포장/NTT/복원/합류 비용분리

현재 계획의 공백: GPU8분할계획에서CPU후속의완료시각관문이빠져있다. 근거는 AMX변환현재판은느리고CPU2는12.332~12.394ms다. CPU1이먼저끝나는상태에서CPU1만더빨라져도전체는줄지않는다.

먼저 확인할 것: 동일실행에서GPU127/GPU126·CPU1/CPU2·합류시각과AMX포장/복원비용을분리. CPU2의전체시간이허용구간에들어갈구체계산이없으면구현반복안함. 23→12스레드/코어고정의실패를단순반복하지않고자원명세/peak AMX수치만으로분담확대하지않는다. 상태는 **측정기반조건부백로그; 등록에는별도규칙적용**다. 연결 문헌: A03, C08, C09, C10, D01.

비대칭4자릿수의 넷째 출력30소수도 별도 미구현 가능성으로 남는다. 다만124→123채널이고 고정 CRT MMA 타일 수가 그대로일 수 있어 위 다섯 개를 제치고 즉시 추가 실험할 근거는 없다. 실제 물리 작업이 줄어드는 배치를 찾는 정적 관문을 먼저 둔다.

## 문헌 이후 최신 결과와 계획의 관계

오후15:35 문헌 보고서 이후 학교식8분할 S를 전체 CUDA로 만들고, GPU 정답과 속도를 실제로 확인했다. S는 정확했지만16.769058ms로 느렸다. 20:53 단계 진단의 직렬 차이는 conv+4350~4387µs, f2+2004~2056µs, CRT+17~81µs다. 직렬 진단이 겹침·캐시를 바꾸므로 세 차이를 운영 손해의 정확한 합으로 사용하지 않는다.

이 근거로21:22 계획은 R/S/M, S/I/C/IC, S/M/F/FM의 중복 대조를 순서대로 둔다. Q는 로컬 후속이며 현재 접수하지 않았다. 이 순서는 문헌 제목만으로 정한 것이 아니라 **문헌과 자체 수학 검토 → 완전 구현 → 실제 퇴보 측정 → 병목 진단 → 단독·조합 비교**에 근거한다. 다만 다른 유망 경로를 실행 조건까지 정리한 전역 백로그는 충분하지 않았고, 위 다섯 개가 그 공백을 구체화한다.

## 감사 스냅샷 이후의 새 결과

21:43에 `bench-eight-stash / 1baf854` 결과가 도착했다. 극단6종·독립정답3판·전체출력5쌍과 일반 두 시드가 모두 정답이다. 저장 변경 M은 S보다316~395µs 빨라 중복 흔들림57µs를 넘었지만, R보다는5.200~5.309ms 느리다. 일반 M 중앙값은16.4047035ms다. **문헌 원리의 한 구체적 적용이 손해 일부를 실제로 회복했으나, 빠른 기준을 이긴 것은 아니다.** 위21:37 표의 M 대기 상태는 이 결과로 보완해 읽는다. 세부 결과·큐·전체 계획 갱신은 root가 담당한다.

## 카탈로그46편의 항목별 증거 색인

PDF/본문은 ‘확보 형식’이다. 전부 검토 절·적용 메모가 따로 연결되며, 전체 페이지 정독을 뜻하지 않는다. 원문 경로·해시와 보고서 메모 위치는 JSON에서 같은 ID로 찾는다.

|ID|문헌|확보 형식|방법 매핑|
|---|---|---|---|
|A01|Faster arithmetic for number-theoretic transforms|유효 PDF|M01|
|A02|Compact and Simple RLWE Based Key Encapsulation Mechanism|유효 PDF|M03|
|A03|Intel HEXL: Accelerating Homomorphic Encryption with Intel AVX512-IFMA52|보존 본문 텍스트|M01, M11|
|A04|Accelerating Polynomial Multiplication for Homomorphic Encryption on GPUs|유효 PDF|M01, M04|
|A05|Improved Plantard Arithmetic for Lattice-based Cryptography|유효 PDF|M02|
|A06|Towards Faster Fully Homomorphic Encryption Implementation with Integer and Floating-point Computing Power of GPUs|유효 PDF|M01|
|A07|Accelerating Finite Field Arithmetic for Homomorphic Encryption on GPUs|유효 PDF|M02|
|A08|NTTSuite: Number Theoretic Transform Benchmarks for Accelerating Encrypted Computation|보존 본문 텍스트|M07|
|A09|Code Generation for Cryptographic Kernels using Multi-word Modular Arithmetic on GPU|유효 PDF|M13|
|A10|Parallel Optimization of NTT for Kyber Key Encapsulation Mechanism Using GPU-Accelerated Plantard Arithmetic|유효 PDF|M02|
|A11|cuTraNTT: GPU-based transposed number theoretic transform with low latency homomorphic encryption for IoT applications|유효 PDF|M03|
|A12|GPU-oriented implementation and optimization of Karatsuba–NTT polynomial multiplication|유효 PDF|M03|
|A13|FoldNTT: A Multiplier- and Twiddle-Lean NTT Core with Formally Verified Arithmetic for Proth Primes|보존 본문 텍스트|M02|
|A14|Maverick: Rethinking TFHE Bootstrapping on GPUs via Algorithm-Hardware Co-Design|유효 PDF|M03|
|B01|TensorFHE: Achieving Practical Computation on Encrypted Data Using GPGPU|유효 PDF|M04|
|B02|WarpDrive: GPU-Based Fully Homomorphic Encryption Acceleration Leveraging Tensor and CUDA Cores|유효 PDF|M01, M04|
|B03|HyperDrive: Hierarchical Exploitation of Memory Efficiency for GPU-Based FHE Acceleration|유효 PDF|M04|
|B04|Leveraging ASIC AI Chips for Homomorphic Encryption|유효 PDF|M05|
|B05|Improved Implementation of Number Theoretic Transform on NVIDIA GPU with Tensor Cores|보존 본문 텍스트|M05, M07|
|B06|DGEMM on Integer Matrix Multiplication Unit|유효 PDF|M06|
|B07|Performance Enhancement of the Ozaki Scheme on Integer Matrix Multiplication Unit|유효 PDF|M06|
|B08|Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique|유효 PDF|M06, M12|
|B09|High-Performance and Power-Efficient Emulation of Matrix Multiplication using INT8 Matrix Engines|유효 PDF|M06, M12|
|B10|DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores: A Base-13 E2M1 Limb Representation|보존 본문 텍스트|M06|
|B11|Accurate Models of NVIDIA Tensor Cores|보존 본문 텍스트|M06|
|B12|EmuGEMM: Fused Tensor Core Kernels for Precision Emulation in Matrix Multiplication|보존 본문 텍스트|M04|
|B13|FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have|보존 본문 텍스트|M06, M12|
|B14|Parallel Integer Polynomial Multiplication|보존 본문 텍스트|M03, M12|
|B15|TensorFHE+: Fully Homomorphic Encryption Acceleration Based on Linear Algebra|유효 PDF|M02|
|C01|A Framework for Fine-Grained Synchronization of Dependent GPU Kernels|보존 본문 텍스트|M10|
|C02|Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU|보존 본문 텍스트|M08|
|C03|HyTiS: Hybrid Tile Scheduling for GPU GEMM with Enhanced Wave Utilization and Cache Locality|보존 본문 텍스트|M08|
|C04|CuAsmRL: Optimizing GPU SASS Schedules via Deep Reinforcement Learning|유효 PDF|M09|
|C05|Hexcute: A Compiler Framework for Automating Layout Synthesis in GPU Programs|유효 PDF|M07|
|C06|Tawa: Automatic Warp Specialization for Modern GPUs with Asynchronous References|유효 PDF|M07, M10|
|C07|Instruction Scheduling for the GPU on the GPU|유효 PDF|M09|
|C08|Implementing number theoretic transforms|유효 PDF|M01, M11|
|C09|Multi-limb integer matrix multiplication using AMX and AVX512-IFMA instructions|유효 PDF|M11|
|C10|Transparent CPU-GPU Collaboration for Data-Parallel Kernels on Heterogeneous Systems|유효 PDF|M11|
|D01|HEMX: Matrix-Engine-Aware NTT and Basis Conversion for RNS-Based FHE on CPUs|유효 PDF|M11|
|D02|Peregrine: Accelerating TFHE Bootstrapping on GPUs via Multi-Level External Product Co-Design|유효 PDF|M04, M07|
|D03|MNEMOS: A GPU-Based TFHE Acceleration Framework with Memory Access Optimization|유효 PDF|M04, M07|
|D04|Accelerating Number Theoretic Transform with Multi-GPU Systems for Efficient Zero Knowledge Proof|유효 PDF|M05, M07|
|D05|Accelerating Pollard Rho with GPU Field Arithmetic on NVIDIA Blackwell|유효 PDF|M09, M14|
|D06|TensorNTT: Architecture-Aware Optimizations for Number-Theoretic Transform on Tensor Core Unit|유효 PDF|M07, M14|
|D07|Parallel Accelerating Number Theoretic Transform for Bootstrapping on a Graphics Processing Unit|유효 PDF|M02, M14|

감사 산출물은 이 문서와 `data/literature_coverage_audit_20261123.json` 두 개다. 기존 카탈로그·experiment_log·HANDOFF·큐는 수정하지 않았다. 추가 브라우저 검색, GPU 구현, 서버 접수, 순위표 등록도 수행하지 않았다.
