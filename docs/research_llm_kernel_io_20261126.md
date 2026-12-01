# FlashInfer·SGLang의 메모리 처리 기법 적용 조사

2026-11-26. 사용자 요청에 따라 공식 소스 여섯 개를 확인하고, 입력 변환과 결과 복원에 각각 한 후보를 구현했다. 라이브러리를 의존성으로 추가하거나 부동소수점 연산으로 대체하지 않았다. 기준은 GPU 단독 `kq2s / 86bee6c`다. 현재 등록된 CPU1+GPU127 기록의 소스와 점수는 별도다.

## 고른 하위 코드와 적용 판단

소스는 SGLang `7295050f4bced8e60f3e155fef117e76ff958a2d`, FlashInfer `74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e`에 고정했다. 여섯 파일 모두 처음 검토한 내용과 해당 커밋의 Git blob SHA가 같음을 재확인했다. [원문 목록·해시](data/llm_io_sources_20261126.json).

| 코드 | 실제 기능 | 우리 입력·출력에 적용한 판단 |
|---|---|---|
| SGLang `AlignedVector` | 정렬한 저장 타입을 통한 벡터 load/store | CUDA12.8.1에서는 최대16B다. 기존16B 복사를 대체해도 데이터가 줄지 않는다. |
| SGLang `tile::Memory` | `tid + offset * tsize`로 협동 접근·범위 검사 | 자동 전치나 비동기 복사 기능은 없다. 범위 검사를 입력의 불필요한 word 제거에 응용했다. |
| SGLang `utils` | 벡터 폭, 주소 공간 힌트 등 | 32B 벡터 조건이 Blackwell 이상 **및 CUDA12.9 이상**이다. 현재12.8.1에서 활성화할 수 없다. `assume_global` 설명의 nvcc13.x 문제는 현재 명시적 PTX global 접근과 다르다. |
| FlashInfer `cp_async` | 16B 비동기 복사, 조건부 읽기·0 채움 | CRT는 이미16B `cp.async`를 쓴다. `load<256>`은16B 두 번이며, `.L2::128B`는128B 복사 명령이 아니다. 조건부 읽기의 발상만 기존 입력 loader에 적용했다. |
| FlashInfer `permuted_smem` | 16B 단위 열 인덱스를 행별 XOR로 재배치 | 입력 변환은 이미 비슷한 XOR 배치다. CRT8의 다른 접근 모양에 맞춘 자체 주소식을 새로 시험한다. |
| FlashInfer `frag_layout_swizzle` | shuffle·byte permutation을 이용한 fragment 재배치 | 현재 U8 정수 MMA의 소유권을 바꾸지 않고 즉시 제거할 중간 복사를 찾지 못했다. FP8 경로로 바꾸는 것은 정확 정수 연산의 대체가 아니다. |

공식 원문: [SGLang vec](https://github.com/sgl-project/sglang/blob/7295050f4bced8e60f3e155fef117e76ff958a2d/python/sglang/kernels/jit/include/sgl_kernel/vec.cuh), [tile](https://github.com/sgl-project/sglang/blob/7295050f4bced8e60f3e155fef117e76ff958a2d/python/sglang/kernels/jit/include/sgl_kernel/tile.cuh), [utils](https://github.com/sgl-project/sglang/blob/7295050f4bced8e60f3e155fef117e76ff958a2d/python/sglang/kernels/jit/include/sgl_kernel/utils.cuh), [FlashInfer cp_async](https://github.com/flashinfer-ai/flashinfer/blob/74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e/include/flashinfer/cp_async.cuh), [permuted_smem](https://github.com/flashinfer-ai/flashinfer/blob/74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e/include/flashinfer/permuted_smem.cuh), [frag_layout_swizzle](https://github.com/flashinfer-ai/flashinfer/blob/74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e/include/flashinfer/frag_layout_swizzle.cuh).

## 입력: 가중치가 0인 꼬리 word를 읽지 않기

후보 `candidate-llm-input-mask / 151d32e63a83afa706153b2bf82b1583ab1ad1f1`. `FHERMA_CV_MASK=0`으로 원래 코드를 복원할 수 있다.

기존 loader는 네 자릿수마다64B 창을 읽는다. 실제 변환 상수는 창 바깥 바이트에0을 곱한다. 이 상수 생성 규칙을 확인하고, 일부만 유효한 word는 남긴 채 완전히 불필요한 끝 word만0으로 채웠다. 계속 쓰이는 `stmatrix`, 공유 메모리 배치, 변환 수학과 출력 주소는 같다. 전용 loader와 첫 묶음을 읽는 계산 warp 양쪽에 적용했다.

| 자릿수 | 유효 바이트 구간 | 기존 읽기 | 변경 읽기 |
|---|---|---:|---:|
| 0 | 0~54 | 16word | 14word |
| 1 | 55~109 | 16word | 15word |
| 2 | 110~163 | 16word | 14word |
| 3 | 164~219 | 16word | 14word |

각 창을 한 번 읽는 기준으로 lane들의 읽기 합은256→228B, **10.9375% 감소**한다. 그러나 두 자릿수를 같은 warp가 읽고 주소가 겹치므로 이를 그대로 DRAM 절감률로 해석하면 안 된다. 실제 source 주소식의 i0=0..255·digit-pair2개·32lane을 조사하면512개 warp 요청의 고유32B sector 합은 **2,336→2,240, 4.1096% 감소**다. 이는 주소 집합이며 캐시 미스·DRAM 전송량·하드웨어 wavefront를 측정한 수치가 아니다.

유효220B가 모두 보존되고, 제외28B에 대응하는 변환 가중치가 모두0임을 실제 `cv_bb`·`cv_load_words`로 확인했다. ASan/UBSan 주소 검사를 통과했다. native SM120a에서 매크로 해제판의5개 계산 커널은 기준과 완전히 같고, 변경판은 k_conv만 달라진다. 입력 load48곳 모두 조건부 명령으로 바뀐 것도 확인했다. k_conv 정적 명령은1,568→1,592(NOP 포함), 레지스터96·stack/spill0이다. 추가 버퍼와 커널은 없다. [검사 결과](data/llm_input_preparation_20261126.json).

## 결과 복원: CRT8 공유 메모리 XOR 배치

후보 `candidate-llm-c8-swizzle / 17eca804384b42cc07e6d99f24b87473efbf899c`. `FHERMA_C8_SWIZZLE=0`으로 원래 코드를 복원한다.

주소식을 `row*16 + (col ^ ((row & 2)<<2))`로 바꿨다. 16B 복사의 네 word와64비트 읽기의 두 word는 정렬을 유지한다. loader, 몫 보정 읽기·쓰기, GEMM 읽기를 함께 바꿨고4행·8행 오프셋에서도 대응이 보존된다. 1,984개 loader word·64개 보정 word·4,032개 소비자 주소를 검사했다.

이는 **전역 메모리 바이트 절감안이 아니다**. 공유 메모리 bank 접근을 바꾸는 후보이며 전역 읽기·쓰기량, shared 크기, 커널 수는 그대로다. 32lane 전체 bank 주소 중복은2→2, 앞16lane의 주소 중복은2→1이다. 앞16lane 모형만으로 실제 bank conflict나 wavefront 감소를 주장하지 않는다.

매크로 해제판5커널의 native 기계어는 기준과 같다. 변경판에서는 k_crt8만 다르고, 다른4커널은 같다. CRT8 레지스터124·stack/spill0. 정적 명령은3,456→3,624(NOP 제외3,236→3,409)로 증가해 주소 계산 비용이 있다. [검사 결과](data/llm_io_preparation_20261126.json).

## 넓은 복사와 입력 재포장에 대한 범위

계수 하나가55word=220B여서 계수 시작의16B 정렬 위치가0/12/8/4로 바뀐다. 56word 패딩이나 중간 전치 배열은 `fherma_run` 안에서 새 읽기·쓰기를 추가해야 한다. 기존 최종 출력은55word를 warp가 연속 저장하고 있어 벡터 명령으로 바꾸는 것만으로 고유 주소 바이트가 줄지 않는다. 이번에는 별도 재포장 커널을 추가하지 않았다.

기존 조사에서도 CUDA12.8.1의256비트 global 문법은 컴파일 실패했고,128비트 두 명령 대조는 통과했다. 이는 하드웨어 전체의 불가능을 뜻하지 않는다. [기존 도구체인 탐침](memory_layout_20261123.md). TMA는 다른 실험의 정렬 문제와 수정 기록이 있어 동일한 실패를 반복하지 않았다. [TMA 검토](tma_alignment_20261123.md).

## 실제 GPU 비교의 조건

각 후보를 기준 R·매크로 해제 C·변경 S의 세 판으로 비교한다. 판마다 독립 상태를 두 개씩 만들어 r/c/s/r2/c2/s2의6개를 같은 실행에서48회 잰다. 앞·뒤 진행24회씩, 모든 상태가 모든 측정 위치에8번씩 들어간다. 같은 기계어의 R/C 네 상태로 배치·메모리 위치 차이도 확인한다. 후보가 중복 측정 편차를 넘어 이길 때만 후속 단독 채점을 고려한다.

일반 대회 입력 외에 극단 입력6종, 독립 정답4종×제품4개×후보3개,6상태 전체 출력5쌍 검사를 넣었다. 진단 note를 보내는 한 케이스의 의도된 예외 때문에 결과가2/3으로 보일 수 있으며, 그 수치만으로 정답 실패라 판단하지 않는다. 오류0인 진단과 나머지 일반 케이스의 정답 해시를 함께 확인해야 한다.

최종 링크의15개 계산 커널을 독립 컴파일 기계어와 대조한다. 예상 명시적 GPU 할당31.79GiB에1GiB 여유 검사를 추가했고, 초기화·정답·측정 전체180초 제한이다. 부분 완료 시간은 성공 결과로 내보내지 않는다. 비교 대상은 GPU128곱이며, 등록한 CPU1+GPU127의10.8910665ms와 직접 차감하지 않는다.

## GPU 결과

### CRT8 배치: 정답 통과, 작은 단축 관찰·채택 보류

비교판 `bench-llm-c8-swizzle / 661a665ff48911eecc3784ef413b5c05d3ff0479`, run `6b082378b63eb7cba0046469`. 21:22:56 KST 종료. 극단 입력·독립 정답·전체 출력 차이가 모두0이며 일반 시드1·2의 출력 SHA도 기준과 같다. 표시2/3의 시드0은 진단 note를 보내는 의도된 예외다.

| 같은 실행48회, 단위µs | 상태1 | 상태2 |
|---|---:|---:|
| 기준 R | 11,190 | 11,196 |
| 같은 기계어 C | 11,200 | 11,213 |
| XOR 배치 S | 11,177 | 11,167 |

후보−R/C 전체 조합은 **−46~−13µs**다. 판별 기준인 중복 쌍 최대 편차 eta는13µs이고, 같은 기계어 R/C 네 상태의 전체 폭은23µs다. 가장 보수적인 차이13µs가 eta보다 크지 않아 **확실한 개선 관문은 통과하지 못했다**. 현재 후보는 보류하며 기본 코드에 합치지 않는다. 기법 전체가 무효라는 뜻은 아니다. 범위는 중복 중앙값 조합이며 신뢰구간이 아니다. 48개 중25번째 값을 쓰는 상위 중앙값을 정수µs로 반올림한 note다.

일반 두 케이스의 중앙값은11.1264895ms다. 그 값과 과거 등록 기록을 빼서 개선량을 계산하지 않는다. [원자료·판정](data/llm_io_results_20261126.json), [비교판 검증](data/llm_io_bench_20261126.json).

### 입력 마스크: 읽기 감소·정답 통과·시간 단축 관찰

비교판 `bench-llm-input-mask / 71f2442906c68dffaa67d0f0c52e4679c9063b3a`, run `6b0831a6b63eb7cba00582d9`.22:23:26 KST 종료. 극단 입력·독립 정답·전체 출력 차이가 모두0이고, 일반 시드1·2 출력 SHA도 기준과 같다.2/3 표시의 시드0은 진단 note를 위한 의도된 예외다. [비교판 검증](data/llm_input_bench_20261126.json).

| 같은 실행48회, 단위µs | 상태1 | 상태2 |
|---|---:|---:|
| 기준 R | 11,208 | 11,211 |
| 같은 기계어 C | 11,221 | 11,232 |
| 입력 마스크 S | 11,201 | 11,178 |

후보−R/C는 **−54~−7µs**다. 후보 두 상태 모두 기준보다 빠르게 측정됐다. 중복 쌍 최대 편차 eta23µs, 동일 기계어 R/C 전체 폭24µs보다 가장 작은 차이7µs가 작아, 이 한 번만으로 코드 효과의 크기를 확정하지는 않는다. 일반 두 케이스 중앙값은11.1282055ms다.

사용자가 단축됐는데 보류하는 이유를 물었다. **단축 관찰 자체는 긍정적인 결과이고, 버리는 후보가 아니다.** 같은 조건에서 기존판과 후보를 다시 비교해 단축이 반복되는지 확인한다. 사용자가 추가로 요청한 회전 상수14개를 공유 메모리에서 묶어 읽는 후보도 별도로 검토한다. 기존 두 후보의 측정값을 실패나 무효로 취급하지 않는다.

### 입력 반복 비교 접수

`bench-llm-input-repeat / 252419e693b22e7b6d34ee94fa977f0b9e196cce`를3시드로 접수했다. 계산 코드와48라운드 측정 순서는 원래와 같고, 상태 초기화·메모리 할당 순서만 반대로 했다. 같은 코드도 버퍼 주소에 따라 달라졌던 관찰을 함께 확인하기 위해서다. 원래15개 계산 커널과 동일한 기계어를 확인했다. [비교판 검증](data/llm_input_repeat_bench_20261126.json), [접수 상태](data/llm_io_followup_queue_20261126.json).

추가 요청한 회전 상수 shared 방식은 [별도 조사](research_kq_shared_20261126.md)에 구현과 비용을 기록했다.

### 입력 반복 결과: 작은 평균 단축은 남지만 기준에 따라 방향이 바뀐다

run `6b084469b63eb7cba007bc93`가23:43:30 KST에 종료됐다. 여섯 극단 입력·독립 정답·전체 출력 비교·일반 두 시드 정답 해시가 모두 통과했다.

| 같은 실행48회, 단위µs | 상태1 | 상태2 |
|---|---:|---:|
| 기준 R | 11,201 | 11,218 |
| 같은 기계어 C | 11,244 | 11,232 |
| 입력 마스크 S | 11,216 | 11,213 |

후보−R/C 범위는 **−31~+15µs**다. 중복 편차 eta17µs, 같은 기계어 네 상태의 전체 폭43µs다. S두상태 평균과R/C네상태 평균의 차이는−9.25µs로 여전히 후보 쪽이 낮다. 그러나 R두상태 평균만 사용하면 후보가5µs 높고, 두 후보 상태 모두 가장 빠른 기준 상태보다12~15µs 느리다. 첫 실행에서는 모든 비교가−54~−7µs였고, 이 방향은 이번에는 유지되지 않았다.

**요청된 재측정은 완료했다. 읽기량 감소와 정답은 확인됐지만 전체 시간 개선은 아직 뚜렷하게 분리되지 않는다.** 작은 이득이 전혀 없다는 증명은 아니다. 첫 측정의 단축을 무효로 지우지도 않는다. 같은 코드를 더 재는 일을 자동으로 늘리지 않고, 이 판과 결과를 보존한다. 할당 순서와 실행 시점이 함께 달라졌으므로 시간 차이의 원인을 메모리 주소 하나로 확정하지 않는다.

## 재현

두 후보와 비교판은 `mine`의 개별 브랜치에 보존한다. macOS에서는 Docker CUDA12.8.1과clang++로 빌드·주소 검사까지만 가능하고, 실제 속도·전체 정답은 공식 GPU 서버에서 확인한다. 전체 링크에는 기존 로컬 이미지 `fherma-cuda-cmake:12.8.1`(CUDA12.8.1 devel에 CMake 추가)을 사용한다.

```sh
python3 -B work/llm_io_20261126/prepare.py
python3 -B work/llm_io_20261126/audit.py
python3 -B work/llm_io_20261126/make_bench.py plan
python3 -B work/llm_io_20261126/make_bench.py generate
python3 -B work/llm_io_20261126/make_bench.py build
python3 -B work/llm_io_20261126/make_bench.py verify

python3 -B work/llm_io_20261126/prepare_input.py
python3 -B work/llm_io_20261126/audit_input.py
python3 -B work/llm_io_20261126/make_bench_input.py plan
python3 -B work/llm_io_20261126/make_bench_input.py generate
python3 -B work/llm_io_20261126/make_bench_input.py build
python3 -B work/llm_io_20261126/make_bench_input.py verify
```
