# 배열별 주소 집합과 실제 메모리 요청의 구분

2026-11-23. `bench-f4`의 별도 T 버퍼와 열 배열을 검토하며, 한쪽 읽기의 정렬 개선이 앞쪽 쓰기 비용을 늘리는지 확인했다. 제목의 배열 변경은 원래 데이터를 바꾸는 것이 아니라 메모리에서의 위치와 담당 스레드를 바꾸는 것이다. 실제 속도는 GPU 측정으로 판단한다.

## 실제 주소식으로 센 것

`work/four_plane/access_model.py`는 CUDA 소스의 f2 출력·i1 입력·출력 주소를 추출한 C++를 ASan/UBSan으로 실행한다. 아래 수는 한128비트 명령에 참여한32lane의 **고유32바이트 sector 주소**다. 모든 digit/prime 중 한 평면65,536 word를 전수 조사했다.

|주소식|기존 행 배열|별도 T의 열 배열|
|---|---:|---:|
|f2 저장|16|32|
|i1 읽기|32|16|
|i1 저장|16|16|

이는 각각512유효바이트를 다루는 명령의 주소 집합이다. f2와i1 양쪽을 합하면 고유 sector 주소 수 감소가 상쇄된다. 그러나 쓰기·읽기 비용이 같다는 뜻도 아니고, 실제 cache miss/DRAM 트래픽이 상쇄된다는 뜻도 아니다. 입력/출력 명령별128바이트 line 주소 집합도 다르다. 원자료 `data/four_plane_access_20261123.json`.

NVIDIA Nsight Compute는 warp 명령의 요청 하나가 최대32thread 정보를 전달하며 여러 wavefront로 처리될 수 있다고 설명한다. sector는32바이트이고 wavefront 수와 sector 수는 별개다. 문서가 제시한128비트 접근의 최적치는16 sectors/request지만, 우리처럼 먼 lane끼리 sector의 반쪽을 쓰는 정확한 배정에서 이를 보장하지는 않는다. [공식 수량 정의](https://docs.nvidia.com/nsight-compute/2025.1/ProfilingGuide/index.html#metrics-quantities), [공식 L1/TEX 표](https://docs.nvidia.com/nsight-compute/2025.1/ProfilingGuide/index.html#memory-tables-l1)

따라서 실제 SM120의 병합 단위가 확인되기 전에는 전체 warp의 고유 주소와 가상의8lane별 고유 주소 합을 별도로 기록한다. 후자를 실제 하드웨어 규칙으로 가정하지 않는다. 예를 들어 기존 f2 저장은 전체 warp16,8lane별 합32다. 주소 개수만으로 전송량 절반이나 속도 이득을 주장하지 않는다.

## 별도 버퍼 없는 후속안

기존 미러 행을 연속 읽으려면 i1의 첫 주소만 바꿀 수 없다. 그 주소가 가져온 논리 행에 맞춰 warp 내부 교환·회전인자·최종 쓰기를 함께 바꿨다. `i1_dense_20261123.md`의 후보는 추가 T와 재사용 간선을 없애고8열을32레지스터로 묶는다. 실제 소스 주소 집합에서 입력은 전체 warp와8lane 모형 모두16, 출력은 전체 warp16·8lane 합32다. **실제 요청 수와 GPU 속도는 아직 미검증이다.** 이것은 현재 배열과 결합한 새 구현이며 이전32레지스터 한 열 판의 결과를 그대로 옮길 수 없다.

## 256비트 명령의 도구 버전 경계

현재 CUDA12.8.1/PTX8.7의 벡터 한도는128비트다. 실제 도구에 `ld/st.global.v8.u32`와 `v4.u64`를 넣으면128비트 한도를 넘는다는 오류가 난다. 같은 자료를 두128비트 명령으로 읽고 쓰는 대조는 통과하고 LDG.E.128/STG.E.128이 각각 두 개다. [CUDA12.8.1 PTX 벡터 규칙](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#vectors)

PTX8.8/CUDA12.9 문서는 해당256비트 global 형식과sm_100 이상 지원을 새로 명시하며32바이트 자연 정렬을 요구한다. 이는 현재 컴파일 도구에서 그 문법을 쓸 수 있다는 뜻이 아니다. 또한 현재 도구의 실패를 RTX Blackwell 하드웨어 전체의 불가능으로 확대하지 않는다. [12.9 ld](https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld), [12.9 st](https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st)

`cp.async`/TMA의 메모리 복사와 일반 레지스터 load는 별도 명령이다. 이 조사에서 새GPU실험이나 도구체인 교체를 추가하지 않았다. CUDA12.8.1 native 탐침 `work/probes/vector256.cu`, 결과 `data/vector256_toolchain_20261123.json`. Aside 세션 `3dukaKS2bSxdJ2Dm`의 초기60초 관찰은 timeout이었지만 같은 세션을 재조회해 최종 idle 답변을 받았다. 재시작하지 않았다.
