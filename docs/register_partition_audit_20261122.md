# GPU 구획별 레지스터와 동시 상주 가설 재검토

2026-11-22 20:54.48레지스터 역변환과 conv의 전체 자원 합만으로 함께 상주할 여지를 주장한 이전 설명을 철회한다. 아직 실제 혼합 상주를 측정하지 않았다.

## 공식 코드로 확인한 것

설치된 CUDA12.8.1의 `cuda_occupancy.h`를 CPU 프로그램에서 직접 실행했다. compute capability12, SM 레지스터65,536개·warp32스레드를 입력했다. 공식 배포는 [CUDA12.8.57 cudart 헤더 패키지](https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.57-archive.tar.xz)다. 관련 함수는 `cudaOccRegAllocationGranularity`, `cudaOccSubPartitionsPerMultiprocessor`, `cudaOccMaxBlocksPerSMRegsLimit`다.

할당은 warp당 레지스터를256개 단위로 올림하고, SM 내부 네 구획의 한도를 적용한다. 실제 블록 할당은 `warp수 × warp당 할당`이다. CTA 시작 한도 검사에서는 warp수를4의 배수로 올리지만 이것을 실제 예약량으로 부를 수 없다.

| 커널 | 스레드 | 레지스터/스레드 | 실제 블록 할당 | 레지스터만 적용한 단독 블록 상한 |
|---|---:|---:|---:|---:|
| conv |576|96|55,296|1|
| 새 i1 |128|48|6,144|10|
| 가정 i1 |128|40|5,120|12|
| 가정 i1 |128|32|4,096|16|

마지막 열은 다른 제한을 적용하지 않은 값이다.32레지스터 i1도48 warp/SM의 스레드 제한을 적용하면12블록/SM이 상한이다. conv의 CTA 시작 검사값은61,440이며 실제 할당55,296과 다르다. 공유 메모리는 공식128 B 올림으로 conv99,456+i1예약1,024=100,480 B다.

## 혼합 배정 모형과 한계

conv18 warp를5/5/4/4, i1의4 warp를1/1/1/1로 놓으면 다음이 된다. 구획마다 한도는16,384다. 시작 구획을 회전한16가지도 검사했다.

| i1 레지스터 | 두 커널의 SM 전체 합 | 가장 빡빡한 구획 | 모형의 한도 통과 |
|---|---:|---:|---|
|48|61,440|16,896|실패|
|40|60,416|16,640|실패|
|32|59,392|16,384|통과|

이 균등 배정은 혼합 CTA 스케줄에 대한 CUDA의 보장 계약이 아니다. [Programming Guide의 compute capability12 설명](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#compute-capability-12-0)과 단일 커널 점유율 계산만으로 실제 두 커널의 상주를 증명하지 않는다.따라서48개 판의 상주 추정은 철회하고32개 판도 실제 `%smid`·시간 구간 검증 전에는 가속 근거로 쓰지 않는다.

[PTX8.7의 setmaxnreg 설명·Target ISA Notes](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg)는 sm_120a 지원과 CTA 내부 레지스터 풀을 명시한다. 같은 CTA의 warp 사이 재분배와 다른 CTA의 상주 허용은 다르다. 따라서 conv의 loader가 레지스터를 내놓으면 별도 i1 CTA가 들어올 것이라고 가정하지 않는다.

재현: Docker 이미지에서 `--entrypoint cat`으로 `/usr/local/cuda/include/cuda_occupancy.h`를 꺼낸 뒤 `python3 work/tests/register_partitions.py <헤더 경로>`를 실행한다. 원자료 `data/register_partitions_20261122.json`에는 헤더 SHA·실행 결과·가정·GPU 미검증 표시를 저장했다. 별도 검색의 답은 `data/register_partition_research_20261122.json`이다.

## 다음 조치

warp4 edge는 정답과 독립 역변환 비용을 확인할 가치가 있어 유지한다.32레지스터 후보는 상수 읽는 시점·다음 열 prefetch·열 묶음의 크기를 바꿔 컴파일 비용부터 검사한다. 강제로32개에 맞춰 spill이 생긴 판은 서버에 보내지 않는다. 이 단계의 자원 개선을 실제 배치 가속으로 보고하지 않는다.
