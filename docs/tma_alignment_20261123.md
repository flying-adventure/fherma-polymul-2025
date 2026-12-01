# TMA 정렬 실패와 수정판 기록의 정정

2026-11-23. 기존 표의 “TMA는 illegal instruction 때문에 정상 속도를 측정하지 못했다”는 설명을 갱신한다. **우리의 옛 실행은 명령 오류로 실패했지만, 원저자는 정렬을 고친 판을 실행했고 13.147 ms였다고 기록했다.** 이 수치는 원저자의 보고이며 우리가 실행 원자료와 정답을 재검증한 값은 아니다.

## 새로 확인한 기록

읽기 전용으로 가져온 `origin/master`의 `02e022f0e216577297f6a38516f3ef7122236304`, `docs/ideas.md` R55 절이다. 80 B 정렬 창과 세 슬롯의 순환 버퍼로 바꾼 `919f1195`가 공식 13.147 ms였다고 한다. 해당 수정 커밋은 로컬에 없고 저장소 커밋 조회도 404였다. 참조된 `work/tmp/r55_tma.md`도 현재 트리에 없다. 따라서 수정 코드의 배치, 정답 결과, 다른 조건은 확인 범위 밖이다.

원저자 기록은 초기 warm-up `fherma_run`이 case 0 전에 호출되므로 계산 중 오류가 init/h2d 실패처럼 표시될 수 있다고도 설명한다. 이는 해당 러너에 대한 원저자의 관측이며 API 단계 이름만으로 원인을 확정하지 않는다.

## 옛 소스와 공식 문서의 대조

옛 `friend-cvx / e1d9691e506c46c8d6765024040933d08c1a2396`의 UINT32 입력은 다음 주소에서 시작한다.

`base + 4*x + 56320*y + 14417920*z`, `x = 55*i0 + cv_bb(d)/4`.

CUDA 12.8.1 PTX는 tensor bounding box 시작 주소에 16 B 정렬을 요구한다. base와 두 stride가 16 B 배수이므로 여기서는 `x % 4 == 0`이어야 한다. `i0=0..255`, 자릿수 네 개의 1,024개 조합 중 **768개가 어긴다**. 이 계산은 공식 조건 위반을 확인하며, 문서가 반드시 특정 illegal-instruction 오류 코드를 보장한다는 뜻은 아니다. [NVIDIA PTX: tensor bounding box](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#tensor-tiled-mode-bounding-box).

- 기존 16 UINT32 = 64 B 폭과 64 B swizzle 조합 자체는 폭 조건에 맞는다. 20 UINT32 = 80 B로 넓히면 64 B swizzle은 사용할 수 없고 일반 128 B swizzle 또는 NONE 등 별도 배치가 필요하다. 폭이 swizzle 크기와 반드시 같아야 하는 것은 아니다. [NVIDIA Driver API: cuTensorMapEncodeTiled](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7).
- global→shared에서 음수 좌표와 범위 밖 0 채움은 문서에 있지만, 음수 좌표도 정렬 조건을 만족해야 한다. 예를 들어 x=-4는 맞고 x=-1은 맞지 않는다. [NVIDIA Programming Guide: multidimensional TMA](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#using-tma-to-transfer-multi-dimensional-arrays).
- 사용한 일반 UINT32 tensor-copy 형식과 `fence.mbarrier_init.release.cluster`는 sm90 이상에 문서화되어 있다. SM120a에서 TMA 전체가 지원되지 않는다는 판정은 잘못이다. `shared::cta`/`shared::cluster`는 목적지 범위를 바꾸며 global box 정렬을 면제하지 않는다. [PTX tensor-copy instruction](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor), [PTX restrictions](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-tensor-copy-restrictions), [PTX fences](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence).

## 이번 판정

단순히 정렬만 고친 TMA를 새 실험으로 다시 접수할 근거는 줄었다. 이미 시험한 80 B·세 슬롯 구현과 다른 비용 구조를 제시할 때 다시 검토한다. **모든 TMA 배치의 실패로 확대하지 않는다.** h2d/d2h에서 입력을 재배열하는 방식은 규칙상 사용하지 않으며, 추가 정렬·재배열은 run의 비용에 포함해야 한다.

같은 upstream R56의 CPU busy-thread 효과는 무작위 순서에서 사라졌다고 기록됐다. 그 기록의 pod 녹아웃 시간은 우리 최신 GPU 표2의 실제 개선량이나 전체 알고리즘의 하한이 아니다. CPU 변환+정방향 NTT 융합도 우리 `cpu-bench-a/a5/ab`에서 이미 시험했으므로 오래된 HANDOFF의 “다음 시도”를 미실험 항목으로 읽지 않는다.

원자료 `data/tma_upstream_20261123.json`. 공식 문서는 Aside 조사 결과와 대조했다. 새 GPU 접수와 순위표 등록은 하지 않았다.
