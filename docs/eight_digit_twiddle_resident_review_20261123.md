# T0 공유 상주판의 독립 주소·수명 검토

2026-11-23. **IC와 QIC 양쪽에 적용한 T0 변경은 로컬 주소·동기화·기계어 경계 검토를 통과했다. GPU 정답·실제 launch·속도는 아직 미검증이다.** 새 2KiB 공유 영역의 값을 초기화하기 전에 읽거나, 기존 입력·전치 작업이 덮어쓰는 경우는 고정 소스에서 찾지 못했다.

| 부모 | 검토한 CUDA SHA256 |
|---|---|
| 실측 IC `ef054de48f019788aaa99529eca9e27696bf7a9f` → T0 상주판 | `dbd5856868a6fee6c5e901f33429863008a4d119e40b1c39d07cdcae90156556` |
| QIC `62a2e68b…714ef` → QICT | `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64` |

변경은 [`twiddle_resident.py`](../work/eight_digit/twiddle_resident.py)의 같은 transform을 각 부모에 적용한 결과와 byte 일치한다. 독립 재현은 [`review_twiddle_resident.py`](../work/eight_digit/review_twiddle_resident.py), 원자료와 파일 해시는 [검토 JSON](data/eight_digit_twiddle_resident_review_20261123.json)에 있다. 구현자·공용 문서·큐는 수정하지 않았다.

## 값과 주소

처음 128개 thread가 각자 하나씩 `uint4`를 복사하므로 표 전체 128항·2,048B의 작성자가 유일하다. 원래 T0 global base인 `reinterpret_cast<uint4*>(twc)+KPM*CV_TWS/2+CV_T4Q`에서 그대로 가져온다. job별 읽기는 이 base만 제거한 상대 주소다.

- stage1…3의 `32q+t+4((1<<(stage−1))+pair)`는0…127 안이며 기존 uint4와 같은 네 u32를 읽는다.
- stage0의 `2(32q+t)+1`은0…255 안이며 기존 uint2의 두 u32와 같다.
- 16 compute warp×32 lane에서 uint4 읽기 **3,584건**, stage0 uint2 읽기 **512건**을 임의 표 bit의 식별자로 대조했다. 특정 소수·특정 상수값에 의존하지 않는 주소 동일성 검사다.

IC와 QIC는 각자의 twc를 복사한다. 두 부모의 소수·회전표 값이 같다고 가정하지 않는다. host table 생성과 다른 상수 초기화는 각 부모 그대로이며 host 변경은 conv_smem의 +2,048B뿐이다.

## 공유 메모리 경계와 수명

| 영역 | byte 구간 | 독립 대조 |
|---|---|---|
| 입력 두 buffer | `[0,65536)` | loader 실제16B store를 전수 열거, 정확히65,536B |
| cold fill 입력 | `[0,32768)` | 별도 compute warp store 경로32,768B |
| 전치와 출력 staging | `[65536,98304)` | warp pair별 stmatrix·uint4 store32,768B |
| 새 T0 표 | `[98304,100352)` | 앞의 모든 쓰기와 겹침0 |

새 pointer는16B 정렬이며 uint2 읽기도8B 정렬이다. T0 복사 뒤에 있는 기존 첫 `__syncthreads()`가 **loader/compute 분기와 loader의 return보다 앞**이다. block의 모든576 thread가 그 장벽을 지나고 나서 표를 읽는다. T0는 시작할 때 한 번 쓰고 kernel이 끝날 때까지 읽기 전용이다. 입력 buffer와 전치의 반복 재사용, cold fill, named pair barrier가 이 영역을 건드리지 않는다.

twc는 초기화 뒤 kernel 실행 동안 불변이고, 매 kernel/CTA가 자기 shared 사본을 다시 만든다. 따라서 이전 호출의 shared 값에 의존하지 않는다. warm graph와 일반 graph의 launch 경로도 같은 conv_smem 값을 전달하며 `cudaFuncAttributeMaxDynamicSharedMemorySize` 설정이 그 값을 사용한다. 새 global 결과 쓰기나 PDL 의존관계 변경은 없다.

## 자원과 남은 GPU 관문

두 부모 모두 native conv **96reg, stack0/local0**, 표기 shared1,056B다. dynamic100,352B와 더하면 반올림 전 **101,408B**이며, 기존 CUDA12.8 조사에 기록된128B 할당 모형을 적용하면 **101,504B**, 명시한102,400B 한도 아래 여유는 **896B**다. 반올림 전 값을 실제 예약량이라고 쓰지 않았다. CUDA/장치의 실제 launch 성공과 동시 상주는 새 GPU 실행에서 확인해야 한다.

각 판의 나머지 네 kernel은 **각자의 부모와 raw 기계어가 동일**하다. IC의 f2와 QIC의 f2가 같다는 뜻은 아니다. 회전표 읽기는 job별 global에서 shared로 이동하며 CTA 시작에 global 복사가 추가된다. 읽기 개수 감소를 전체 속도 향상으로 환산하지 않았다. 늘어난 shared 사용량의 영향도 실측에 남는다.

판정은 **`PASS_LOCAL_ADDRESS_LIFETIME_REVIEW_GPU_GATE_REQUIRED`**다. 차단 수정 요청은 없다. 극단 입력·독립 정답·전체 출력 비교와 GPU launch 확인을 포함한 비교판에서 실제 효과를 확인해야 한다. 서버 접수나 순위표 등록은 이 검토에서 하지 않았다.

재현: `python3 -B work/eight_digit/review_twiddle_resident.py`.
