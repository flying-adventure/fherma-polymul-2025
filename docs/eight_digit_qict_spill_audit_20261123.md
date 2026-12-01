# QICT f2의 32B spill: 기존 빌드 읽기 전용 감사

QICT의 32B stack에 저장되는 것은 **산술 중간값이 아니라 주소**다. B의 d1/d2/d3 평면 포인터 세 개와 L3 전치용 공유 메모리 주소 두 개가 긴 계산 구간을 가로질러 살아 있다. 이 값들의 수명을 줄이는 것은 구체적인 후속 조사 대상이다. 이번에는 기존 CUDA·PTX·native만 읽었으며 새 변형 작성·컴파일·GPU 측정은 하지 않았다.

## 고정한 근거

| 대상 | SHA256 |
|---|---|
| QIC source | `62a2e68b86e74f15dd29cc92804137985bec097452b2b34008ce1b8c273714ef` |
| QICT source | `bdfc41385951ad235bdf8fa992621c8fb47b02cbe75ade783ed877069895af64` |
| 두 판의 동일한 f2 raw 기계어 | `b422205c0b22012b8fd7f27fe75d2f49e802927ecdfe94e84701e9b7f910aa84` |

QIC/QICT의 f2 본문도 같다. 자원은 `REG:128 STACK:32 SHARED:17472 LOCAL:0`이며 동적 shared는 별도로 32,768B다. `LOCAL:0`은 spill이 없다는 뜻이 아니다. 실제 native에는 `STL.64` 네 개와 `LDL.LU.64` 네 개가 있다. compute120 PTX에는 명시적인 local load/store가 없으며 native 레지스터 배정에서 spill이 생겼다.

기존 QICT 실행파일의 cubin을 별도 `/tmp/fherma-qict-spill-audit-20261123`에 추출했다. `nvdisasm -gi`의 CUDA 줄과 `-gp`의 **내장 sm120a PTX** 줄을 함께 대조했다. native의 각 spill 직전 마지막 정의와 reload 뒤 첫 사용을 추적했다. spill 옆에 붙은 `q4_mul` 소스 줄만 보고 산술값으로 추정하지 않았다.

원자료는 [`data/eight_digit_qict_spill_audit_20261123.json`](data/eight_digit_qict_spill_audit_20261123.json)이다. 각 명령·PTX 줄·값의 식·원본 산출물 해시를 포함한다. 원판과 exact-input의 고정 파일은 수정하지 않았다.

## 무엇을 저장하는가

`B0 = byte(resB + P*N + f2o)`, `dsb = gridDim.x * 131072B`다. 실제 f2 launch는 x=32이므로 `dsb=4194304B`이며 각 자릿수 평면의 간격이다. 아래 PC는 QICT f2 내부 native 주소다.

| stack byte | 실제 값 | 생성 PC | 저장 → 다시 읽기 PC | 다시 읽은 뒤 첫 사용 PC |
|---|---|---|---|---|
| 24..31 | B1 = B0 + dsb, `%rd286`, R106:R107 | 0x8a30 | 0x10dc0 → 0x12d00 | 0x1e930, B d1 출력 |
| 16..23 | B2 = B0 + 2dsb, `%rd294`, R104:R105 | 0x8ad0 | 0x10de0 → 0x151d0 | 0x1eb00, B d2 출력 |
| 8..15 | B3 = B0 + 3dsb, `%rd302`, R102:R103 | 0x8b70 | 0x12c70 → 0x15600 | 0x1ebb0, B d3 출력 |
| 0..7 | 32비트 공유 주소 두 개, `%r2545/%r2535`, R60/R61 | 0x29b0 / 0x29a0 | 0x12ca0 → 0x16560 | 0x1b3f0 / 0x1b3b0, inverse 전치 store |

마지막 두 주소는 각각 다음 식이다. 바이트 단위 shared 주소이며 64비트 포인터 한 개로 해석하면 안 된다.

```
R60 = shared32(sx) + 4*(256*w + f2_sw(8*sl+4, r))
R61 = shared32(sx) + 4*(256*w + f2_sw(8*sl,   r))
f2_sw(i,r) = 32*r + (i ^ (r<<2))
```

공유 주소는 처음 A 정방향 L2→L3 읽기(QICT 소스 1095/1096행, 호출 1355행)에 만들어진다. 이후 B 변환에서도 재사용하고, 점별 곱을 거쳐 역방향 L3→L2 쓰기(1241/1242행, 호출 1400행)까지 보관한다. 세 B 주소도 B 입력 읽기(1365행)에서 만들어지고 최종 출력의 같은 주소 식(1404/1405행)에 재사용된다.

## 1GiB와 정확히 대응하는 실행 횟수

소스 1376행의 `u<8` 루프는 완전히 풀려 있다. 네 spill 쌍은 그 **여덟 u 전체에서 각 한 번**이다. u마다 네 쌍을 반복한다고 세면 8배 과장이다. native에는 twiddle 초기화의 앞쪽 조건 분기 외에 이 본문을 반복하는 branch가 없고, 여덟 local 명령은 모두 무조건 실행된다.

| 구분 | 정확한 논리 payload |
|---|---:|
| thread 하나 | 4×8B 쓰기 + 4×8B 읽기 = 64B |
| 곱 하나 | 32 row groups × 16소수 × 256threads × 64B = 8MiB |
| 128곱 | **1,073,741,824B = 1GiB**, 쓰기/읽기 각각 512MiB |
| 그중 세 B 포인터 | 768MiB 왕복 |
| 그중 두 shared 주소 | 256MiB 왕복 |

이 값은 기존 문서의 1GiB 논리 spill 왕복과 정확히 같다. 명시적인 A 보관·재읽기 8GiB와 별개이며, 두 값을 혼동하거나 spill을 포함해 다시 중복 계산하지 않는다. local 메모리의 캐시 적중, 실제 DRAM bytes, stall, 전체 실행시간은 측정하지 않았다.

## 수명을 줄일 수 있는 구체적인 지점

첫 검토 대상은 B1/B2/B3의 **출력 직전 재계산**이다. B0의 R108:R109는 native 0x89a0 이후 끝까지 다른 값으로 덮이지 않는다. 기존 세 포인터는 그 기저에 stride를 더한 값이므로, 산술 결과를 재계산하지 않고 주소만 다시 만들 수 있다. 원래 주소 식은 QICT 소스 1281/1284행의 `dsb/dsbs`, 입력 1365행, 출력 1404/1405행에 있다.

다만 기존 dsb의 R110은 0xa1e0에서 B7 포인터로 덮인다. 따라서 현재 값을 그대로 가져다 쓸 수 없고, launch의 grid와 PS/N 식으로 stride를 다시 얻거나 고정된 x=32 계약을 명시해야 한다. 의미상 세 u64 덧셈과 stride 재구성이 추가되며 실제 native 명령·레지스터 비용은 새 컴파일 전에는 알 수 없다.

두 번째 대상은 공유 주소 둘을 inverse 전치 직전에 다시 만드는 것이다. `tid`에서 w/sl/r를 복구하고 기존 dynamic shared 기저와 동일한 `f2_sw`를 써야 한다. 이 주소의 반 warp·행 swizzle을 생략해서는 안 된다. 단순히 같은 shared 데이터를 다른 곳에 추가 보관하는 안은 새 공간과 장벽 비용을 따져야 하므로 이번 근거에 포함하지 않는다.

**현재 소스도 출력에서 주소 식을 다시 쓴다.** 컴파일러가 같은 식을 합쳐 긴 수명으로 만들었으므로, C++ 선언을 옮기는 것만으로 달라진다는 보장은 없다. 후속 구현을 한다면 필요한 시점에 주소가 만들어지도록 의존성을 제한하고 최종 native에서 실제 수명이 짧아졌는지 확인해야 한다. 그 과정에서 A의 마지막 재읽기 뒤 PDL 신호(1396행), 모든 shared 장벽·warp 교환, B 출력 소유권을 보존해야 한다.

세 포인터와 두 shared 주소의 수명 축소는 현재 여덟 u32 주소 레지스터에 관한 근거다. 새 배정에서 다른 값이 spill될 수 있으므로 **32B를 없앨 수 있다고 확정하거나 새 레지스터 수·속도 이득을 제시하지 않는다.** QICT 측정 결과를 먼저 받고 root가 후속 구현 여부를 정한다.

## 읽기 전용 재현

기존 `/tmp/fherma-eight-qict-20261123/build/solution`을 read-only로 마운트해 `cuobjdump --extract-elf all`로 `solve.sm_120a.cubin`을 추출한다. 같은 CUDA12.8.1 이미지에서 다음 세 disassembly를 읽었다. 소스 빌드 명령은 실행하지 않았다.

```sh
nvdisasm -c -gi solve.sm_120a.cubin
nvdisasm -c -gp solve.sm_120a.cubin
nvdisasm -c -lrm count solve.sm_120a.cubin
```

내장 `.nv_debug_ptx_txt` section은 null 구분 문자열이며 null을 줄바꿈으로 바꾸면 `-gp`의 PTX 줄 번호와 일치한다. JSON에는 이 raw section과 변환본의 해시를 함께 남겼다. register life-range 출력도 보존했지만 그 정적 정보로 GPU 상주나 실행 시간을 추정하지 않았다.
