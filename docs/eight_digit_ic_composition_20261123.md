# 8분할 I+C를 F/FM/Q에 결합하는 로컬 관문

2026-11-23. **세 판 모두 소스상 결합 가능하며, QIC 한 판의 실제 CUDA·native/PTX 링크·추출 산술·상수·CRT 검증을 끝냈다.** FIC/FMIC는 호환성만 확인했고 아직 빌드하지 않았다. 새 서버 접수·커밋·순위표 등록은 하지 않았다. 전체 속도의 기준 R은 유지한다.

## 새 측정이 뒷받침하는 범위

`bench-eight-input-crt`, commit `42ea3076abfcecae11d7dbbe6f147f2acce9a3b3`, job `6b043757539d634995c942a1`의22:22:21 KST note를 실제 runner.log/results.tsv에서 확인했다.

```
ED e=0/0/0 o=0/0/0/0 p6
U s=16815 i=15957 c=17066 ic=15515 s2=16791 i2=15963 c2=17043 ic2=15421
n=48 cmp=0/0/0/0/0/0/0
```

단위는 µs다. 중복 차이 최댓값 eta=94µs이고 일반 두 시드의 IC 중앙값은 약15.462ms다.

| 비교 | 두 중복의 모든 조합에서 얻은 차이 |
|---|---:|
| I−S | −858…−828µs |
| C−S | +228…+275µs |
| IC−S | −1394…−1276µs |
| IC−I | −542…−442µs |
| IC−I−C+S | −817…−670µs |

**C 단독의 손해가 I 위에서는 이득으로 바뀌었다.** 그래서 새 산술판에 I/C를 단순히 더한 예상 시간을 쓰지 않는다. 이 결과는 S의 조합에서 확인된 사실이며 F/FM/Q의 GPU 결과가 아니다. IC도 이전 최고 R의10.9816225ms를 넘지 못했다. 서로 다른 실행의 숫자로 미세한 차이를 추정하지 않는다.

## 고정한 출발점과 호환성

| 판 | 기준 commit | 실제 소수 집합 | 이번 준비 |
|---|---|---|---|
| F | `7dd6bc1933276fa1f2a2b17d62430dcd06e4fbd0` | 30비트15개+31비트1개 | 소스 변환·범위·상수/mask 대조만 |
| FM | `91f2a01ca715f06199e93a90aabf86c207d61461` | F와 같음 | 소스 변환·범위·상수/mask 대조만 |
| Q | `631c6a1252ae5741d5f527ce2234cae987ae7afd` | 순수30비트16개 | QIC 실제 로컬 후보 완성 |

새 [`combine_ic_generate.py`](../work/eight_digit/combine_ic_generate.py)는 이 commit의 solution 파일을 읽어 원본 SHA를 확인한 뒤, **기존 `input_pipeline_generate.transform`과 `crt_schedule_generate.transform`만 적용**한다. 기존 생성기를 수정하거나 재실행해 기준 후보의 소수 선택을 바꾸지 않는다. I→C와 C→I의 결과가 세 판 모두 byte 일치한다.

I는 `e8_input`을 `e8_load`/`e8_pack`으로 나눠 loader와 cold fill에서 원본 값을 먼저 읽는다. d0의 mask0인 word7 발행을 global word54로 바꾸어 최상위 sign용 추가 global read를 없앤다. 각 행의 own/previous sign을 실제 masks와 함께 보존한다. **원본 e8_meta/e8_masks, 입력 가중치, θ, 최종 λ, gb는 바꾸지 않는다.**

C는 `c8_nt(w,n)`의 출력 타일 소유권만 바꾼다. 실제 소수 집합에서 생성된 bcrt, nmask, 몫 계산, reduction/carry, graph는 바꾸지 않는다. 새 소수 집합의 CRT 상수를 S의 것으로 복사하는 결합이 아니다.

실제 기존 host/tables.bin과 독립 정수 model로 대조했더니 **F/FM/Q의28개 nonzero K mask가 모두 같다.** mask SHA256은 `7c0bc5c13f5e980991cf27b866293ce4ed4ad4190af48a0c5315f3ce6b42533b`다. 상수값 자체는 소수에 따라 다르며, mask가 같다는 이유로 같은 상수라고 취급하지 않는다. 이번에는 추가 CRT 배정 탐색이나 mask 변경이 필요하지 않았다.

| warp | C의 output ntiles | MMA | A LDS.64 모형 | B fragment u32 |
|---:|---|---:|---:|---:|
| 0 | 0,1,2,3 | 24 | 18 | 48 |
| 1 | 8,9,10,11 | 22 | 14 | 44 |
| 2 | 4,5,6,7 | 26 | 18 | 52 |
| 3 | 20,21,22,23 | 26 | 18 | 52 |
| 4 | 16,17,18,19 | 22 | 14 | 44 |
| 5 | 12,13,14,15 | 24 | 14 | 48 |
| 6 | 24,25 | 12 | 14 | 24 |
| 7 | 26,27 | 10 | 10 | 20 |

소유권은16×56=896개 u64 출력에 일대일이다. K별 누산 순서는 그대로다. MMA166 유지, A 읽기 모형236→120, 구획별 MMA는 `[50,48,34,34]→[46,46,38,36]`다. 이 모형의 A 읽기 감소를 실행시간 감소율로 환산하지 않는다.

## 31비트 경로를 보존하는 조건

F/FM의 가장 큰 p는2,147,352,577이며 4p는 u32를 넘는다. I는 이 p에서 동작하는 CT/GS/GSN, stage0 helper, canonical reduction, 최종 λ 복원 코드를 전혀 바꾸지 않는다. F/FM의 기존 2p 안전 경로를 작은 소수용4p 코드로 덮어쓰지 않는다.

입력 byte 행의 값이 같으므로 기존 θ 가중 행렬에 들어가는 INT8 값도 같다. 상수와 `cv_mod` 함수는 원본 그대로다. lo/hi<2^31의 보수적 범위에서 실제 소수 집합의 magic-FMA 몫 오차 상한을 다시 계산했다.

| 소수 집합 | 최소 p | 최대 p | 몫 오차 상한 | cv_mod 출력/p |
|---|---:|---:|---:|---|
| F/FM | 899,678,209 | 2,147,352,577 | <0.028046 | 약(0.4719547,1.5280453) |
| Q | 1,010,565,121 | 1,071,513,601 | <0.024968 | 약(0.4750320,1.5249680) |

두 집합 모두 이 상한의 최대 출력이 u32 안에 들어간다. Q는 모든4p가 u32에 들어가는 순수30비트 경로다. FIC/FMIC의 새 native register·spill은 아직 확인하지 않았으므로 QIC의 결과를 대신 쓰지 않는다.

## QIC 실제 후보와 검증

산출물은 `/tmp/fherma-eight-qic-20261123`, 최종 소스 SHA256은 **`62a2e68b86e74f15dd29cc92804137985bec097452b2b34008ce1b8c273714ef`**다. CUDA12.8.1 환경에서 운영 CMake 그대로 sm120a native+compute120 PTX를 최종 링크했다.

| 커널 | Q→QIC 자원/변경 |
|---|---|
| conv | 96reg, stack/local0. NOP 제외 정적 명령3633→3526 |
| f2 | 128reg,32B stack 그대로. **Q와 기계어 완전 일치** |
| i1 | 80reg,stack/local0. **Q와 기계어 완전 일치** |
| k_crt | 122reg,stack/local0. **Q와 기계어 완전 일치** |
| k_crt8 | 112→106reg,stack/local0, MMA166 유지, A LDS.64 236→120. **실측 C와 기계어 완전 일치** |

conv는 실측 I의3,552개 명령(NOP 포함)과 대조했다. 다른 곳은 **5개 상수 base 주소뿐**이며 `0x210→0xd10`, `0x290→0xd90`, 모두+2,816B다. Q의 추가 df/alpha/scale 상수 크기256+512+2048B와 맞는다. 따라서 완전한 raw binary 일치라고 부르지 않고, 다섯 상수 주소 재배치를 제외한 명령 일치라고 기록한다. 실제 Q 입력/회전/CRT 상수는 별도로 정수 검산했다.

검사는 기존 verifier를 **메모리 안에서만** 적응시켜 실행한다. 바뀐 e8_load 앞까지 packing 상수를 추출하고 출력 보고서 경로만 새 이름으로 바꾼다. GPU A load를 같은 인덱스의 CPU scalar load로 치환하는 기존 정답 모형의 범위도 유지한다. 기존 verifier 파일과 그 보고서는 수정하지 않는다.

- 실제 I helper: 전1,747개 basis를 포함한5,847입력,374,208word를 원본 helper와 독립 bit 배선에 대조. ASan/UBSan 통과, 입력 주소0…54 유지.
- 실제 Q 산술: pointwise262,144출력, quadratic 경계839,808출력, DFT4 65,536출력, cv_mod3,200,000건, 마지막 GS36,864출력. ASan/UBSan 통과.
- 실제 도달 가능한 +4p overflow 변이16건 검출. 기존 안전식의 `t0+t1` 접기와+2p 보정을 유지한다.
- 실제 초기화: 입력 가중치8,192개, CRT121,856바이트, root/Shoup96개를 독립 정수 계산과 대조.
- **host/tables.bin 전체가 원Q와 byte 일치.** θ^(d/2) 입력 가중치, B의R/(4N), θ^(-d/2)·2^t_d 출력 복원, 소수와 CRT constants 모두 보존된다.
- 새 C 배정으로 실제 lane CRT192출력·세 슬롯 재사용9회 통과. Cfix 제거 변이192건 검출. 최대 관측 int32 누산3,245,235. 직렬 carry fallback은 이번 사례에서0회였다는 검사 한계가 있다.
- f2의 모든 A 재읽기 뒤 장벽/PDL, shared 재사용, i1, CRT reduction/carry와 host graph는 원Q 소스와 같다. 새 GPU 하드웨어 경쟁 시험을 했다는 뜻은 아니다.

Q의 **8GiB A 임시 왕복과1GiB 논리적 spill 왕복/배치, 늦은 PDL,32B stack은 그대로**다. I/C 결합이 이 비용을 지웠다고 주장하지 않는다. 실제 두 블록 상주나 DRAM traffic도 새로 측정하지 않았다.

## 다음 선택 순서와 중단 기준

1. 현재 서버의 F/FM 비교 결과를 먼저 회수한다. 이미 제출한 측정을 중복 접수하지 않는다. QIC는 그동안 소수·산술·native 관문을 끝낸 로컬 선택지로 둔다.
2. F와 FM 중 산술 축소가 확인된 경로가 있으면 그 경로의 IC 조합 하나를 먼저 빌드한다. FIC는 원F의255reg/한 블록 조건, FMIC는 원FM의128reg/16B stack·A 왕복 조건을 이어받는다는 차이를 반영한다. 둘을 무조건 함께 만들지 않는다.
3. F/FM이 느려도 Q 계열 전체를 폐기하지 않는다. Q는31비트 canonical 분기와8점 자릿수 FFT를 피하는 구체적인 차이가 있다. 반대로 이 차이만으로 QIC가 이긴다고 예상하지도 않는다. QIC의 독립 검토와 실제 전체 비용을 보고 측정 여부를 결정한다.
4. 다음 비교를 한다면 **실측 IC를 같은 실행의 대조군**으로 두어 새 산술의 추가 효과를 분리한다. Q 또는 F/FM 단독 결과에 IC의−1.3ms를 산술적으로 더하지 않는다. 새 판의 극단 입력·독립 정답·전체 출력 일치가 선행 조건이다.
5. conv96reg/0spill 관문 실패, 변경하지 않은 f2/i1/k_crt의 native 불일치, 상수/CRT mask 불일치, 잘못된 출력 소유권, p31 범위 후퇴가 있으면 접수 전에 원인을 수정하거나 그 조합을 중단한다. 기준R에 가까워졌다는 판단은 실제 같은 조건의 전체 측정으로 한다.

재현 명령:

```sh
python3 -B work/eight_digit/combine_ic_generate.py
python3 -B work/eight_digit/combine_ic_generate.py --variant Q --artifact /tmp/fherma-eight-qic-20261123
python3 -B work/eight_digit/combine_ic_build.py /tmp/fherma-eight-qic-20261123
python3 -B work/eight_digit/combine_ic_verify.py /tmp/fherma-eight-qic-20261123
```

종합 기록은 [`data/eight_digit_ic_composition_20261123.json`](data/eight_digit_ic_composition_20261123.json), 세 판의 실제 소수·전체 mask·warp 배정은 [`data/eight_digit_ic_composition_compatibility_20261123.json`](data/eight_digit_ic_composition_compatibility_20261123.json), QIC의 기계어와 검사 근거는 대응 `q_build`, `q_input`, `q_host`, `q_crt`, `q_verification` JSON에 있다. **GPU 정답·속도, FIC/FMIC native 빌드, QIC 독립 검토는 이 문서 작성 시점에서 아직 미완료다.**
