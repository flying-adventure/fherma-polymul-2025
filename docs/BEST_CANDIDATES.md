# 검증된 최단 후보 코드

**2026-11-26 20:49 KST 등록 완료:** 사용자가 최단 기록 재등록과 주최 측 허락 없이 진행을 명시했다. 등록 가능 71개 실행 중 중앙값이 가장 낮은 CPU+GPU `01e50ca`의 run `6b02ca3b539d63499593fda4`를 adopt했다. API `201 / ok=true / entered=true`, 순위표 **10.8910665ms·6/6·공식 3위** 반영까지 확인했다. [등록 근거](data/leaderboard_adoption_20261126.json). 새 채점이나 코드 변경은 없다.

2026-11-24 사용자의 요청으로 **전체 최단 CPU+GPU 판을 master 기본 solution으로 승격했다.** `solution/`의11개 파일과 빌드 설정은 검증된 `01e50ca`와 완전히 같다. 원래 후보 브랜치와 GPU 단독 최단 브랜치도 보존한다.

| 구분 | 원격 브랜치 | 고정 commit | 단일 최솟값 | 6시드 중앙값 | 정답 |
|---|---|---|---:|---:|---|
| GPU 단독 | `candidate-crt8-carry` | `07df798f15e4f64431f964e65b5b5a370c061d68` | 10.966929ms | 10.9816225ms | 6/6 |
| CPU+GPU 병행·기본 | `master` 및 `candidate-hyb-narrowv` | `01e50ca9970ea92d95744abe9e55d7c23ed8b79a` | 10.874135ms | 10.8910665ms | 6/6 |

- [GPU 코드 전체](https://github.com/flying-adventure/fherma-polymul-batched/tree/07df798f15e4f64431f964e65b5b5a370c061d68/solution) · [6시드 원자료](data/crt_carry_scored6_20261123.json)
- [master 기본 코드](../solution/) · [원본 CPU+GPU 코드 전체](https://github.com/flying-adventure/fherma-polymul-batched/tree/01e50ca9970ea92d95744abe9e55d7c23ed8b79a/solution) · [6시드 원자료](data/hyb_narrowv_scored6_20261122.json)
- [실험 설명과 판정](experiment_log.md) · [현재 인수인계](HANDOFF.md) · [서버 실행150건 요약 TSV](data/measurement_results_20261124.tsv)
- [마지막 부호판 비교 결과](data/eight_digit_sign_result_20261124.json): 정답 통과,18.3423825ms로 탈락. 위 최단 후보를 변경하지 않았다.

TSV는 현재 러너의150개 결과를 보존한 요약이다. 실패3건의 자유형 오류문만 제외했고 상태·수치·commit은 보존했다. 원본 hash와 제외 행은 [메타데이터](data/measurement_results_20261124_meta.json)에 있다.

단일 최솟값과 중앙값을 혼동하지 않는다. 이번 CPU+GPU 등록은 사용자 명시 지시에 따른 예외이며 주최 측 승인 확인은 아니다. 이후에도 어느 후보든 사용자 요청 전 순위표에 등록하지 않는다. GitHub 보존과 순위표 등록은 별도다.

master 승격은 새로운 최적화나 새 GPU 채점 결과가 아니다. 원래6/6 검증된 코드의 경로를 옮겼고 CUDA12.8.1 전체 빌드·링크 및 solution tree 동일성을 확인했다. GPU만 필요한 경우 `candidate-crt8-carry`의 고정 commit을 사용한다.
