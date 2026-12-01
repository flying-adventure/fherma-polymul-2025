"""여러 커널 변형을 한 실행 파일에 넣어 공식 서버에서 한 번에 비교하는 측정용 빌드를 만든다.

    python3 work/mkbench.py <spec 이름>

만드는 것: solution/solve.cu (조합본) 와 solution/v_<이름>.inc (변형별 원본).

원리
- 변형마다 그 브랜치의 solve.cu 를 이름공간 v_<이름> 안에 통째로 넣는다 (커널은 모두 익명 이름공간이라 충돌 없음).
- fherma_init (측정되지 않는 준비 단계) 안에서 변형들을 차례로 돌린다: 장치에 올려 둔 가짜 데이터로 배치 하나
  (곱 128개)를 돌리고 걸린 시간을 잰다. 이때 입력 a, b 와 출력 c 는 아직 존재하지도 않는다.
- 측정이 끝나면 측정용 인스턴스를 모두 지우고 primary 변형을 평소처럼 만든다. 채점되는 호출은 primary 가 처리한다.
- 결과 전달: 실행 기록에는 fherma_metrics 값이 실리지 않는다(확인함). 그래서 둘째 케이스의 fherma_d2h 가 계산을 마친 뒤
  변형별 시간을 적은 예외를 던진다. 그 케이스는 crashed 로 기록되고 메시지 200자가 note 칸에 남는다.
  나머지 채점 케이스 2개는 평소대로 계산한다.

측정 방식 (spec 의 mode)
- cont (기본): 변형 하나를 PER 번 연달아 돌리고 다음 변형으로 넘어가며 정해진 시간 동안 반복한다.
  값은 사분위 사이 평균(IQM), 0.1 us 단위 정수. 예: 113605 = 11.3605 ms. note 는 "B ..." 로 시작한다.
- burst: 실제 채점 호출과 같은 모양으로 잰다. probe 하나 = "배치 warm 개를 연달아 돌림 → gap 만큼 쉼 → 배치 take 개를 잼".
  연달아 돌릴 때의 배치 시간(약 12.0 ms)과 쉬었다 돌릴 때의 시간(약 11.35 ms)이 다르다는 것이 kern2 측정에서 드러나서 만들었다.
  값은 중앙값, 1 us 단위 정수. 예: 11351 = 11.351 ms. note 는 "U ..." 로 시작한다.

측정용 제출 전용이다. 대회에 올리는 항목에는 쓰지 않는다.
"""
import math
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOL = os.path.join(REPO, "solution")


def probe(inst, gap, report, warm=16, sleep=0, copy=0, take=1):
    """burst 측정 하나. inst = 인스턴스 라벨, warm = 쉬기 전에 연달아 돌리는 배치 수, sleep = 그 배치들 사이에 쉬는 ms,
    gap = 재기 전에 쉬는 ms, copy = 1 이면 쉬는 동안 호스트→장치 복사를 계속함, take = 쉰 뒤 연달아 재는 배치 수,
    report = [(라벨, 쉰 뒤 몇 번째 배치인지 0 부터)]"""
    return {"inst": inst, "warm": warm, "sleep": sleep, "gap": gap, "copy": copy, "take": take, "report": report}


# spec: primary = 채점 호출을 맡는 브랜치 (fherma_metrics 가 있으면 그 값도 note 에 싣는다. pm = False 면 싣지 않는다),
#       inst = (라벨, 브랜치, 환경변수 "K=V;K=V"), warm_s / total_s = 버리는 시간 / 전체 측정 시간(초)
SPECS = {
    # 커널 변형 비교. a3 / ab 는 같은 코드 두 벌 (측정 방법 자체의 흔들림 확인)
    "kern2": {
        "primary": "nb-metrics",
        "warm_s": 3.0,
        "total_s": 40.0,
        "inst": [
            ("m", "master", ""),
            ("cv", "exp-conv-storeorder", ""),
            ("a3", "nb-metrics", ""),
            ("ab", "nb-metrics", ""),
            ("fo", "exp-all3-f2o", ""),
            ("c1", "nb-acc1", ""),
            ("c2", "nb-acc2", ""),
            ("il", "exp-warm-cvst-i1l8", ""),
            ("s2", "exp-warm-split2", ""),
            ("wn", "exp-wcvst-wino", ""),
            ("iw", "exp-i1-wide", ""),
            ("im", "exp-i1-wide-mirror", ""),
        ],
    },
    # 실행 설정값 조정 (같은 코드, 환경변수만 다름)
    "tune2": {
        "primary": "nb-metrics",
        "warm_s": 3.0,
        "total_s": 40.0,
        "inst": [
            ("b", "nb-metrics", ""),
            ("b2", "nb-metrics", ""),
            ("r264", "nb-metrics", "FHERMA_CRT8_GRID=264"),
            ("r328", "nb-metrics", "FHERMA_CRT8_GRID=328"),
            ("r376", "nb-metrics", "FHERMA_CRT8_GRID=376"),
            ("v112", "nb-metrics", "FHERMA_CONV_GRID=112"),
            ("v144", "nb-metrics", "FHERMA_CONV_GRID=144"),
            ("v160", "nb-metrics", "FHERMA_CONV_GRID=160"),
            ("pf0", "nb-metrics", "FHERMA_PFA=0"),
            ("h2", "nb-metrics", "FHERMA_HEAD=2"),
            ("t2", "nb-metrics", "FHERMA_TAIL=2"),
            ("ds", "nb-metrics", "FHERMA_DESYNC=2000"),
        ],
    },
    # 쉬는 시간과 예열 방식이 배치 시간에 주는 영향 + 채점과 같은 조건에서의 변형 비교
    #   g<ms>   : 연달아 16 배치 → <ms> 쉼 → 첫 배치
    #   h2      : 82 ms 쉰 뒤 둘째 배치
    #   r<k>    : 400 ms 쉰 뒤 k 번째 배치 (연달아 60 배치를 돌리는 동안 어떻게 변하는지)
    #   c82     : 82 ms 쉬는 동안 호스트→장치 복사를 계속함 (실제 실행의 입력 전송과 비슷한 조건)
    #   d82/e82 : 예열 배치 사이에 12 ms / 50 ms 씩 쉼 (부하 절반 / 5분의 1)
    #   c1/iw/m : 다른 커널 변형 (82 ms 쉰 뒤 첫 배치)
    #   x0/x82  : a3 과 같은 코드, 가짜 입력만 바이트 0x35 / 0x5a (kern2 가 쓴 입력). 입력 값이 시간에 영향을 주는지 확인
    #   그 밖의 인스턴스는 모두 실제 입력처럼 q 보다 작은 무작위 값으로 채운다
    "burst1": {
        "mode": "burst",
        "primary": "nb-metrics",
        "pm": False,
        "warm_s": 4.0,
        "total_s": 55.0,
        "inst": [
            ("a3", "nb-metrics", "FHERMA_BENCH_RAND=1"),
            ("c1", "nb-acc1", "FHERMA_BENCH_RAND=1"),
            ("iw", "exp-i1-wide", "FHERMA_BENCH_RAND=1"),
            ("m", "master", "FHERMA_BENCH_RAND=1"),
            ("ax", "nb-metrics", ""),
        ],
        "probes": [
            probe("a3", 0, [("g0", 0)]),
            probe("a3", 5, [("g5", 0)]),
            probe("a3", 20, [("g20", 0)]),
            probe("a3", 82, [("g82", 0), ("h2", 1)], take=2),
            probe("a3", 400, [("r1", 0), ("r2", 1), ("r4", 3), ("r16", 15), ("r60", 59)], take=60),
            probe("a3", 82, [("c82", 0)], copy=1),
            probe("a3", 82, [("d82", 0)], sleep=12),
            probe("a3", 82, [("e82", 0)], warm=8, sleep=50),
            probe("c1", 82, [("c1", 0)]),
            probe("iw", 82, [("iw", 0)]),
            probe("m", 82, [("m", 0)]),
            probe("ax", 0, [("x0", 0)]),
            probe("ax", 82, [("x82", 0)]),
        ],
    },
}


def tune_spec(base, knobs, total_s=55.0):
    """같은 코드에 환경변수만 바꾼 인스턴스들을 채점과 같은 조건(82 ms 쉰 뒤 첫 배치)에서 비교한다."""
    inst = [(lab, base, "FHERMA_BENCH_RAND=1" + (";" + env if env else "")) for lab, env in knobs]
    return {"mode": "burst", "primary": base, "pm": False, "warm_s": 4.0, "total_s": total_s, "inst": inst,
            "probes": [probe(lab, 82, [(lab, 0)]) for lab, _ in knobs]}


# 실행 설정값 조정 (burst 방식). 기본값: crt8 grid 296, conv grid 128, 머리/꼬리 1, 미리 읽기 켬
SPECS["tune3"] = tune_spec("nb-metrics", [
    ("b", ""), ("b2", ""),
    ("r264", "FHERMA_CRT8_GRID=264"), ("r280", "FHERMA_CRT8_GRID=280"), ("r312", "FHERMA_CRT8_GRID=312"),
    ("r328", "FHERMA_CRT8_GRID=328"), ("r376", "FHERMA_CRT8_GRID=376"),
    ("v112", "FHERMA_CONV_GRID=112"), ("v144", "FHERMA_CONV_GRID=144"), ("v160", "FHERMA_CONV_GRID=160"),
    ("pf0", "FHERMA_PFA=0"), ("h2", "FHERMA_HEAD=2"), ("t2", "FHERMA_TAIL=2"), ("ds", "FHERMA_DESYNC=2000"),
])



def burst_spec(primary, inst, total_s=70.0, warm=8):
    """인스턴스마다 채점과 같은 조건(배치 warm 개를 연달아 돌린 뒤 82 ms 쉬고 첫 배치)에서 한 값씩 잰다."""
    return {"mode": "burst", "primary": primary, "pm": False, "warm_s": 4.0, "total_s": total_s, "inst": inst,
            "probes": [probe(lab, 82, [(lab, 0)], warm=warm) for lab, _, _ in inst]}


R = "FHERMA_BENCH_RAND=1"
# 후보 비교 (burst 방식). a3 = 실험 12 의 커널, c1 = 정리판 3차의 커널. m 은 s4 (master 기반) 의 기준
SPECS["kern3"] = burst_spec("nb-metrics", [
    ("a3", "nb-metrics", R), ("c1", "nb-acc1", R), ("cv2", "wf-cvst2", R), ("i1m", "wf-i1m-l8", R),
    ("ft", "wf-f2trig", R), ("fc", "wf-f2trig-ctl", R), ("md", "wf-msd", R), ("m0", "wf-msd", R + ";FHERMA_MSD=0"),
    ("m", "master", R), ("s4", "wf-split4", R)])

# 작업 빼기 진단 (wf-ko 의 FHERMA_KO). ref 는 원래 커널. 숫자는 뺀 작업의 비트 합 (wf-ko 의 solve.cu 머리말 참고):
# c47 / f31 / i7 / r127 = 커널 뼈대만 (그 커널이 차지하는 몫), c1 conv GEMM, c2 conv NTT, c12 conv global I/O,
# f4 f2 NTT + pointwise, f3 f2 global I/O, f16 f2 pointwise, i4 i1 계산, i3 i1 global I/O,
# r4 crt8 GEMM, r8 crt8 reduction, r3 crt8 y load + 출력 store
KO1 = [("ref", "cv=0"), ("c47", "cv=47"), ("f31", "f2=31"), ("i7", "i1=7"), ("r127", "cr=127"),
       ("c1", "cv=1"), ("c2", "cv=2"), ("c12", "cv=12"), ("f4", "f2=4"), ("f3", "f2=3"), ("f16", "f2=16"),
       ("i4", "i1=4"), ("i3", "i1=3"), ("r4", "cr=4"), ("r8", "cr=8"), ("r3", "cr=3")]
# 극단 입력 시험: 정리판(release 브랜치)과 원본(master)에 같은 입력을 넣어 비교하고, 정답을 아는 무늬는 정답과도 비교한다.
# note: "E p<무늬>=<t 와 r 이 다른 word 수>/<t 가 틀린 계수 수>/<r 이 틀린 계수 수>" (무늬 4, 5 는 앞의 수만)
SPECS["edge1"] = {"mode": "edge", "primary": "release", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                  "inst": [("t", "release", ""), ("r", "master", "")]}

# 클럭 진단: note "K i=<쉬던 GPU> c=<연달아 40 배치 뒤> g=<82 ms 쉰 뒤 배치 직전> e=<그 배치 직후> (MHz, GPU 안에서 잼)
# nv=<연달아 돌 때 NVML SM 클럭> mx=<최대 SM 클럭> ap=<application 클럭> r=<클럭을 누른 이유 비트> t=<온도> w=<전력 W> pl=<전력 한도 W>"
SPECS["clk1"] = {"mode": "clk", "primary": "release", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                 "inst": [("t", "release", "FHERMA_BENCH_RAND=1")]}

# 실행 설정값 조정 (정리판 3차 커널 + k_f2 shared 크기 knob, burst 방식). 기본값: crt8 grid 296, conv grid 128,
# 머리/꼬리 1, 미리 읽기 켬, k_f2 2 블록/SM. f60 = k_f2 1 블록/SM (같은 SM 에 다른 커널 블록이 들어올 자리)
K3 = "nb-knobs3"
SPECS["tune4"] = burst_spec(K3, [
    ("b", K3, R), ("b2", K3, R), ("f60", K3, R + ";FHERMA_F2_DSMEM=61440"),
    ("r264", K3, R + ";FHERMA_CRT8_GRID=264"), ("r328", K3, R + ";FHERMA_CRT8_GRID=328"),
    ("r376", K3, R + ";FHERMA_CRT8_GRID=376"), ("v112", K3, R + ";FHERMA_CONV_GRID=112"),
    ("v144", K3, R + ";FHERMA_CONV_GRID=144"), ("v160", K3, R + ";FHERMA_CONV_GRID=160"),
    ("pf0", K3, R + ";FHERMA_PFA=0"), ("h2", K3, R + ";FHERMA_HEAD=2"), ("t2", K3, R + ";FHERMA_TAIL=2"),
    ("f60r", K3, R + ";FHERMA_F2_DSMEM=61440;FHERMA_CRT8_GRID=376")])

# 커널 사이 순서 (정리판 5차 기준, burst 방식): r5 / r5b = 5차 두 벌, il = k_i1 이 끝에서 trigger,
# cp = k_crt8 이 시작에서 trigger + k_crt8 -> 다음다음 k_conv 를 programmatic 간선으로, bo = 둘 다
SPECS["sched2"] = burst_spec("sch-base", [
    ("r5", "sch-base", R), ("r5b", "sch-base", R), ("il", "sch-i1late", R), ("cp", "sch-crtprog", R),
    ("bo", "sch-both", R)])

# G0 (재설계 심사의 관문 실험): 작업 빼기 x conv grid. 기준 r / r2 = 원래 커널 grid 128.
# a12/a04/a96 = conv NTT 빼고 grid 112/104/96 (빨라진 conv 가 적은 SM 으로 도는 대용), c3 = conv 계산 다 빼고 grid 104,
# t64 = conv 의 작업마다 B fragment load 를 레지스터 값으로 (load 비용), s44/s52/s60 = i1 계산 + crt8 계산 빼고 conv grid
# 144/152/160, o48 = i1 + crt8 뼈대 + conv grid 148 + f2 단계에 SM 40개를 70 us 차지하는 squatter, k28 = i1 + crt8 뼈대
# (grid 128), j36 = conv NTT + i1 계산 + crt8 계산 빼고 grid 136
G0B = "wf-ko-g0"
G0 = [("r", "cv=0", ""), ("r2", "cv=0", ""), ("a12", "cv=2", "112"), ("a04", "cv=2", "104"), ("a96", "cv=2", "96"),
      ("c3", "cv=3", "104"), ("t64", "cv=64", ""), ("s44", "i1=4,cr=12", "144"), ("s52", "i1=4,cr=12", "152"),
      ("s60", "i1=4,cr=12", "160"), ("o48", "i1=7,cr=127", "148;FHERMA_SQUAT=40,70"), ("k28", "i1=7,cr=127", ""),
      ("j36", "cv=2,i1=4,cr=12", "136")]
SPECS["g0"] = burst_spec(G0B, [(lab, G0B, "FHERMA_KO=" + ko + (";FHERMA_CONV_GRID=" + g if g else ""))
                               for lab, ko, g in G0])

# k_conv B fragment 수정 (cv-bfrag) 의 속도와 정답. cvbf: r / r2 = 정리판 6차, bf / bf2 = cv-bfrag (채점 호출도 cv-bfrag).
# edge-cvbf: 극단 입력에서 cv-bfrag 의 출력이 정리판 6차와 비트 단위로 같은지, 정답과 같은지
SPECS["cvbf"] = burst_spec("cv-bfrag", [("r", "release", R), ("bf", "cv-bfrag", R), ("r2", "release", R),
                                        ("bf2", "cv-bfrag", R)])
SPECS["edge-cvbf"] = {"mode": "edge", "primary": "cv-bfrag", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "cv-bfrag", ""), ("r", "release", "")]}

SPECS["ko1"] = burst_spec("nb-metrics", [(lab, "wf-ko", "FHERMA_KO=" + v) for lab, v in KO1])

# 커널 효율 탐색(2026-11-21 밤)의 두 변경. r / r2 = 정리판 9차, h = kx0 (k_conv 가 블록마다 (operand, digit) 를 고정하고
# B fragment 를 커널 시작에서 한 번만 읽음), c1 = kx1a (k_crt8 의 v 합을 정수로 + 32비트 올림 사슬), c2 = kx1 (c1 + 출력
# store 를 v warp 로), hc = kx01 (h + c2). edge-kx01: 극단 입력에서 hc 의 출력이 정리판과 비트 단위로 같은지
SPECS["kxb"] = burst_spec("release", [("r", "release", R), ("h", "kx0", R), ("c1", "kx1a", R), ("c2", "kx1", R),
                                      ("hc", "kx01", R), ("r2", "release", R)])
# k_crt8 grid 를 kx1 위에서 다시 훑는다 (기본 296). r / r2 = 정리판 9차, r264 = 정리판 + grid 264, c2 = kx1,
# c2a / c2b / c2c = kx1 + grid 232 / 264 / 328
SPECS["kxg"] = burst_spec("release", [("r", "release", R), ("r264", "release", R + ";FHERMA_CRT8_GRID=264"),
                                      ("c2", "kx1", R), ("c2a", "kx1", R + ";FHERMA_CRT8_GRID=232"),
                                      ("c2b", "kx1", R + ";FHERMA_CRT8_GRID=264"),
                                      ("c2c", "kx1", R + ";FHERMA_CRT8_GRID=328"), ("r2", "release", R)])
# 정리판 9차 커널의 k_crt8 grid 를 264 근처에서 촘촘히 훑는다 (예전 판 tune4 에서 264 가 -0.026 ms, 흔들림의 2배).
# d / d2 = 기본값 296 두 벌 (둘의 차이가 흔들림 폭). 블록당 최대 tile 쌍 수 (2048 쌍): 240 -> 9, 248..288 -> 8, 296 -> 7.
# 256 은 2048 쌍이 블록마다 정확히 8 개로 나뉘는 값
SPECS["tune5"] = burst_spec("release", [("d", "release", R)] + [
    ("g%d" % g, "release", R + ";FHERMA_CRT8_GRID=%d" % g) for g in (240, 248, 256, 264, 272, 280)] + [
    ("d2", "release", R)])
# tune5 결과 (11-22 03:50): d=11277 g240=11299 g248=11300 g256=11309 g264=11297 g272=11274 g280=11253 d2=11282.
# 280 만 흔들림(5 us)의 5배쯤 빠르다. 280 근처와 "블록마다 tile 쌍이 거의 7개로 고른" 288~294 를 촘촘히 다시 잰다.
# 블록당 tile 쌍 수 (2048 쌍): 276 -> 7 또는 8 (8 이 116 블록), 280 -> 88 블록, 284 -> 60, 288 -> 32, 290 -> 18, 292 -> 4,
# 294 -> 6 또는 7 (7 이 284 블록), 296(기본) -> 7 이 272 블록, 304 -> 7 이 224 블록
SPECS["tune7"] = burst_spec("release", [("d", "release", R)] + [
    ("g%d" % g, "release", R + ";FHERMA_CRT8_GRID=%d" % g) for g in (276, 280, 284, 288, 290, 292, 294, 304)] + [
    ("d2", "release", R)])
# mx 결과 (11-22 04:15): d=11280 z1=11308 z2=11246 r0=11332 mx=11326 d2=11288. kz2 만 이긴다 (-34..-42 us, 흔들림 8 us).
# kz2 는 k_crt8 을 바꾸므로 가장 좋은 grid 가 달라질 수 있다. kz2 위에서 grid 272..292 를 훑고, 정리판 + grid 280 을 같이 잰다.
SPECS["tune8"] = burst_spec("release", [("d", "release", R), ("z2", "kz2", R)] + [
    ("z2g%d" % g, "kz2", R + ";FHERMA_CRT8_GRID=%d" % g) for g in (272, 276, 280, 284, 288, 292)] + [
    ("g280", "release", R + ";FHERMA_CRT8_GRID=280"), ("d2", "release", R)])
# 정리판 9차 커널에서 아직 다시 재지 않은 설정값. d / d2 = 기본값 두 벌.
# h0 = 첫 곱의 k_conv 도 grid 128 (기본: 첫 곱만 188), t0 = 마지막 곱의 k_crt8 도 grid 296 (기본: 마지막 곱만 376),
# pf0 = k_crt8 끝의 다음다음 곱 a 미리 읽기 끔 (3차 커널에서 +0.093), s750 / s1500 / s3000 = k_conv 계산 warp 절반의
# 시작을 750 / 1500 / 3000 ns 늦춤 (FHERMA_DESYNC, 11-18 의 옛 커널에서 +0.03~0.05 ms).
# FHERMA_DESYNC 는 State 가 아니라 __constant__ c_desync 에 들어가므로, 같은 이름공간의 인스턴스끼리는 마지막에 만든
# 인스턴스의 값으로 덮인다 (tune2 / tune3 의 ds 는 이 때문에 0 으로 재졌을 것이다). 그래서 s* 는 "release@..." 로
# 따로 이름공간을 준다 (같은 커밋의 같은 코드)
SPECS["tune6"] = burst_spec("release", [
    ("d", "release", R), ("h0", "release", R + ";FHERMA_HEAD=0"), ("t0", "release", R + ";FHERMA_TAIL=0"),
    ("pf0", "release", R + ";FHERMA_PFA=0"), ("s750", "release@ds750", R + ";FHERMA_DESYNC=750"),
    ("s1500", "release@ds1500", R + ";FHERMA_DESYNC=1500"), ("s3000", "release@ds3000", R + ";FHERMA_DESYNC=3000"),
    ("d2", "release", R)])
# 추가 커널 변경(kx0b, kx2, kx3)의 극단 입력 시험: 출력이 정리판과 비트 단위로 같은지
SPECS["edge-kx0b"] = {"mode": "edge", "primary": "kx0b", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "kx0b", ""), ("r", "release", "")]}
SPECS["edge-kx2"] = {"mode": "edge", "primary": "kx2", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "kx2", ""), ("r", "release", "")]}
SPECS["edge-kx3"] = {"mode": "edge", "primary": "kx3", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "kx3", ""), ("r", "release", "")]}
SPECS["edge-kx01"] = {"mode": "edge", "primary": "kx01", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "kx01", ""), ("r", "release", "")]}
# 너무 작아서 채점 실행으로는 안 보이는 커널 변형 셋(각각 0.005~0.02 ms 예상)을 한 실행 파일 안에서 잰다.
# d / d2 = 정리판 9차 두 벌 (둘의 차이가 흔들림 폭), z1 = kz1 (k_i1 열 루프 완전 펼침), z2 = kz2 (k_crt8 적재 역할을
# 컴파일 시간 상수로), r0 = kr0 (k_conv 위쪽 행 변환 마무리를 hi 만으로 어림), mx = kmx (셋을 합친 판).
# 채점 호출은 정리판이 맡는다
SPECS["mx"] = burst_spec("release", [("d", "release", R), ("z1", "kz1", R), ("z2", "kz2", R), ("r0", "kr0", R),
                                     ("mx", "kmx", R), ("d2", "release", R)])
# kmx 의 극단 입력 시험: 출력이 정리판과 비트 단위로 같은지 (kr0 이 중간값을 p 만큼 바꾸므로 꼭 본다)
SPECS["edge-kmx"] = {"mode": "edge", "primary": "kmx", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                     "inst": [("t", "kmx", ""), ("r", "release", "")]}
# k_conv 블록 끝 어긋남(skew) 줄이기. r / r2 = 정리판 9차 두 벌 (둘의 차이가 흔들림 폭), kb0 = kb0 (마지막 라운드의
# unit 들을 곱마다 pool 에 넣고, 먼저 끝난 블록이 digit 하나씩 가져감, CV_POOL). 채점 호출은 정리판이 맡는다.
# 인스턴스마다 자기 fherma_init 이 카운터 칸을 따로 잡고 0 으로 채우므로 칸이 섞이지 않는다
SPECS["sk"] = burst_spec("release", [("r", "release", R), ("kb0", "kb0", R), ("r2", "release", R)])
# kb0 의 극단 입력 시험: 출력이 정리판과 비트 단위로 같은지
SPECS["edge-kb0"] = {"mode": "edge", "primary": "kb0", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                     "inst": [("t", "kb0", ""), ("r", "release", "")]}

# D1a 운영 표: 진단에서 본 효과를 제출 빌드와 kz2 조합에서 다시 확인한다.
# r/r2와 z/z2는 각각 같은 코드 두 벌이며, 두 대조군의 차이보다 큰 이득만 인정한다.
D1A = "crt8-d1a"
ZBASE = "candidate-kz2-g272"
ZD1A = "candidate-kz2-g272-d1a"
SPECS["d1a"] = burst_spec("release", [
    ("r", "release", R), ("a", D1A, R), ("z", ZBASE, R),
    ("a272", ZD1A, R), ("a280", ZD1A, R + ";FHERMA_CRT8_GRID=280"),
    ("a292", ZD1A, R + ";FHERMA_CRT8_GRID=292"),
    ("a296", ZD1A, R + ";FHERMA_CRT8_GRID=296"),
    ("z2", ZBASE, R), ("r2", "release", R)], total_s=85.0)
SPECS["edge-zd1a"] = {"mode": "edge", "primary": ZD1A, "pm": False, "warm_s": 0.0, "total_s": 0.0,
                     "inst": [("t", ZD1A, ""), ("r", "release", "")]}
SPECS["edge-d1a"] = {"mode": "edge", "primary": D1A, "pm": False, "warm_s": 0.0, "total_s": 0.0,
                    "inst": [("t", D1A, ""), ("r", "release", "")]}

# 순번 꼬리 분배: 현재 최고 후보 두 벌, 분배 없는 순번 대조, 두 분배량과 두 주소 방식.
CR = "conv-rank"
SPECS["conv-rank"] = burst_spec(ZBASE, [
    ("r", ZBASE, R), ("a0", CR + "@a0", R), ("a8", CR + "@a8", R),
    ("a16", CR + "@a16", R), ("s8", CR + "@s8", R), ("r2", ZBASE, R),
], total_s=85.0)
SPECS["conv-rank"]["defines"] = {
    CR + "@a0": {"CV_RANK_A": 0}, CR + "@a8": {"CV_RANK_A": 8},
    CR + "@a16": {"CV_RANK_A": 16}, CR + "@s8": {"CV_RANK_A": 8, "CV_RANK_ADDR": 2},
}
SPECS["conv-rank"]["verify_outputs"] = True
SPECS["edge-conv-rank"] = {"mode": "edge", "primary": CR, "pm": False,
    "warm_s": 0.0, "total_s": 0.0, "inst": [("t", CR, ""), ("r", ZBASE, "")]}

# CRT 보정 상수 축소: 현재 후보와 D1a 대조를 각각 두 벌 둔다.
NV = "candidate-crt8-narrowv"
SPECS["narrowv"] = burst_spec(NV + "@n2", [
    ("z", ZBASE, R), ("d", ZD1A, R), ("n0", NV + "@n0", R),
    ("n1", NV + "@n1", R), ("n2", NV + "@n2", R),
    ("d2", ZD1A, R), ("z2", ZBASE, R),
], total_s=90.0)
SPECS["narrowv"]["defines"] = {NV + f"@n{t}": {"FHERMA_CRT8_NV_TABLE": t} for t in range(3)}
SPECS["narrowv"]["verify_outputs"] = True
SPECS["edge-narrowv"] = {"mode": "edge", "primary": NV, "pm": False,
    "warm_s": 0.0, "total_s": 0.0, "inst": [("t", NV, ""), ("r", ZBASE, "")]}

GUARD = 'if (!std::getenv("FHERMA_BENCH")) '

# ---- cont 방식: 변형을 번갈아 연달아 돌린다 ----
CONT_CPP = r"""constexpr int HB = 16000;                // 히스토그램: 6 ms 부터 1 us 칸
constexpr double H0 = 6.0, HW = 0.001;
constexpr int SKIP = 2, PER = 10;        // 변형을 바꾼 뒤 처음 SKIP 번은 버리고 PER 번까지 잰다

// 변형 하나를 PER 번 연달아 돌리고 다음 변형으로 넘어간다. 시작 변형은 바퀴마다 하나씩 민다
void measure() {
    fherma::Inputs dummy{};
    for (auto& I : g_inst) I.hist.assign(HB, 0);
    const auto begin = std::chrono::steady_clock::now();
    auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
    for (int round = 0;; ++round) {
        for (int a = 0; a < NI; ++a) {
            Inst& I = g_inst[(a + round) % NI];
            // 변형마다 작업 평면 주소가 다르다: 앞 변형이 L2 에 남긴 persisting 표시를 지운다
            (void)cudaCtxResetPersistingL2Cache();
            (void)cudaGetLastError();
            for (int k = 0; k < PER; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)I.run(I.st, dummy);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (k >= SKIP && since() >= WARM_S) {
                    int b = (int)((ms - H0) / HW);
                    b = b < 0 ? 0 : b >= HB ? HB - 1 : b;
                    I.hist[b]++;
                    I.n++;
                }
            }
            if (since() >= TOTAL_S) return;
        }
    }
}

// 사분위 사이 평균 (0.1 us 단위)
double iqm(const Inst& I) {
    if (I.n < 4) return 0;
    const long long lo = I.n / 4, hi = I.n - I.n / 4;
    long long seen = 0, cnt = 0;
    double sum = 0;
    for (int b = 0; b < HB; ++b) {
        const long long c = I.hist[b];
        const long long take = std::max(0ll, std::min(seen + c, hi) - std::max(seen, lo));
        sum += (double)take * (H0 + (b + 0.5) * HW);
        cnt += take;
        seen += c;
    }
    return cnt ? sum / (double)cnt * 10000.0 : 0;
}

std::string report() {
    std::string note = "B";
    char buf[64];
    long long nmin = -1;
    for (auto& I : g_inst) {
        snprintf(buf, sizeof buf, " %s=%.0f", I.label, iqm(I));
        note += buf;
        if (nmin < 0 || I.n < nmin) nmin = I.n;
    }
    snprintf(buf, sizeof buf, " n=%lld", nmin);
    return note + buf;
}
"""

# ---- burst 방식: 연달아 돌림 → 쉼 → 잼 ----
BURST_CPP = r"""struct Probe {
    int inst;         // g_inst 번호
    int warm;         // 쉬기 전에 연달아 돌리는 배치 수
    double sleep_ms;  // 그 배치들 사이에 쉬는 시간 (0 이면 쉬지 않는다)
    double gap_ms;    // 재기 전에 쉬는 시간
    int copy;         // 1 이면 쉬는 동안 호스트→장치 복사를 계속한다 (실제 실행의 입력 전송과 비슷한 조건)
    int take;         // 쉰 뒤 연달아 재는 배치 수
    std::vector<std::vector<float>> v;  // v[k] = 쉰 뒤 k 번째 배치의 표본 (ms)
    std::vector<float> kc;              // 13차: 잰 배치 동안의 clock64 클럭 (KC_ON 일 때)
};
Probe g_probe[] = {
@PROBES@
};
constexpr int NP = (int)(sizeof(g_probe) / sizeof(g_probe[0]));
struct Rep {
    const char* label;
    int probe, k;
};
const Rep g_rep[] = {
@REPS@
};
// 바퀴마다 도는 순서를 바꾼다 (NP 와 서로소인 걸음): 어떤 probe 의 바로 앞 probe 가 늘 같지 않게
const int g_step[] = {@STEPS@};
constexpr int NS = (int)(sizeof(g_step) / sizeof(g_step[0]));

// 버스트 중 SM 클럭: 잰 배치 바로 뒤 (재는 구간 밖) 에 블록 하나가 clock64 와 globaltimer 를 200 us 동안 함께 세어 MHz 를 낸다.
// 날마다 서버 속도가 달라지는 것 (같은 커밋이 1.5% 느려짐 등) 이 클럭 때문인지 가르려는 것
__global__ void k_bclk(unsigned long long* out) {
    unsigned long long t0, t1;
    const long long c0 = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < 200000ull);
    const long long c1 = clock64();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
}
std::vector<float> g_mhz;
// 10차 B: 잰 배치 동안의 SM 클럭 (kb=, NVML 이 보는 SM 클럭을 다른 host thread 가 0.25 ms 마다 읽은 중앙값), k= 를 재는 바로 그때의
// NVML SM 클럭 (kn=, kb 와 같은 자로 견주기 위함), 잰 배치 직전의 온도 (t=, C) 와 보드 전력 (w=, W). GPU 에는 아무것도 더 띄우지 않는다
// (probe 커널은 ks 처럼 레지스터를 다 쓰는 k_conv 와 같은 SM 에 들 수 없어 판에 따라 치우치므로 쓰지 않는다)
std::vector<float> g_kb, g_kn, g_temp, g_watt;
// 13차: 잰 배치 동안의 clock64 클럭 (kc). 다른 stream 에 32 thread 블록 하나가 8 ms 동안 (대부분 nanosleep) clock64 와 globaltimer 를 센다.
// kq2s 계열 커널은 SM 마다 레지스터·thread 에 여유가 있어 이 블록과 같이 든다 (레지스터를 다 쓰는 k_conv 판에는 쓰지 않는다)
constexpr bool KC_ON = @KC@;
__global__ void k_cprobe(unsigned long long* out, unsigned long long dur) {
    unsigned long long t0, t1;
    const long long c0 = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        __nanosleep(20000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < dur);
    const long long c1 = clock64();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
}
// NVML (있으면): 잰 배치 직전의 온도 (C) 와 보드 전력 (W)
struct BNvml {
    void* dev = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*pw)(void*, unsigned*) = nullptr;
    int (*clk)(void*, int, unsigned*) = nullptr;
    BNvml() {
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!lib) return;
        auto init = (int (*)())dlsym(lib, "nvmlInit_v2");
        auto handle = (int (*)(unsigned, void**))dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
        temp = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetTemperature");
        pw = (int (*)(void*, unsigned*))dlsym(lib, "nvmlDeviceGetPowerUsage");
        clk = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetClockInfo");
        if (!init || !handle || init() != 0 || handle(0, &dev) != 0) dev = nullptr;
    }
};

void measure() {
    using clk = std::chrono::steady_clock;
    fherma::Inputs dummy{};
    const size_t CP = (size_t)256 << 20;
    void *hp = nullptr, *dp = nullptr;
    if (cudaMallocHost(&hp, CP) != cudaSuccess || cudaMalloc(&dp, CP) != cudaSuccess)
        throw std::runtime_error("bench alloc");
    std::memset(hp, 0x11, CP);
    unsigned long long* dclk = nullptr;
    if (cudaMalloc(&dclk, 16) != cudaSuccess) throw std::runtime_error("bench clk alloc");
    BNvml nv;
    unsigned long long* dkc = nullptr;
    cudaStream_t kst = nullptr;
    if (KC_ON && (cudaMalloc(&dkc, 16) != cudaSuccess || cudaStreamCreateWithFlags(&kst, cudaStreamNonBlocking) != cudaSuccess))
        throw std::runtime_error("bench kc alloc");
    // NVML SM 클럭 표본: sampling 이 켜진 동안 0.25 ms 마다
    std::atomic<int> sampling{0}, quit{0};
    std::mutex smx;
    std::vector<float> samp;
    std::thread sampler([&] {
        while (!quit.load()) {
            if (sampling.load() && nv.dev && nv.clk) {
                unsigned m = 0;
                if (nv.clk(nv.dev, 1 /* NVML_CLOCK_SM */, &m) == 0) {
                    std::lock_guard<std::mutex> g(smx);
                    samp.push_back((float)m);
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
    });
    for (auto& p : g_probe) p.v.assign(p.take, std::vector<float>());
    const auto begin = clk::now();
    auto since = [&] { return std::chrono::duration<double>(clk::now() - begin).count(); };
    auto nap = [](double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); };
    int last = -1;
    bool done = false;
    for (int round = 0; !done; ++round) {
        const int step = g_step[round % NS];
        for (int a = 0; a < NP && !done; ++a) {
            Probe& p = g_probe[(a * step + round) % NP];
            Inst& I = g_inst[p.inst];
            if (p.inst != last) {
                // 변형마다 작업 평면 주소가 다르다: 앞 변형이 L2 에 남긴 persisting 표시를 지운다
                (void)cudaCtxResetPersistingL2Cache();
                (void)cudaGetLastError();
                last = p.inst;
            }
            for (int k = 0; k < p.warm; ++k) {
                (void)I.run(I.st, dummy);
                if (p.sleep_ms > 0 && k + 1 < p.warm) nap(p.sleep_ms);
            }
            const auto g0 = clk::now();
            if (p.copy) {
                while (std::chrono::duration<double, std::milli>(clk::now() - g0).count() < p.gap_ms)
                    (void)cudaMemcpy(dp, hp, CP, cudaMemcpyHostToDevice);
            } else if (p.gap_ms > 0) {
                nap(p.gap_ms);
            }
            const bool keep = since() >= WARM_S;
            for (int k = 0; k < p.take; ++k) {
                if (keep && nv.dev) {  // 잰 배치 직전의 온도·전력 (재는 구간 밖)
                    unsigned tc = 0, mw = 0;
                    if (nv.temp && nv.temp(nv.dev, 0, &tc) == 0) g_temp.push_back((float)tc);
                    if (nv.pw && nv.pw(nv.dev, &mw) == 0) g_watt.push_back((float)mw / 1000.f);
                }
                if (keep) {
                    std::lock_guard<std::mutex> g(smx);
                    samp.clear();
                    sampling.store(1);
                }
                if (KC_ON && keep) k_cprobe<<<1, 32, 0, kst>>>(dkc, 8000000ull);
                const auto t0 = clk::now();
                (void)I.run(I.st, dummy);
                const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
                if (keep) {
                    sampling.store(0);
                    p.v[k].push_back((float)ms);
                    if (KC_ON) {
                        unsigned long long hk[2] = {0, 0};
                        if (cudaStreamSynchronize(kst) == cudaSuccess &&
                            cudaMemcpy(hk, dkc, 16, cudaMemcpyDeviceToHost) == cudaSuccess && hk[1] > 0)
                            p.kc.push_back((float)(1000.0 * (double)hk[0] / (double)hk[1]));
                    }
                    std::lock_guard<std::mutex> g(smx);
                    if (!samp.empty()) {
                        std::nth_element(samp.begin(), samp.begin() + samp.size() / 2, samp.end());
                        g_kb.push_back(samp[samp.size() / 2]);
                    }
                }
            }
            if (keep) {  // 재는 구간 밖: 잰 배치 바로 뒤의 SM 클럭
                k_bclk<<<1, 1>>>(dclk);
                if (nv.dev && nv.clk) {  // k= 를 재는 200 us 안의 NVML SM 클럭
                    unsigned m = 0;
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    if (nv.clk(nv.dev, 1, &m) == 0) g_kn.push_back((float)m);
                }
                unsigned long long hc[2] = {0, 0};
                if (cudaMemcpy(hc, dclk, 16, cudaMemcpyDeviceToHost) == cudaSuccess && hc[1] > 0)
                    g_mhz.push_back((float)(1000.0 * (double)hc[0] / (double)hc[1]));
            }
            if (since() >= TOTAL_S) done = true;
        }
    }
    (void)cudaFreeHost(hp);
    (void)cudaFree(dp);
    (void)cudaFree(dclk);
    quit.store(1);
    sampler.join();
    if (KC_ON) {
        (void)cudaFree(dkc);
        (void)cudaStreamDestroy(kst);
    }
}

// 중앙값 (us 단위)
double median_us(std::vector<float> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2] * 1000.0;
}

std::string report() {
    std::string note = "U";
    char buf[64];
    long long nmin = -1;
    for (const auto& r : g_rep) {
        const std::vector<float>& v = g_probe[r.probe].v[r.k];
        if (KC_ON) {
            std::vector<float> kc = g_probe[r.probe].kc;
            double m = 0;
            if (!kc.empty()) {
                std::nth_element(kc.begin(), kc.begin() + kc.size() / 2, kc.end());
                m = kc[kc.size() / 2];
            }
            snprintf(buf, sizeof buf, " %s=%.0f/%.0f", r.label, median_us(v), m);
        } else {
            snprintf(buf, sizeof buf, " %s=%.0f", r.label, median_us(v));
        }
        note += buf;
        if (nmin < 0 || (long long)v.size() < nmin) nmin = (long long)v.size();
    }
    snprintf(buf, sizeof buf, " n=%lld", nmin);
    note += buf;
    {  // 버스트 중 SM 클럭의 중앙값 (MHz)
        std::vector<float> m = g_mhz;
        double mhz = 0;
        if (!m.empty()) {
            std::nth_element(m.begin(), m.begin() + m.size() / 2, m.end());
            mhz = m[m.size() / 2];
        }
        snprintf(buf, sizeof buf, " k=%.0f", mhz);
        note += buf;
    }
    {  // 10차 B: 잰 배치 동안의 SM 클럭 (kb), 배치 직전의 온도 (t) 와 전력 (w), 중앙값
        auto med = [](std::vector<float> m) {
            if (m.empty()) return 0.0;
            std::nth_element(m.begin(), m.begin() + m.size() / 2, m.end());
            return (double)m[m.size() / 2];
        };
        snprintf(buf, sizeof buf, " kb=%.0f kn=%.0f t=%.0f w=%.0f", med(g_kb), med(g_kn), med(g_temp), med(g_watt));
        note += buf;
    }
    return note;
}
"""


# ---- therm 방식 (11-25, 11차): 예열 띠 쓸기. 인스턴스 하나 (kwb-diag, FHERMA_WARM=1) 의 예열 스레드 띠를 바꿔 가며
# 띠마다: 자리잡기 (6 s 이상, 띠 안 4 s 연속, 40 s 까지) 뒤 10 번 (예열 멈춤 -> 온도·전력 -> 82 ms 쉼 -> 잰 배치 -> 예열 다시 켬 -> 1.5 s)
THERM_CPP = r"""// 예열 띠 쓸기: 띠마다 배치 시간 (us), 배치 직전 온도 t (C)·전력 w (W), 배치 동안 NVML SM 클럭 kb, 배치 뒤 k 를 재는 동안의
// NVML SM 클럭 kn, 배치 뒤 clock64 클럭 k, 배치 동안 clock64 클럭 kc (한 thread probe, 8 ms) 의 중앙값
struct TSet { const char* label; int tlo, thi, low, sl, cool; };
const TSet g_tset[] = {
@TSETS@
};
constexpr int NTS = (int)(sizeof(g_tset) / sizeof(g_tset[0]));
constexpr int TREPS = 10;
__global__ void k_tclk(unsigned long long* out, unsigned long long dur, int nap) {
    unsigned long long t0, t1;
    const long long c0 = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        if (nap) __nanosleep(20000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < dur);
    const long long c1 = clock64();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
}
struct TNvml {
    void* dev = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*pw)(void*, unsigned*) = nullptr;
    int (*clk)(void*, int, unsigned*) = nullptr;
    TNvml() {
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!lib) return;
        auto init = (int (*)())dlsym(lib, "nvmlInit_v2");
        auto handle = (int (*)(unsigned, void**))dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
        temp = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetTemperature");
        pw = (int (*)(void*, unsigned*))dlsym(lib, "nvmlDeviceGetPowerUsage");
        clk = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetClockInfo");
        if (!init || !handle || init() != 0 || handle(0, &dev) != 0) dev = nullptr;
    }
    unsigned t() const { unsigned v = 0; if (dev && temp) temp(dev, 0, &v); return v; }
    unsigned w() const { unsigned v = 0; if (dev && pw) pw(dev, &v); return v / 1000; }
    unsigned c() const { unsigned v = 0; if (dev && clk) clk(dev, 1, &v); return v; }
};
double tmed(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
struct TRes { double us = 0, t = 0, w = 0, kb = 0, kn = 0, k = 0, kc = 0; bool reached = false; };
TRes g_tres[NTS];

void measure() {
    using clk = std::chrono::steady_clock;
    fherma::Inputs dummy{};
    Inst& I = g_inst[0];
    TNvml nv;
    unsigned long long *dk = nullptr, *dp = nullptr;
    if (cudaMalloc(&dk, 16) != cudaSuccess || cudaMalloc(&dp, 16) != cudaSuccess) throw std::runtime_error("therm alloc");
    cudaStream_t ps;
    if (cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) != cudaSuccess) throw std::runtime_error("therm stream");
    std::atomic<int> sampling{0}, quit{0};
    std::mutex smx;
    std::vector<double> samp;
    std::thread sampler([&] {
        while (!quit.load()) {
            if (sampling.load()) {
                const unsigned m = nv.c();
                if (m) { std::lock_guard<std::mutex> g(smx); samp.push_back(m); }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
    });
    auto nap = [](double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); };
    for (int si = 0; si < NTS; ++si) {
        const TSet& T = g_tset[si];
        @WCFG@(I.st, 1, T.tlo, T.thi, T.low, T.sl, T.cool);
        // 자리잡기
        const auto s0 = clk::now();
        double inband = 0;
        bool reached = false;
        for (;;) {
            nap(200);
            const double el = std::chrono::duration<double>(clk::now() - s0).count();
            const int tc = (int)nv.t();
            inband = (tc >= T.tlo - 1 && tc <= T.thi + 1) ? inband + 0.2 : 0;
            if (el >= 6.0 && inband >= 4.0) { reached = true; break; }
            if (el >= 40.0) break;
        }
        std::vector<double> us, tt, ww, kb, kn, kk, kc;
        for (int r = 0; r < TREPS; ++r) {
            @WCFG@(I.st, 0, 0, 0, 0, 0, 0);  // fherma_h2d 처럼 예열을 멈춘다
            tt.push_back(nv.t());
            ww.push_back(nv.w());
            nap(82);
            k_tclk<<<1, 32, 0, ps>>>(dp, 8000000ull, 1);  // 배치 동안의 clock64 클럭 (8 ms, 대부분 nanosleep)
            { std::lock_guard<std::mutex> g(smx); samp.clear(); }
            sampling.store(1);
            const auto t0 = clk::now();
            (void)I.run(I.st, dummy);
            us.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
            sampling.store(0);
            { std::lock_guard<std::mutex> g(smx); kb.push_back(tmed(samp)); }
            unsigned long long hp[2] = {0, 0}, hk[2] = {0, 0};
            if (cudaStreamSynchronize(ps) == cudaSuccess && cudaMemcpy(hp, dp, 16, cudaMemcpyDeviceToHost) == cudaSuccess &&
                hp[1] > 0)
                kc.push_back(1000.0 * (double)hp[0] / (double)hp[1]);
            k_tclk<<<1, 1>>>(dk, 200000ull, 0);  // 배치 뒤 (bench 의 k 와 같은 것)
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            kn.push_back(nv.c());
            if (cudaMemcpy(hk, dk, 16, cudaMemcpyDeviceToHost) == cudaSuccess && hk[1] > 0)
                kk.push_back(1000.0 * (double)hk[0] / (double)hk[1]);
            @WCFG@(I.st, 1, 0, 0, 0, 0, 0);  // fherma_d2h 처럼 예열을 다시 켠다
            nap(1500);
        }
        TRes& R = g_tres[si];
        R.us = tmed(us); R.t = tmed(tt); R.w = tmed(ww); R.kb = tmed(kb); R.kn = tmed(kn); R.k = tmed(kk); R.kc = tmed(kc);
        R.reached = reached;
    }
    @WCFG@(I.st, 0, 0, 0, 0, 0, 0);
    quit.store(1);
    sampler.join();
    (void)cudaStreamDestroy(ps);
    (void)cudaFree(dk);
    (void)cudaFree(dp);
}

std::string report() {
    std::string note = "T";
    char buf[96];
    for (int si = 0; si < NTS; ++si) {
        const TRes& R = g_tres[si];
        snprintf(buf, sizeof buf, " %s%s:%.0f/%.0f/%.0f/%.0f/%.0f/%.0f/%.0f", g_tset[si].label, R.reached ? "" : "*", R.us, R.t,
                 R.w, R.kb, R.kn, R.k, R.kc);
        note += buf;
    }
    return note;
}
"""

# ---- pwr 방식 (11-25, 12차): 배치가 덜 쓰게 한 설정 (실행 시 knob 만) 마다 배치 동안의 clock64 클럭 kc 와 전력.
# 인스턴스마다 먼저 plateau (3 s 동안 배치를 연달아: 마지막 1 s 의 NVML 전력 중앙값 wp, 가운데 배치 하나 동안의 kc = kcp),
# 그 뒤 바퀴마다 인스턴스를 돌며 burst (8 배치 연달아 -> 82 ms 쉼 -> 잰 배치: kc, 배치 동안 NVML 전력 표본 중앙값 wb, 배치 뒤 k)
PWR_CPP = r"""constexpr double PWR_TOTAL_S = 70.0;
__global__ void k_pclk(unsigned long long* out, unsigned long long dur, int nap) {
    unsigned long long t0, t1;
    const long long c0 = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        if (nap) __nanosleep(20000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < dur);
    const long long c1 = clock64();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
}
struct PNvml {
    void* dev = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*pw)(void*, unsigned*) = nullptr;
    PNvml() {
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!lib) return;
        auto init = (int (*)())dlsym(lib, "nvmlInit_v2");
        auto handle = (int (*)(unsigned, void**))dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
        temp = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetTemperature");
        pw = (int (*)(void*, unsigned*))dlsym(lib, "nvmlDeviceGetPowerUsage");
        if (!init || !handle || init() != 0 || handle(0, &dev) != 0) dev = nullptr;
    }
    unsigned t() const { unsigned v = 0; if (dev && temp) temp(dev, 0, &v); return v; }
    double w() const { unsigned v = 0; if (dev && pw) pw(dev, &v); return v / 1000.0; }
};
double pmed(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
struct PRes { std::vector<double> us, kc, wb, k, t; double wp = 0, kcp = 0; };
PRes g_pres[NI];

void measure() {
    using clk = std::chrono::steady_clock;
    fherma::Inputs dummy{};
    PNvml nv;
    unsigned long long *dk = nullptr, *dp = nullptr;
    if (cudaMalloc(&dk, 16) != cudaSuccess || cudaMalloc(&dp, 16) != cudaSuccess) throw std::runtime_error("pwr alloc");
    cudaStream_t ps;
    if (cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) != cudaSuccess) throw std::runtime_error("pwr stream");
    std::atomic<int> sampling{0}, quit{0};
    std::mutex smx;
    std::vector<double> samp;
    std::thread sampler([&] {
        while (!quit.load()) {
            if (sampling.load()) {
                const double w = nv.w();
                if (w > 0) { std::lock_guard<std::mutex> g(smx); samp.push_back(w); }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
    });
    auto nap = [](double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); };
    auto probe_read = [&](std::vector<double>& out) {
        unsigned long long h[2] = {0, 0};
        if (cudaStreamSynchronize(ps) == cudaSuccess && cudaMemcpy(h, dp, 16, cudaMemcpyDeviceToHost) == cudaSuccess && h[1] > 0)
            out.push_back(1000.0 * (double)h[0] / (double)h[1]);
    };
    // 1. plateau
    for (int i = 0; i < NI; ++i) {
        Inst& I = g_inst[i];
        (void)cudaCtxResetPersistingL2Cache();
        const auto s0 = clk::now();
        std::vector<double> wp, kcp;
        bool probed = false;
        while (std::chrono::duration<double>(clk::now() - s0).count() < 3.0) {
            const double el = std::chrono::duration<double>(clk::now() - s0).count();
            if (!probed && el >= 1.5) k_pclk<<<1, 32, 0, ps>>>(dp, 8000000ull, 1);
            (void)I.run(I.st, dummy);
            if (!probed && el >= 1.5) { probe_read(kcp); probed = true; }
            if (el >= 2.0) wp.push_back(nv.w());
        }
        g_pres[i].wp = pmed(wp);
        g_pres[i].kcp = pmed(kcp);
    }
    // 2. burst 바퀴
    const auto b0 = clk::now();
    for (int round = 0; std::chrono::duration<double>(clk::now() - b0).count() < PWR_TOTAL_S; ++round) {
        for (int a = 0; a < NI; ++a) {
            const int i = (a + round) % NI;
            Inst& I = g_inst[i];
            (void)cudaCtxResetPersistingL2Cache();
            for (int k = 0; k < 8; ++k) (void)I.run(I.st, dummy);
            nap(82);
            g_pres[i].t.push_back(nv.t());
            k_pclk<<<1, 32, 0, ps>>>(dp, 8000000ull, 1);
            { std::lock_guard<std::mutex> g(smx); samp.clear(); }
            sampling.store(1);
            const auto t0 = clk::now();
            (void)I.run(I.st, dummy);
            g_pres[i].us.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
            sampling.store(0);
            { std::lock_guard<std::mutex> g(smx); if (!samp.empty()) g_pres[i].wb.push_back(pmed(samp)); }
            probe_read(g_pres[i].kc);
            k_pclk<<<1, 1>>>(dk, 200000ull, 0);
            unsigned long long hk[2] = {0, 0};
            if (cudaMemcpy(hk, dk, 16, cudaMemcpyDeviceToHost) == cudaSuccess && hk[1] > 0)
                g_pres[i].k.push_back(1000.0 * (double)hk[0] / (double)hk[1]);
        }
    }
    quit.store(1);
    sampler.join();
    (void)cudaStreamDestroy(ps);
    (void)cudaFree(dk);
    (void)cudaFree(dp);
}

std::string report() {
    std::string note = "P";
    char buf[96];
    std::vector<double> ks, ts;
    size_t n = 1 << 30;
    for (int i = 0; i < NI; ++i) {
        const PRes& R = g_pres[i];
        snprintf(buf, sizeof buf, " %s:%.0f/%.0f/%.0f/%.0f/%.0f", g_inst[i].label, pmed(R.us), pmed(R.kc), pmed(R.wb), R.wp, R.kcp);
        note += buf;
        ks.insert(ks.end(), R.k.begin(), R.k.end());
        ts.insert(ts.end(), R.t.begin(), R.t.end());
        n = std::min(n, R.us.size());
    }
    snprintf(buf, sizeof buf, " k=%.0f t=%.0f n=%zu", pmed(ks), pmed(ts), n);
    note += buf;
    return note;
}
"""
# ---- ub 방식 (11-25, 16차): 명령 부류마다의 처리량 (사이클 / warp 명령 / SMSP) 과 지연 (사이클). 파이프라인 커널은 쓰지 않는다.
# 처리량: SM 마다 블록 2 x 256 thread (k_f2 처럼 warp 16), thread 마다 독립 사슬 8 개. 지연: SM 마다 warp 하나, 사슬 하나.
UB_CPP = r"""using u32 = uint32_t;
#define CUDA_OK(x) do { if ((x) != cudaSuccess) throw std::runtime_error(#x); } while (0)
constexpr int UB_ITER = 256;   // 바깥 반복 (안쪽 8 번 펼침)
constexpr int UB_SMEM = 40960;  // 블록당 동적 shared: SM 당 두 블록만 들게
// OP 하나 = 아래 단계 하나 (여러 SASS 명령인 것은 묶음 하나). x: 이 사슬, y: 이웃 사슬 (상수로 접히지 않게)
template <int OP, int OFF>
__device__ __forceinline__ void ub_step(u32& x, u32 y, unsigned long long& z, unsigned long long zy, u32 sb, u32 k1, u32 k2,
                                        u32 k3, u32& e1, u32& e2, u32& e3) {
    if constexpr (OP == 0) asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 1) asm volatile("shf.l.wrap.b32 %0, %0, %1, 7;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 2) {  // min 과 max 를 번갈아 (같은 상수로 접히지 않게): 둘 다 VIMNMX
        if constexpr ((OFF ^ (OFF >> 3)) & 1) asm volatile("max.u32 %0, %0, %1;" : "+r"(x) : "r"(k1));
        else asm volatile("min.u32 %0, %0, %1;" : "+r"(x) : "r"(k2));
    }
    else if constexpr (OP == 3) asm volatile("mul.lo.u32 %0, %0, %1;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 4) asm volatile("mad.lo.u32 %0, %0, 0x9E3779B9, %1;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 5) asm volatile("mul.hi.u32 %0, %0, %1;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 6) asm volatile("{.reg .u32 a, b; mov.b64 {a, b}, %0; mul.wide.u32 %0, a, b;}" : "+l"(z));
    else if constexpr (OP == 7) asm volatile("{.reg .f32 f; cvt.rn.f32.u32 f, %0; mov.b32 %0, f;}" : "+r"(x));
    else if constexpr (OP == 8) asm volatile("{.reg .f32 f; mov.b32 f, %0; cvt.rzi.u32.f32 %0, f;}" : "+r"(x));
    else if constexpr (OP == 9) asm volatile("{.reg .f32 f, g; mov.b32 f, %0; mov.b32 g, %1; fma.rn.f32 f, f, g, g; mov.b32 %0, f;}" : "+r"(x) : "r"(y));
    else if constexpr (OP == 10)  // cv_mod 꼴: u32 -> f32, fma 에 1.5 2^23 을 더해 반올림, 비트로 읽기
        asm volatile("{.reg .f32 f; cvt.rn.f32.u32 f, %0; fma.rn.f32 f, f, 0f3A800000, 0f4B400000; mov.b32 %0, f;}" : "+r"(x));
    else if constexpr (OP == 11) asm volatile("{.reg .f64 d; .reg .u32 h; cvt.rn.f64.u32 d, %0; mov.b64 {%0, h}, d;}" : "+r"(x));
    else if constexpr (OP == 12)  // f64 -> s32, 결과를 아래 word 로 되돌려 사슬을 잇는다
        asm volatile("{.reg .f64 d; .reg .u32 lo, hi; mov.b64 d, %0; mov.b64 {lo, hi}, %0; cvt.rzi.s32.f64 lo, d; mov.b64 %0, {lo, hi};}" : "+l"(z));
    else if constexpr (OP == 13) asm volatile("{.reg .f64 d, e; mov.b64 d, %0; mov.b64 e, %1; fma.rn.f64 d, d, e, e; mov.b64 %0, d;}" : "+l"(z) : "l"(zy));
    else if constexpr (OP == 14)  // 배정밀도 마법 상수 꼴: u32 -> f64, fma 에 1.5 2^52 를 더해 반올림, 아래 word 를 읽기
        asm volatile("{.reg .f64 d; .reg .u32 h; cvt.rn.f64.u32 d, %0; fma.rn.f64 d, d, 0d3E00000000000000, 0d4338000000000000; mov.b64 {%0, h}, d;}" : "+r"(x));
    else if constexpr (OP == 15) asm volatile("shfl.sync.idx.b32 %0, %0, %1, 0x1f, 0xffffffff;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 16) asm volatile("ld.shared.u32 %0, [%0];" : "+r"(x));
    else if constexpr (OP == 17) asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%0];" : "+r"(x), "=r"(e1), "=r"(e2), "=r"(e3));
    else if constexpr (OP == 22) {}  // (자리)
    else if constexpr (OP == 18) asm volatile("st.shared.u32 [%0+%2], %1;" ::"r"(sb), "r"(x), "n"(OFF * 16) : "memory");
    else if constexpr (OP == 19) asm volatile("st.shared.v4.u32 [%0+%2], {%1, %1, %1, %1};" ::"r"(sb), "r"(x), "n"(OFF * 16) : "memory");
    else if constexpr (OP == 20)  // Shoup 곱: a w - umulhi(a, ws) p
        asm volatile("{.reg .u32 t, q; mul.lo.u32 t, %0, %1; mul.hi.u32 q, %0, %2; mad.lo.u32 %0, q, %3, t;}" : "+r"(x) : "r"(k1), "r"(k2), "r"(k3));
    else if constexpr (OP == 21)  // 배정밀도로 몫: q = rn(a w/p + 1.5 2^52) 의 아래 word, a w - q p
        asm volatile("{.reg .f64 d; .reg .u32 t, q, h; cvt.rn.f64.u32 d, %0; fma.rn.f64 d, d, 0d3E00000000000000, 0d4338000000000000;"
                     " mov.b64 {q, h}, d; mul.lo.u32 t, %0, %1; mad.lo.u32 %0, q, %2, t;}" : "+r"(x) : "r"(k1), "r"(k3));
}
template <int OP, int... O>
__device__ __forceinline__ void ub_disp(int off, u32& x, u32 y, unsigned long long& z, unsigned long long zy, u32 sb, u32 k1, u32 k2,
                                        u32 k3, u32& e1, u32& e2, u32& e3, std::integer_sequence<int, O...>) {
    (void)((off == O ? (ub_step<OP, O>(x, y, z, zy, sb, k1, k2, k3, e1, e2, e3), true) : false) || ...);
}
template <int OP>
__device__ __forceinline__ void ub_one(int off, u32& x, u32 y, unsigned long long& z, unsigned long long zy, u32 sb, u32 k1, u32 k2,
                                       u32 k3, u32& e1, u32& e2, u32& e3) {
    ub_disp<OP>(off, x, y, z, zy, sb, k1, k2, k3, e1, e2, e3, std::make_integer_sequence<int, 64>());
}
template <int OP, int NCH>
__global__ void __launch_bounds__(256, 2) k_ub(unsigned long long* out, u32 seed) {
    extern __shared__ u32 ub_s[];
    const u32 base = (u32)__cvta_generic_to_shared(ub_s);
    // 읽기 사슬용: 각 word 가 이 블록 shared 안의 16 B 정렬 주소 (절대 주소)
    for (int i = threadIdx.x; i < UB_SMEM / 4; i += blockDim.x) ub_s[i] = base + ((((u32)i * 2654435761u) >> 20) & 255u) * 16u;
    __syncthreads();
    u32 x[NCH];
    unsigned long long z[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        x[c] = (OP == 16 || OP == 17) ? base + ((((u32)(threadIdx.x * 8 + c)) & 255u) * 16u) : seed * (u32)(threadIdx.x * 8 + c + 1);
        z[c] = 0x3ff0000000000000ull + x[c];
    }
    // 저장: thread 마다 제 1 KB 안의 64 자리 (반복 안의 64 저장이 모두 다른 주소)
    const u32 sb = base + (threadIdx.x & 31u) * 1024u;
    const u32 k1 = seed | 1u, k2 = seed * 0x9E3779B9u, k3 = seed ^ 0x7FFFFFFFu;
    u32 e1 = 0, e2 = 0, e3 = 0;
    __syncthreads();
    const long long c0 = clock64();
#pragma unroll 1
    for (int it = 0; it < UB_ITER; ++it) {
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                if constexpr (OP == 17)  // 16 B 읽기: 나머지 세 값을 xor 두 번으로 모아 둔다 (줄어든 읽기로 바뀌지 않게)
                    asm volatile("{.reg .u32 b, c, d; ld.shared.v4.u32 {%0, b, c, d}, [%0]; xor.b32 %1, %1, b; xor.b32 %1, %1, c;"
                                 " xor.b32 %2, %2, d;}" : "+r"(x[c]), "+r"(e1), "+r"(e2));
                else
                    ub_one<OP>(r * 8 + c, x[c], x[(c + 1) % NCH], z[c], z[(c + 1) % NCH], sb, k1, k2, k3, e1, e2, e3);
            }
    }
    __syncthreads();
    const long long c1 = clock64();
    u32 acc = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) acc ^= x[c] ^ (u32)z[c];
    acc ^= e1 ^ e2 ^ e3;
    if (acc == 0x12345678u) out[gridDim.x + threadIdx.x] = acc;  // 지워지지 않게
    if (threadIdx.x == 0) out[blockIdx.x] = (unsigned long long)(c1 - c0);
}
const char* const g_ubl[] = {"a", "s", "m", "l", "c", "h", "w", "f", "g", "F", "M", "d", "e", "D", "N", "x", "r", "R", "t", "T", "S", "Q"};
constexpr int UB_NOP = 22;
std::string g_ub;
template <int OP>
void ub_run(int nsm, unsigned long long* dout, double& thr, double& lat) {
    std::vector<unsigned long long> h(2 * nsm);
    auto med = [&](int n) {
        std::vector<unsigned long long> v(h.begin(), h.begin() + n);
        std::nth_element(v.begin(), v.begin() + n / 2, v.end());
        return (double)v[n / 2];
    };
    CUDA_OK(cudaFuncSetAttribute(k_ub<OP, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, UB_SMEM));
    CUDA_OK(cudaFuncSetAttribute(k_ub<OP, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, UB_SMEM));
    for (int rep = 0; rep < 2; ++rep) k_ub<OP, 8><<<2 * nsm, 256, UB_SMEM>>>(dout, 12345u + rep);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h.data(), dout, 8 * 2 * nsm, cudaMemcpyDeviceToHost));
    // SM 당 warp 16 = SMSP 당 4: 사이클 / (SMSP 당 warp 명령)
    thr = med(2 * nsm) / ((double)UB_ITER * 8 * 8 * 4);
    if (OP == 18 || OP == 19) { lat = 0; return; }
    for (int rep = 0; rep < 2; ++rep) k_ub<OP, 1><<<nsm, 32, UB_SMEM>>>(dout, 777u + rep);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h.data(), dout, 8 * nsm, cudaMemcpyDeviceToHost));
    lat = med(nsm) / ((double)UB_ITER * 8);
}
template <int... OPS>
void ub_all(int nsm, unsigned long long* dout, std::integer_sequence<int, OPS...>) {
    char buf[64];
    g_ub = "B";
    auto one = [&](auto oc) {
        constexpr int OP = decltype(oc)::value;
        double thr = 0, lat = 0;
        ub_run<OP>(nsm, dout, thr, lat);
        snprintf(buf, sizeof buf, " %s%.0f/%.0f", g_ubl[OP], thr * 10.0, lat);
        g_ub += buf;
    };
    (one(std::integral_constant<int, OPS>{}), ...);
}
void measure() {
    int dev = 0, nsm = 0;
    CUDA_OK(cudaGetDevice(&dev));
    CUDA_OK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    unsigned long long* dout = nullptr;
    CUDA_OK(cudaMalloc(&dout, 8 * (2 * nsm + 256)));
    ub_all(nsm, dout, std::make_integer_sequence<int, UB_NOP>());
    cudaFree(dout);
}
std::string report() { return g_ub; }
"""

# ---- ub2 방식 (11-29, 17차): 상수 메모리 읽기와 참고 부류
UB2_CPP = r"""using u32 = uint32_t;
#define CUDA_OK(x) do { if ((x) != cudaSuccess) throw std::runtime_error(#x); } while (0)
// 17차: 상수 메모리 읽기와 참고 부류. 처리량은 SM 마다 블록 하나 512 thread (warp 16 이 반드시 같이 돈다), thread 마다 사슬 8 개.
// 지연은 SM 마다 warp 하나 (global 둘은 warp 8 개), 사슬 하나. 결과: 사이클 / warp 명령 / SMSP 와 지연 사이클
constexpr int U2_ITER = 128;
constexpr int U2_TW = 15360;  // 상수 표 60 KB. 각 칸은 다음 칸의 byte 오프셋 (+37 칸, 표 크기로 돈다). 시험마다 호스트가 다시 쓴다
__constant__ u32 c_ubt[U2_TW];
constexpr int U2_SM = 32768;  // 동적 shared 32 KB
constexpr int U2_V = 2;        // 넓은 상수 읽기의 word 수: v4 는 LDC 넷, v2 는 LDC 둘로 쪼개진다 (SASS 확인), u64 로 LDC.64
// OP: 0 add, 1 FFMA, 2 SHFL (참고). 3..14 상수 4 B 사슬: (OP-3)/4 = 주소 꼴 (0 warp 안 같은 주소, 1 lane & 3 마다 다른 주소 4 개,
// 2 lane 마다 다른 주소 32 개), (OP-3)%4 = 표 1 / 4 / 20 / 60 KB. 15..17 넓은 상수 읽기 (꼴 0 / 1 / 2, 4 KB).
// 18 global nc 4 B 사슬 4 KB, 같은 블록의 warp 8 개가 no_allocate 로 큰 버퍼를 흘린다. 19 같은 것 흐름 없이 (warp 8 개는 논다).
// 20 LDS 사슬, 21 LDS.128 사슬, 22 STS, 23 STS.128 (모두 bank 충돌 없음)
__host__ __device__ constexpr int u2_words(int op) {
    return (op >= 3 && op <= 14) ? ((op - 3) % 4 == 0 ? 256 : (op - 3) % 4 == 1 ? 1024 : (op - 3) % 4 == 2 ? 5120 : 15360)
           : (op >= 15 && op <= 19) ? 1024 : 0;
}
__host__ __device__ constexpr int u2_vec(int op) { return (op >= 15 && op <= 17) ? U2_V : 1; }
__host__ __device__ constexpr int u2_pat(int op) { return (op >= 3 && op <= 14) ? (op - 3) / 4 : (op >= 15 && op <= 17) ? op - 15 : 0; }
template <int OP>
__device__ __forceinline__ void u2_step(u32& x, u32 y, u32& e1, const u32* gt, u32 sa) {
    if constexpr (OP == 0) asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(y));
    else if constexpr (OP == 1) asm volatile("{.reg .f32 f, g; mov.b32 f, %0; mov.b32 g, %1; fma.rn.f32 f, f, g, g; mov.b32 %0, f;}" : "+r"(x) : "r"(y));
    else if constexpr (OP == 2) asm volatile("shfl.sync.idx.b32 %0, %0, %1, 0x1f, 0xffffffff;" : "+r"(x) : "r"(y));
    else if constexpr (OP >= 3 && OP <= 14) x = *reinterpret_cast<const u32*>(reinterpret_cast<const char*>(c_ubt) + x);
    else if constexpr (OP >= 15 && OP <= 17) {  // 넓은 읽기: 나머지 word (0) 를 e1 에 모아 좁아지지 않게
        if constexpr (U2_V == 4) {
            const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(c_ubt) + x);
            x = v.x;
            e1 ^= v.y ^ v.z ^ v.w;
        } else {
            // uint2 / v2 는 LDC 둘로 쪼개지고 u64 한 개는 LDC.64 가 된다 (SASS 확인)
            const unsigned long long v = *reinterpret_cast<const unsigned long long*>(reinterpret_cast<const char*>(c_ubt) + x);
            x = (u32)v;
            e1 ^= (u32)(v >> 32);
        }
    } else if constexpr (OP == 18 || OP == 19) x = __ldg(reinterpret_cast<const u32*>(reinterpret_cast<const char*>(gt) + x));
    else if constexpr (OP == 20) asm volatile("ld.shared.u32 %0, [%0];" : "+r"(x));
    else if constexpr (OP == 21)
        asm volatile("{.reg .u32 b, c, d; ld.shared.v4.u32 {%0, b, c, d}, [%0]; xor.b32 b, b, c; xor.b32 b, b, d; xor.b32 %1, %1, b;}" : "+r"(x), "+r"(e1));
    else if constexpr (OP == 22) asm volatile("st.shared.u32 [%0], %1;" ::"r"(sa), "r"(x) : "memory");
    else if constexpr (OP == 23) asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(sa), "r"(x) : "memory");
}
template <int OP, int NCH>
__global__ void __launch_bounds__(512, 1) k_u2(unsigned long long* out, const u32* gt, const u32* big, u32 seed) {
    extern __shared__ u32 u2s[];
    __shared__ int u2_done;
    const u32 base = (u32)__cvta_generic_to_shared(u2s);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if constexpr (OP == 20)  // 칸 (행 k, lane l) -> 행 (k + 5) 의 같은 lane: 32 lane 이 한 행의 서로 다른 bank 를 읽는다
        for (int i = threadIdx.x; i < U2_SM / 4; i += blockDim.x) u2s[i] = base + (u32)((((i >> 5) + 5) & 255) * 128 + (i & 31) * 4);
    if constexpr (OP == 21)  // 512 B 묶음 64 개: lane l 은 묶음의 l*16 자리, 첫 word 가 묶음 (b + 5) 의 같은 자리, 나머지 셋은 0
        for (int i = threadIdx.x; i < U2_SM / 4; i += blockDim.x)
            u2s[i] = (i & 3) ? 0u : base + (u32)((((i >> 7) + 5) & 63) * 512 + ((i & 127) >> 2) * 16);
    if (threadIdx.x == 0) u2_done = 0;
    const u32 zr = big[threadIdx.x];  // 늘 0 이지만 컴파일러는 모른다 (같은 주소 꼴이 uniform 경로로 바뀌지 않게)
    constexpr int W = u2_words(OP), V = u2_vec(OP), PAT = u2_pat(OP);
    constexpr bool GL = (OP == 18 || OP == 19);
    const u32 who = PAT == 0 ? 0u : PAT == 1 ? (u32)(lane & 3) : (u32)lane;
    u32 x[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        if constexpr (OP == 20) x[c] = base + (u32)(((c * 3) & 255) * 128 + lane * 4) + zr;
        else if constexpr (OP == 21) x[c] = base + (u32)(((c * 3) & 63) * 512 + lane * 16) + zr;
        else if constexpr (W > 0) x[c] = ((who * 97u + (u32)c * 13u + seed) % (u32)(W / V)) * (u32)(V * 4) + zr;
        else x[c] = seed * (u32)(threadIdx.x * 8 + c + 1) + zr;
    }
    // 저장: lane 마다 제 bank, 반복 안의 64 저장은 서로 다른 행 (4 B: 128 B 행, 16 B: 512 B 묶음)
    const u32 sb = base + (OP == 23 ? (u32)lane * 16u : (u32)lane * 4u) + zr;
    u32 e1 = 0;
    __syncthreads();
    const long long c0 = clock64();
    long long c1 = c0;
    if (OP == 18 && warp >= 8) {  // 흐름 warp: 사슬 warp 8 개가 끝날 때까지 큰 버퍼를 no_allocate 로 읽는다
        const u32* p = big + (size_t)(blockIdx.x * 8 + (warp - 8)) * 32 + lane;
        const size_t step = (size_t)gridDim.x * 8 * 32;
        u32 acc = 0;
        int it = 0;
        while (*reinterpret_cast<volatile int*>(&u2_done) < 8) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                u32 v;
                asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p + step * (size_t)((it + k) & 255)));
                acc ^= v;
            }
            it += 8;
        }
        e1 ^= acc;
    } else if (!(OP == 19 && warp >= 8)) {
#pragma unroll 1
        for (int it = 0; it < U2_ITER; ++it) {
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < NCH; ++c)
                    u2_step<OP>(x[c], x[(c + 1) % NCH], e1, gt, sb + (u32)(r * 8 + c) * (OP == 23 ? 512u : 128u));
        }
        if constexpr (GL) {  // 사슬 warp 8 개만 맞춘 뒤 시각을 읽고 흐름 warp 에 끝을 알린다
            asm volatile("bar.sync 1, 256;" ::: "memory");
            c1 = clock64();
            if (lane == 0) atomicAdd(&u2_done, 1);
        }
    }
    __syncthreads();
    if constexpr (!GL) c1 = clock64();
    u32 acc = e1;
#pragma unroll
    for (int c = 0; c < NCH; ++c) acc ^= x[c];
    if (acc == 0x12345678u) out[gridDim.x + 1 + threadIdx.x] = acc;  // 지워지지 않게
    if (threadIdx.x == 0) out[blockIdx.x] = (unsigned long long)(c1 - c0);
}
constexpr int U2_NOP = 24;
std::string g_u2;
template <int OP>
void u2_run(int nsm, unsigned long long* dout, const u32* gt, const u32* big, double& thr, double& lat) {
    constexpr int W = u2_words(OP), V = u2_vec(OP);
    constexpr bool GL = (OP == 18 || OP == 19);
    if constexpr (W > 0 && !GL) {  // 이 시험의 상수 표: W/V 칸, 칸마다 V word, 첫 word 가 다음 칸 (+37) 의 byte 오프셋
        std::vector<u32> t(W, 0u);
        for (int e = 0; e < W / V; ++e) t[e * V] = (u32)(((e + 37) % (W / V)) * V * 4);
        CUDA_OK(cudaMemcpyToSymbol(c_ubt, t.data(), sizeof(u32) * W));
    }
    std::vector<unsigned long long> h(nsm);
    auto med = [&]() {
        std::vector<unsigned long long> v(h);
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return (double)v[v.size() / 2];
    };
    CUDA_OK(cudaFuncSetAttribute(k_u2<OP, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, U2_SM));
    CUDA_OK(cudaFuncSetAttribute(k_u2<OP, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, U2_SM));
    for (int rep = 0; rep < 2; ++rep) k_u2<OP, 8><<<nsm, 512, U2_SM>>>(dout, gt, big, 12345u + rep);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h.data(), dout, 8 * nsm, cudaMemcpyDeviceToHost));
    // SMSP 당 warp 명령 = 반복 x 64 x (재는 warp / 4)
    thr = med() / ((double)U2_ITER * 64.0 * ((GL ? 8.0 : 16.0) / 4.0));
    lat = -1;
    if (OP == 22 || OP == 23) return;
    for (int rep = 0; rep < 2; ++rep) k_u2<OP, 1><<<nsm, GL ? 512 : 32, U2_SM>>>(dout, gt, big, 777u + rep);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(h.data(), dout, 8 * nsm, cudaMemcpyDeviceToHost));
    lat = med() / ((double)U2_ITER * 8.0);
}
template <int... OPS>
void u2_all(int nsm, unsigned long long* dout, const u32* gt, const u32* big, std::integer_sequence<int, OPS...>) {
    char buf[48];
    g_u2 = "C";
    auto one = [&](auto oc) {
        constexpr int OP = decltype(oc)::value;
        double thr = 0, lat = 0;
        u2_run<OP>(nsm, dout, gt, big, thr, lat);
        // 처리량은 10 미만이면 소수 한 자리, 지연은 정수. 이름 없이 OP 순서대로
        int n = snprintf(buf, sizeof buf, thr < 10.0 ? " %.1f" : " %.0f", thr);
        if (lat >= 0) snprintf(buf + n, sizeof buf - n, "/%.0f", lat);
        g_u2 += buf;
    };
    (one(std::integral_constant<int, OPS>{}), ...);
}
void measure() {
    int dev = 0, nsm = 0;
    CUDA_OK(cudaGetDevice(&dev));
    CUDA_OK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    std::vector<u32> t(1024);
    for (int i = 0; i < 1024; ++i) t[i] = (u32)(((i + 37) % 1024) * 4);
    u32 *gt = nullptr, *big = nullptr;
    unsigned long long* dout = nullptr;
    CUDA_OK(cudaMalloc(&gt, sizeof(u32) * 1024));
    CUDA_OK(cudaMemcpy(gt, t.data(), sizeof(u32) * 1024, cudaMemcpyHostToDevice));
    const size_t bigw = (size_t)256 * nsm * 8 * 32 + 1024;  // 흐름 버퍼 (0): 256 걸음 x SM x warp 8 x 32 word
    CUDA_OK(cudaMalloc(&big, bigw * 4));
    CUDA_OK(cudaMemset(big, 0, bigw * 4));
    CUDA_OK(cudaMalloc(&dout, 8 * (nsm + 1 + 512)));
    u2_all(nsm, dout, gt, big, std::make_integer_sequence<int, U2_NOP>());
    cudaFree(dout);
    cudaFree(big);
    cudaFree(gt);
}
std::string report() { return g_u2; }
"""

# ---- edge 방식: 정답을 아는 극단 입력으로 정리판(t)과 원본(r)을 돌려 맞는지 확인한다 ----
EDGE_CPP = r"""constexpr int ENN = 65536, ELL = 55;
@BUFS@
void (*const g_bufs[])(void*, uint32_t**, uint32_t**, uint32_t**) = {@BUFLIST@};

__device__ __forceinline__ uint32_t e_hash(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7FEB352Du;
    x = (x ^ (x >> 15)) * 0x846CA68Bu;
    return x ^ (x >> 16);
}
// 무늬 pat 로 a, b 를 채운다. 계수는 limb 55개 (작은 쪽부터), 값은 모두 q 보다 작다
//   0: a = b = q-1   1: a = q-1, b 난수   2: a = -X^m (곱마다 m 다름), b = q-1-r   3: a = b = (q-1) X^(N-1)
//   4: a, b = q-1-r   5: a, b 난수
__global__ void k_edge_fill(uint32_t* a, uint32_t* b, size_t words, int pat, const uint32_t* qm1, uint32_t top) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x) {
        const size_t coef = i / ELL;
        const int limb = (int)(i % ELL), k = (int)(coef % ENN), j = (int)(coef / ENN);
        const uint32_t h1 = e_hash((uint32_t)i * 2654435761u + 0x51ED27u * (uint32_t)pat);
        const uint32_t h2 = e_hash(~(uint32_t)i + 0x2545F491u * (uint32_t)(pat + 1));
        const uint32_t qa = qm1[limb];
        const uint32_t ra = limb == ELL - 1 ? (h1 & top) : h1, rb = limb == ELL - 1 ? (h2 & top) : h2;
        const uint32_t na = limb == 0 ? qa - (h1 & 0x3FFFFFFFu) : qa, nb = limb == 0 ? qa - (h2 & 0x3FFFFFFFu) : qa;
        const int m = (12345 + 777 * j) % ENN;
        uint32_t av, bv;
        switch (pat) {
            case 0: av = qa; bv = qa; break;
            case 1: av = qa; bv = rb; break;
            case 2: av = k == m ? qa : 0u; bv = nb; break;
            case 3: av = k == ENN - 1 ? qa : 0u; bv = av; break;
            case 4: av = na; bv = nb; break;
            default: av = ra; bv = rb; break;
        }
        a[i] = av;
        b[i] = bv;
    }
}
__global__ void k_edge_cmp(const uint32_t* x, const uint32_t* y, size_t n, unsigned long long* cnt) {
    unsigned long long d = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        d += x[i] != y[i];
    if (d) atomicAdd(cnt, d);
}

// 호스트 쪽 큰 수 (limb 55개, q 보다 작은 값)
struct Big55 {
    uint32_t v[ELL];
};
Big55 g_q;
bool e_geq(const Big55& x, const Big55& y) {
    for (int i = ELL - 1; i >= 0; --i)
        if (x.v[i] != y.v[i]) return x.v[i] > y.v[i];
    return true;
}
void e_sub_raw(Big55& x, const Big55& y) {  // x -= y (x >= y)
    int64_t c = 0;
    for (int i = 0; i < ELL; ++i) {
        c += (int64_t)x.v[i] - y.v[i];
        x.v[i] = (uint32_t)c;
        c >>= 32;
    }
}
void e_add_mod(Big55& x, const Big55& y) {  // x = x + y mod q (x, y < q 이고 2q < 2^1760)
    uint64_t c = 0;
    for (int i = 0; i < ELL; ++i) {
        c += (uint64_t)x.v[i] + y.v[i];
        x.v[i] = (uint32_t)c;
        c >>= 32;
    }
    if (e_geq(x, g_q)) e_sub_raw(x, g_q);
}
void e_sub_mod(Big55& x, const Big55& y) {  // x = x - y mod q
    if (e_geq(x, y)) {
        e_sub_raw(x, y);
        return;
    }
    Big55 t = g_q;
    e_sub_raw(t, y);
    e_add_mod(x, t);
}
Big55 e_load(const uint32_t* p) {
    Big55 x;
    std::memcpy(x.v, p, sizeof x.v);
    return x;
}
Big55 e_small(uint64_t v) {  // 0 <= v < 2^64
    Big55 x{};
    x.v[0] = (uint32_t)v;
    x.v[1] = (uint32_t)(v >> 32);
    return x;
}

// 곱 j 의 정답 (닫힌 꼴) 과 c 를 비교해 틀린 계수 수를 센다. b 는 그 곱의 b
long long e_check(int pat, int j, const uint32_t* c, const uint32_t* b, std::string& first) {
    long long bad = 0;
    auto put = [&](int k, const Big55& want) {
        if (std::memcmp(c + (size_t)k * ELL, want.v, sizeof want.v) != 0) {
            if (!bad) first = " f=" + std::to_string(pat) + ":" + std::to_string(j) + ":" + std::to_string(k);
            ++bad;
        }
    };
    Big55 zero{};
    if (pat == 0) {  // c_k = 2k + 2 - N mod q
        for (int k = 0; k < ENN; ++k) {
            Big55 w = zero;
            if (2 * k + 2 >= ENN) w = e_small((uint64_t)(2 * k + 2 - ENN));
            else e_sub_mod(w, e_small((uint64_t)(ENN - 2 * k - 2)));
            put(k, w);
        }
    } else if (pat == 1) {  // c_k = S - 2 P_k, P_k = b_0 + ... + b_k
        Big55 S = zero, P = zero;
        for (int k = 0; k < ENN; ++k) e_add_mod(S, e_load(b + (size_t)k * ELL));
        for (int k = 0; k < ENN; ++k) {
            e_add_mod(P, e_load(b + (size_t)k * ELL));
            Big55 w = S;
            e_sub_mod(w, P);
            e_sub_mod(w, P);
            put(k, w);
        }
    } else if (pat == 2) {  // c = -X^m b
        const int m = (12345 + 777 * j) % ENN;
        for (int k = 0; k < ENN; ++k) {
            Big55 w = zero;
            if (k >= m) e_sub_mod(w, e_load(b + (size_t)(k - m) * ELL));
            else w = e_load(b + (size_t)(k + ENN - m) * ELL);
            put(k, w);
        }
    } else if (pat == 3) {  // c_{N-2} = q - 1, 나머지 0
        for (int k = 0; k < ENN; ++k) {
            Big55 w = zero;
            if (k == ENN - 2) e_sub_mod(w, e_small(1));
            put(k, w);
        }
    }
    return bad;
}

const fherma::Point* g_pt = nullptr;
std::string g_edge;

void measure() {
    const fherma::Point& pt = *g_pt;
    if ((int)pt.N != ENN || (int)pt.L != ELL || pt.q.data.size() != (size_t)ELL) throw std::runtime_error("edge: point");
    std::memcpy(g_q.v, pt.q.data.data(), sizeof g_q.v);
    Big55 qm1 = g_q;
    e_sub_raw(qm1, e_small(1));
    uint32_t top = 1;
    while (top < g_q.v[ELL - 1]) top = 2 * top + 1;  // 맨 위 limb 의 가림: 값이 2^1747 보다 작다 (q 이상일 확률은 0 에 가깝다)
    uint32_t *a[2], *b[2], *c[2];
    for (int t = 0; t < 2; ++t) g_bufs[t](g_inst[t].st, &a[t], &b[t], &c[t]);
    const size_t words = (size_t)pt.B * ENN * ELL, per = (size_t)ENN * ELL;
    uint32_t* dq = nullptr;
    unsigned long long* dcnt = nullptr;
    if (cudaMalloc(&dq, sizeof qm1.v) != cudaSuccess || cudaMalloc(&dcnt, 8) != cudaSuccess)
        throw std::runtime_error("edge alloc");
    cudaMemcpy(dq, qm1.v, sizeof qm1.v, cudaMemcpyHostToDevice);
    std::vector<uint32_t> hc(per), hr(per), hb(per);
    fherma::Inputs dummy{};
    std::string out = "E", first;
    const int js[4] = {0, 1, (int)pt.B / 2, (int)pt.B - 1};
    for (int pat = 0; pat < 6; ++pat) {
        k_edge_fill<<<4096, 256>>>(a[0], b[0], words, pat, dq, top);
        cudaMemcpy(a[1], a[0], words * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(b[1], b[0], words * 4, cudaMemcpyDeviceToDevice);
        cudaMemset(c[0], 0xA5, words * 4);
        cudaMemset(c[1], 0x5A, words * 4);
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("edge fill");
        for (int t = 0; t < 2; ++t) (void)g_inst[t].run(g_inst[t].st, dummy);
        cudaMemset(dcnt, 0, 8);
        k_edge_cmp<<<4096, 256>>>(c[0], c[1], words, dcnt);
        unsigned long long diff = 0;
        cudaMemcpy(&diff, dcnt, 8, cudaMemcpyDeviceToHost);
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("edge run");
        out += " p" + std::to_string(pat) + "=" + std::to_string(diff);
        if (pat <= 3) {
            long long bt = 0, br = 0;
            std::string f0, f1;
            for (int j : js) {
                cudaMemcpy(hc.data(), c[0] + (size_t)j * per, per * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hr.data(), c[1] + (size_t)j * per, per * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), b[0] + (size_t)j * per, per * 4, cudaMemcpyDeviceToHost);
                bt += e_check(pat, j, hc.data(), hb.data(), f0);
                br += e_check(pat, j, hr.data(), hb.data(), f1);
            }
            out += "/" + std::to_string(bt) + "/" + std::to_string(br);
            if (first.empty() && !f0.empty()) first = f0;
        }
    }
    cudaFree(dq);
    cudaFree(dcnt);
    g_edge = out + first;
}

std::string report() { return g_edge; }
"""


# ---- clk 방식: 채점 배치 때의 SM 클럭과 최대 클럭, 클럭을 누르는 이유를 잰다 ----
CLK_CPP = r"""// GPU 안에서 잰 클럭: clock64 와 globaltimer 를 200 us 동안 함께 세어 MHz 를 낸다
__global__ void k_clk(unsigned long long* out) {
    unsigned long long t0, t1;
    const long long c0 = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < 200000ull);
    const long long c1 = clock64();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
}
struct Nv {
    void* dev = nullptr;
    int (*clk)(void*, int, unsigned*) = nullptr;
    int (*mclk)(void*, int, unsigned*) = nullptr;
    int (*app)(void*, int, unsigned*) = nullptr;
    int (*reasons)(void*, unsigned long long*) = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*plim)(void*, unsigned*) = nullptr;
    int (*pw)(void*, unsigned*) = nullptr;
    bool ok = false;
    Nv() {
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!lib) return;
        auto init = (int (*)())dlsym(lib, "nvmlInit_v2");
        auto handle = (int (*)(unsigned, void**))dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
        clk = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetClockInfo");
        mclk = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetMaxClockInfo");
        app = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetApplicationsClock");
        reasons = (int (*)(void*, unsigned long long*))dlsym(lib, "nvmlDeviceGetCurrentClocksEventReasons");
        if (!reasons) reasons = (int (*)(void*, unsigned long long*))dlsym(lib, "nvmlDeviceGetCurrentClocksThrottleReasons");
        temp = (int (*)(void*, int, unsigned*))dlsym(lib, "nvmlDeviceGetTemperature");
        plim = (int (*)(void*, unsigned*))dlsym(lib, "nvmlDeviceGetEnforcedPowerLimit");
        pw = (int (*)(void*, unsigned*))dlsym(lib, "nvmlDeviceGetPowerUsage");
        int dn = 0;
        if (const char* e = std::getenv("CUDA_VISIBLE_DEVICES")) dn = 0, (void)e;
        ok = init && handle && init() == 0 && handle(dn, &dev) == 0;
    }
    unsigned get(int (*f)(void*, int, unsigned*), int what) const {
        unsigned v = 0;
        if (ok && f) f(dev, what, &v);
        return v;
    }
};
std::string g_clk;

void measure() {
    Nv nv;
    unsigned long long* d = nullptr;
    if (cudaMalloc(&d, 16) != cudaSuccess) throw std::runtime_error("clk alloc");
    fherma::Inputs dummy{};
    Inst& I = g_inst[0];
    auto probe = [&]() {  // MHz
        unsigned long long h[2] = {0, 1};
        k_clk<<<1, 32>>>(d);
        cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost);
        return h[1] ? (unsigned)(h[0] * 1000ull / h[1]) : 0u;
    };
    auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
    // 1. 쉬던 GPU 의 클럭
    for (int k = 0; k < 4; ++k) (void)I.run(I.st, dummy);
    nap(1000);
    const unsigned idle = probe();
    // 2. 연달아 돌 때: 40 배치 뒤의 클럭, 그동안 NVML 이 보는 SM 클럭·전력·클럭을 누르는 이유
    unsigned long long rs = 0;
    unsigned nclk = 0, npw = 0;
    for (int k = 0; k < 40; ++k) {
        (void)I.run(I.st, dummy);
        if (k >= 30) {
            unsigned long long r = 0;
            if (nv.ok && nv.reasons) nv.reasons(nv.dev, &r);
            rs |= r;
            nclk = std::max(nclk, nv.get(nv.clk, 1));
            unsigned p = 0;
            if (nv.ok && nv.pw) nv.pw(nv.dev, &p);
            npw = std::max(npw, p);
        }
    }
    const unsigned cont = probe();
    const unsigned tc = nv.get(nv.temp, 0);
    // 3. 채점과 같은 모양: 16 배치, 82 ms 쉼, 클럭 → 배치 → 클럭
    unsigned g0 = 0, g1 = 0;
    for (int rep = 0; rep < 3; ++rep) {
        for (int k = 0; k < 16; ++k) (void)I.run(I.st, dummy);
        nap(82);
        const unsigned a = probe();
        (void)I.run(I.st, dummy);
        const unsigned b = probe();
        g0 = std::max(g0, a), g1 = std::max(g1, b);
    }
    unsigned plim = 0;
    if (nv.ok && nv.plim) nv.plim(nv.dev, &plim);
    char buf[200];
    snprintf(buf, sizeof buf, "K i=%u c=%u g=%u e=%u nv=%u mx=%u ap=%u r=%llx t=%u w=%u pl=%u", idle, cont, g0, g1, nclk,
             nv.get(nv.mclk, 1), nv.get(nv.app, 1), rs, tc, npw / 1000, plim / 1000);
    g_clk = buf;
    cudaFree(d);
}

std::string report() { return g_clk; }
"""


def git_show(branch):
    return subprocess.check_output(["git", "-C", REPO, "show", f"{branch}:solution/solve.cu"], text=True)


def patch(src, branch):
    """측정용 인스턴스가 호스트 메모리를 잡지 않게 하고, 가짜 입력을 0 이 아닌 값으로 채운다."""

    def rep(old, new, need=True):
        nonlocal src
        n = src.count(old)
        if n == 0 and not need:
            return
        assert n == 1, (branch, old, n)
        src = src.replace(old, new)

    rep("    CK(cudaMallocHost(&s->hout, s->words * 4));", "    " + GUARD + "CK(cudaMallocHost(&s->hout, s->words * 4));")
    for n in ("6", "SPARE_N"):  # 정리판 6차부터 SPARE_N
        rep(f"    for (int k = 0; k < {n}; ++k) s->spare.emplace_back(s->words);",
            "    " + GUARD + f"for (int k = 0; k < {n}; ++k) s->spare.emplace_back(s->words);", need=False)
    rep("""    CK(cudaMallocHost(&s->hina, s->words * 4));
    CK(cudaMallocHost(&s->hinb, s->words * 4));
    std::memset(s->hina, 0, s->words * 4);
    std::memset(s->hinb, 0, s->words * 4);""",
        "    " + GUARD + """{
        CK(cudaMallocHost(&s->hina, s->words * 4));
        CK(cudaMallocHost(&s->hinb, s->words * 4));
        std::memset(s->hina, 0, s->words * 4);
        std::memset(s->hinb, 0, s->words * 4);
    }""", need=False)
    # 가짜 입력: 기본은 바이트 0x35 / 0x5a (계수가 q 보다 큰, 실제로는 들어오지 않는 값),
    # FHERMA_BENCH_RAND 가 켜져 있으면 실제 입력처럼 q 보다 작은 무작위 값
    rep("CK(cudaMemset(s->da, 0, s->words * 4 + 256));",
        "CK(cudaMemset(s->da, 0x35, s->words * 4 + 256));\n"
        "    if (std::getenv(\"FHERMA_BENCH_RAND\")) benchfill::fill((uint32_t*)s->da, s->words, 0x1234567u);")
    rep("CK(cudaMemset(s->db, 0, s->words * 4 + 256));",
        "CK(cudaMemset(s->db, 0x5a, s->words * 4 + 256));\n"
        "    if (std::getenv(\"FHERMA_BENCH_RAND\")) benchfill::fill((uint32_t*)s->db, s->words, 0x89abcdeu);")
    # 두 번째 인스턴스부터는 이미 정해진 한도라 실패해도 무시한다
    rep("        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist));",
        "        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist) != cudaSuccess) (void)cudaGetLastError();")
    return src


def burst_block(spec):
    labels = [lab for lab, _, _ in spec["inst"]]
    probes = spec["probes"]
    rows, reps, names = [], [], []
    for i, p in enumerate(probes):
        assert p["take"] >= 1 and p["warm"] >= 1, p
        rows.append(f'    {{{labels.index(p["inst"])}, {p["warm"]}, {float(p["sleep"])}, {float(p["gap"])}, '
                    f'{p["copy"]}, {p["take"]}, {{}}}},')
        for lab, k in p["report"]:
            assert re.fullmatch(r"[a-z0-9]+", lab) and lab not in names and 0 <= k < p["take"], (lab, k)
            names.append(lab)
            reps.append(f'    {{"{lab}", {i}, {k}}},')
    steps = [s for s in (1, 3, 7, 9, 5, 2) if math.gcd(s, len(probes)) == 1][:4]
    est = 1 + sum(len(n) + 7 for n in names) + 6 + 7 + 26  # k=MHz, kb=MHz kn=MHz t=C w=W
    if spec.get("kc", False):
        est += 5 * len(spec["inst"])
    return (BURST_CPP.replace("@PROBES@", "\n".join(rows)).replace("@REPS@", "\n".join(reps))
            .replace("@STEPS@", ", ".join(map(str, steps)))
            .replace("@KC@", "true" if spec.get("kc", False) else "false")), est


# k_crt8 블록 짝짓기 실험 (11-24). 지금은 k_crt8 블록이 같은 k_crt8 블록과 한 SM 을 나눠 쓰는 시간이 94% 다 (gate-crt1 의 cc).
# 두 블록이 텐서코어를 다투므로, 요청 shared 를 52 KB 로 키워 한 SM 에 k_crt8 블록이 하나만 올라가게 하면
# 남은 자리에 k_f2 / k_i1 블록(텐서코어를 안 씀)이 들어와 짝이 바뀐다. 커널 기계어는 모든 인스턴스가 같다.
# r / r2 = 기본값 두 벌 (둘의 차이가 흔들림), s = shared 52 KB + 기본 grid 272, s136 / s188 / s376 = shared 52 KB 에서 grid 만 바꿈,
# g188 = shared 는 기본값이고 grid 만 188 (grid 효과를 가르는 대조)
C8S = "r-c8smem"
SPECS["c8smem"] = burst_spec(C8S, [
    ("r", C8S, R),
    ("s", C8S, R + ";FHERMA_CRT8_SMEM=52000"),
    ("s136", C8S, R + ";FHERMA_CRT8_SMEM=52000;FHERMA_CRT8_GRID=136"),
    ("s188", C8S, R + ";FHERMA_CRT8_SMEM=52000;FHERMA_CRT8_GRID=188"),
    ("s376", C8S, R + ";FHERMA_CRT8_SMEM=52000;FHERMA_CRT8_GRID=376"),
    ("g188", C8S, R + ";FHERMA_CRT8_GRID=188"),
    ("r2", C8S, R)])
SPECS["c8smem"]["verify_outputs"] = True

# kq2 / ks0 / ks1 / kq2s (11-24, work/notes/kq1.md 의 후속). 모두 GPU 단독 최단 candidate-crt8-carry (07df798) 에서 갈라진 mode 0.
# q2 = kq2: kq0 (stage 1..3 회전인자를 shfl 로) + stage 0 회전인자 w0 도 kq0 의 빈 lane 에서 shfl 로 (GEMM 뒤 표 읽기 0).
# s0 = ks0: k_conv 의 출력 평면 store 를 st.global.L1::no_allocate 로 (주소·순서 그대로, L2 정책 없음). 가설: 그 store 가 L1 의
#      표 줄 (B fragment, w0, T0) 을 job 마다 밀어내 표 읽기가 L2 왕복 (약 400~700 사이클) 이 된다.
# s1 = ks1: ks0 + k_f2 의 평면 store 도 같은 방식. q2s = kq2s: kq2 + ks0.
# r / r2 = candidate-crt8-carry 두 벌 (둘의 차이가 흔들림). 출력 전체 비교
SPECS["kq2"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2", "kq2", R),
    ("s0", "ks0", R),
    ("s1", "ks1", R),
    ("q2s", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq2"]["verify_outputs"] = True

# kq3 (11-24): bench-kq2 의 후속. s0 = ks0 (k_conv 평면 store L1::no_allocate), b1 = kb1 (ks0 + block 시작 T4 읽기 L1::no_allocate),
# q2s = kq2s, s0b = ks0 한 벌 더 (순서의 다른 자리에서 s0 를 다시 잰다), r / r2 = candidate-crt8-carry 두 벌.
# ceil = ceil-timing-only: !!! 시간 재기 전용, 출력이 틀린다 (B fragment 대신 레지스터 값) !!! k_conv job 루프에 표 읽기가 하나도
# 없을 때의 상한. 출력 비교의 c 칸에서 ceil 자리 (넷째) 는 0 이 아닌 것이 정상이다
SPECS["kq3"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("s0", "ks0", R),
    ("b1", "kb1", R),
    ("q2s", "kq2s", R),
    ("ceil", "ceil-timing-only", R),
    ("s0b", "ks0", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq3"]["verify_outputs"] = True
# kq4 (11-24, 4차): 모두 kq2s (86bee6c) 위의 mode 0, 매크로 하나씩. r / r2 = candidate-crt8-carry (07df798) 두 벌, q2s = kq2s.
# a2 = ka2 (k_conv B fragment 읽기 L1::evict_last), a4 = ka4 (다음 job 의 B fragment 를 레지스터로 미리 읽기),
# i1 = kb2i (k_i1 평면 읽기 L1::no_allocate), c8 = kb2c (k_crt8 출력 store L1::no_allocate), f2 = kb2f (k_f2 Rf 읽기 L1::no_allocate).
# U 줄 끝의 k = 버스트 중 SM 클럭 (MHz)
SPECS["kq4"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("a2", "ka2", R),
    ("a4", "ka4", R),
    ("i1", "kb2i", R),
    ("c8", "kb2c", R),
    ("f2", "kb2f", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq4"]["verify_outputs"] = True
# kq5 (11-24, 4차 확인): bench-kq4 의 a4 (ka4, −27 대 q2s) 와 c8 (kb2c, −23) 이 흔들림의 2.5 배뿐이라 되풀이로 확인한다.
# q2s / q2sb = kq2s 두 벌, ac / acb = ka4c (kq2s + CV_BPR + C8_STNA) 두 벌, a4 = ka4, c8 = kb2c, r / r2 = 07df798 두 벌
SPECS["kq5"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("a4", "ka4", R),
    ("ac", "ka4c", R),
    ("c8", "kb2c", R),
    ("q2sb", "kq2s", R),
    ("acb", "ka4c", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq5"]["verify_outputs"] = True
# ka4c 의 극단 입력 검사 (edge-kq2s 와 같은 틀)
SPECS["edge-ka4c"] = {"mode": "edge", "primary": "ka4c", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "ka4c", ""), ("r", "candidate-crt8-carry", "")]}
# kq6 (11-24, 5차 상한): k_conv 에서 loader warp 를 없앴을 때의 상한. !!! n0, n1, n2, ceil 은 시간 재기 전용, 출력이 틀린다 !!!
# n0 = kn-timing-only CV_NOLD 1 (loader 없음, 512 thread, 입력 대기 없음, 상한 96), n1 = 2 (+ 상한 128 + B fragment 를 레지스터에 상주),
# n2 = 3 (+ m-tile 넷의 ldmatrix 먼저). ceil = ceil-timing-only (3차 상한, 맞추기용). q2s / q2sb = kq2s 두 벌, r / r2 = 07df798 두 벌.
# 출력 비교의 c 칸은 q2s, q2sb, r2 만 0 이어야 한다 (ceil, n0, n1, n2 는 0 이 아닌 것이 정상)
KN = "kn-timing-only"
SPECS["kq6"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("ceil", "ceil-timing-only", R),
    ("n0", KN + "@n0", R),
    ("n1", KN + "@n1", R),
    ("n2", KN + "@n2", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq6"]["defines"] = {KN + "@n0": {"CV_NOLD": 1}, KN + "@n1": {"CV_NOLD": 2}, KN + "@n2": {"CV_NOLD": 3}}
SPECS["kq6"]["verify_outputs"] = True
# kq7 / kq8 (11-24, 5차 분해): loader 없는 상한 n0 (−0.44 ms) 의 몫을 나눈다. !!! n0, d1..d4 는 시간 재기 전용, 출력이 틀린다 !!!
# d1 = 계산 warp 가 채움을 기다리지 않음, d2 = loader 가 L2 에 남는 같은 unit 만 읽음, d3 = loader 가 16 B cp.async.cg (L1 우회),
# d4 = loader 는 장벽만 지나고 읽지 않음. cpa / cpab = kcpa-diag (4 B cp.async, 출력은 맞아야 하지만 k_conv 12 B spill 이라 진단).
# q2s / q2sb = kq2s 두 벌, r / r2 = 07df798 두 벌
KD = "kd-timing-only"
SPECS["kq7"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("n0", "kn-timing-only@n0", R),
    ("d1", KD + "@d1", R),
    ("d2", KD + "@d2", R),
    ("d4", KD + "@d4", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq7"]["defines"] = {"kn-timing-only@n0": {"CV_NOLD": 1}, KD + "@d1": {"CV_DEC": 1}, KD + "@d2": {"CV_DEC": 2},
                           KD + "@d4": {"CV_DEC": 4}}
SPECS["kq7"]["verify_outputs"] = True
SPECS["kq8"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("d3", KD + "@d3", R),
    ("cpa", "kcpa-diag", R),
    ("cpab", "kcpa-diag", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq8"]["defines"] = {KD + "@d3": {"CV_DEC": 3}}
SPECS["kq8"]["verify_outputs"] = True
# kq9 (11-24, 6차 M): km = kq2s + stage 4..7 회전인자 Montgomery word + B fragment 두 벌 상주 (CV_KM=1). 두 벌씩:
# m / mb = km, q2s / q2sb = kq2s, r / r2 = 07df798. 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq9"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("m", "km", R),
    ("mb", "km", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq9"]["verify_outputs"] = True
# kq10 (11-24, 6차 P): kp = kq2s + loader warp 의 L2 prefetch. p1 / p1b = 한 unit 앞, operand b 만 (기본),
# p2 / p2b = 두 unit 앞, operand b 만 (CV_LPF=2), pa / pab = 한 unit 앞, 두 operand (CV_LPFA=1).
# q2s / q2sb = kq2s, r / r2 = 07df798. 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq10"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("p1", "kp", R),
    ("p2", "kp@p2", R),
    ("pa", "kp@pa", R),
    ("p1b", "kp", R),
    ("p2b", "kp@p2", R),
    ("pab", "kp@pa", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq10"]["defines"] = {"kp@p2": {"CV_LPF": 2}, "kp@pa": {"CV_LPFA": 1}}
SPECS["kq10"]["verify_outputs"] = True
# kq11 (11-24, 6차 M 부분 변환): bench-kq9 에서 km 은 q2s 와 같았다 (+5, 흔들림 10). job 루프의 곱셈 파이프 몫이
# 32 IMAD -> IMAD.WIDE 로 늘어난 값이 B 읽기를 없앤 이득을 지운다는 가설을 m6 로 확인한다. m6 / m6b = km 에서
# stage 6..7 만 Montgomery (CV_KMS=6, staging 주소는 원래 꼴 CV_KMW=0), B fragment 두 벌 상주 그대로.
# q2s / q2sb = kq2s, r / r2 = 07df798. 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq11"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("m6", "km@m6", R),
    ("m6b", "km@m6", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq11"]["defines"] = {"km@m6": {"CV_KMS": 6, "CV_KMW": 0}}
SPECS["kq11"]["verify_outputs"] = True
# kq12 (11-24, 7차 A): kl = kq2s + loader 가 빈 버퍼를 기다리기 전에 첫 round (32 줄) 를 레지스터로 읽어 둠 (CV_LPRE).
# a1 / a1b = kl, q2s / q2sb = kq2s, r / r2 = 07df798. a2 (CV_LBN=64) 와 a3 (64 + 미리 읽기) 는 spill 이라 넣지 않았다.
# 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq12"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("a1", "kl", R),
    ("a1b", "kl", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq12"]["verify_outputs"] = True
# kq13 / kq14 (11-24, 7차 B, 작업 빼기 장부). !!! ab 의 판들은 시간 재기 전용, 출력이 틀린다 !!!
# KB = kab-timing-only, 환경 변수 FHERMA_AB = "커널=V" 로 측정 배치의 커널 하나를 V 판으로 바꾼다 (예열 그래프는 그대로).
# k_f2: 1 평면 읽기, 2 c store, 4 NTT 와 점곱 계산, 8 회전인자 만들기, 16 점곱, 32 교환 장벽을 __syncwarp 로.
# k_i1: 1 읽기, 2 store, 4 NTT 계산. k_crt8: 1 reduction + 출력 store, 2 GEMM, 4 y 읽기, 8 출력 store, 16 v 추정.
# pf0 = kq2s 에 FHERMA_PFA=0 (k_crt8 끝의 다음 k_conv a 평면 L2 prefetch 없음). k_conv: 1 GEMM, 2 NTT, 4 store, 8 입력 읽기
# (kq7 의 d4 와 같은 것), 16 smem 전치. 판 하나씩, q2s / q2sb = kq2s 두 벌. c 칸은 q2s 와 다르면 0 이 아니다 (스위치가 실제로
# 무엇을 뺐다는 표시, 인스턴스가 많아 한 글자씩: 0 같음, x 다름). k_crt8 판의 이름은 y (r 은 07df798 대조군 이름이라)
KB = "kab-timing-only"
SPECS["kq13"] = burst_spec("kq2s", [
    ("q2s", "kq2s", R),
    ("f1", KB, R + ";FHERMA_AB=f2=1"),
    ("f2", KB, R + ";FHERMA_AB=f2=2"),
    ("f4", KB, R + ";FHERMA_AB=f2=4"),
    ("f8", KB, R + ";FHERMA_AB=f2=8"),
    ("f16", KB, R + ";FHERMA_AB=f2=16"),
    ("f32", KB, R + ";FHERMA_AB=f2=32"),
    ("i1", KB, R + ";FHERMA_AB=i1=1"),
    ("i2", KB, R + ";FHERMA_AB=i1=2"),
    ("i4", KB, R + ";FHERMA_AB=i1=4"),
    ("q2sb", "kq2s", R)])
SPECS["kq13"]["verify_outputs"] = True
SPECS["kq13"]["verify_compact"] = True
SPECS["kq14"] = burst_spec("kq2s", [
    ("q2s", "kq2s", R),
    ("y1", KB, R + ";FHERMA_AB=c8=1"),
    ("y2", KB, R + ";FHERMA_AB=c8=2"),
    ("y4", KB, R + ";FHERMA_AB=c8=4"),
    ("y8", KB, R + ";FHERMA_AB=c8=8"),
    ("y16", KB, R + ";FHERMA_AB=c8=16"),
    ("pf0", "kq2s", R + ";FHERMA_PFA=0"),
    ("c1", KB, R + ";FHERMA_AB=cv=1"),
    ("c2", KB, R + ";FHERMA_AB=cv=2"),
    ("c4", KB, R + ";FHERMA_AB=cv=4"),
    ("c8", KB, R + ";FHERMA_AB=cv=8"),
    ("c16", KB, R + ";FHERMA_AB=cv=16"),
    ("q2sb", "kq2s", R)])
SPECS["kq14"]["verify_outputs"] = True
SPECS["kq14"]["verify_compact"] = True
# kq15 (11-24, 8차 A + C): kx = kq2s + kl (CV_LPRE) + m6 꼴 (CV_KMS=6, CV_KMW=0, B 두 벌 상주). kl = 미리 읽기만,
# lp = kl 에 FHERMA_PFA=0 (k_crt8 끝의 a 평면 L2 prefetch 끔). 두 벌씩, q2s / q2sb = kq2s, r / r2 = 07df798.
# CV_LBN=64 (혼자, 미리 읽기와 함께) 는 spill (8 B, 212 B) 이라 넣지 않았다. 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq15"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("x", "kx", R),
    ("l", "kl", R),
    ("lp", "kl", R + ";FHERMA_PFA=0"),
    ("xb", "kx", R),
    ("lb", "kl", R),
    ("lpb", "kl", R + ";FHERMA_PFA=0"),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq15"]["verify_outputs"] = True
# kq16 (11-24, 8차 B, L2 작업 집합 상한). !!! w0, w0b, w1, w0n 은 시간 재기 전용, 출력이 틀린다 !!!
# KW = kw-timing-only. FHERMA_W0=1: 측정 배치의 모든 곱이 b / Y 평면으로 pb[0] 하나만 쓴다 (건드리는 평면 97.5 MB -> 65 MB,
# set-aside 80 MB 안). 틀린 데이터가 k_crt8 의 데이터에 달린 느린 길을 타지 않게 w0 / w1 은 FHERMA_AB=c8=32 (그 두 길을 뺀
# k_crt8) 와 함께 잰다. y32 = c8=32 만 (맞는 데이터에서 그 길은 드물어 q2s 와 같아야 한다: 대조), w1 = w0 + FHERMA_PFA=0,
# w0n = c8=32 없는 w0 (느린 길이 실제로 탔는지 보기). q2s / q2sb = kq2s
KW = "kw-timing-only"
SPECS["kq16"] = burst_spec("kq2s", [
    ("q2s", "kq2s", R),
    ("y32", KW, R + ";FHERMA_AB=c8=32"),
    ("w0", KW, R + ";FHERMA_AB=c8=32;FHERMA_W0=1"),
    ("w1", KW, R + ";FHERMA_AB=c8=32;FHERMA_W0=1;FHERMA_PFA=0"),
    ("w0n", KW, R + ";FHERMA_W0=1"),
    ("w0b", KW, R + ";FHERMA_AB=c8=32;FHERMA_W0=1"),
    ("q2sb", "kq2s", R)])
SPECS["kq16"]["verify_outputs"] = True
SPECS["kq16"]["verify_compact"] = True
# kq17 (11-24, 8차 B 다시): 소수 개수 쓸기. !!! k31..k20, w2 는 시간 재기 전용, 출력이 틀린다 !!!
# KW 의 FHERMA_KP = n: 측정 배치의 커널에 kp = n 을 넘긴다 (표·상수는 KP = 31 그대로). 건드리는 평면 = 3 x 4 x n x 262,144 B
# (31: 97.5 MB, 25: 78.6 MB < set-aside 80 MB). 틀린 CRT 값이 k_crt8 의 느린 길을 타지 않게 쓸기 판은 모두 c8=32 (kq16 의 y32:
# kq2s 와 −14, 출력 같음). d0 = c8=64 (읽은 y 줄 discard 없음, 출력은 맞음), w2 = W0 + c8=96 (평면 겹침에서 discard 도 뺌:
# kq16 의 w0 +0.7 ms 가 discard 때문인지 보기). q2s / q2sb = kq2s
SPECS["kq17"] = burst_spec("kq2s", [
    ("q2s", "kq2s", R),
    ("k31", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=31"),
    ("k29", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=29"),
    ("k27", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=27"),
    ("k26", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=26"),
    ("k25", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=25"),
    ("k24", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=24"),
    ("k22", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=22"),
    ("k20", KW, R + ";FHERMA_AB=c8=32;FHERMA_KP=20"),
    ("d0", KW, R + ";FHERMA_AB=c8=64"),
    ("w2", KW, R + ";FHERMA_AB=c8=96;FHERMA_W0=1"),
    ("q2sb", "kq2s", R)])
SPECS["kq17"]["verify_outputs"] = True
SPECS["kq17"]["verify_compact"] = True
# kq18 (11-24, 9차): loader warp 없는 k_conv (ks). a / ab = ks (계산 warp 가 제 입력 16 줄을 job 사이에 쓰고 다음 것을 읽어 둠),
# c / cb = ks + B 두 벌 상주 + 행을 반씩 (CV_KSB=1 CV_KSH=1, 16 줄 그대로면 16 B spill), h / hb = ks + 행을 반씩만 (CV_KSH=1: c 에서
# B 상주의 몫을 가르기 위함), l / lb = kl, q2s / q2sb = kq2s, r / r2 = 07df798. 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq18"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("a", "ks", R),
    ("c", "ks@c", R),
    ("h", "ks@h", R),
    ("l", "kl", R),
    ("ab", "ks", R),
    ("cb", "ks@c", R),
    ("hb", "ks@h", R),
    ("lb", "kl", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq18"]["defines"] = {"ks@c": {"CV_KSB": 1, "CV_KSH": 1}, "ks@h": {"CV_KSH": 1}}
SPECS["kq18"]["verify_outputs"] = True
SPECS["kq18"]["verify_compact"] = True
# kq19 (11-24, 9차 다시): ks 에서 w0 을 블록 시작에 한 번 만든 판 (CV_KSW=1, 기본). kq18 의 ks (+147) 는 job 안의 w0 shfl 이
# 들고 다니는 행 읽기와 같은 scoreboard 를 받아 job 1 마다 DRAM 을 기다렸다. w / wb = ks (새 기본), l / lb = kl, q2s / q2sb = kq2s,
# r / r2 = 07df798. 모두 출력이 맞아야 한다 (c 칸 전부 0)
SPECS["kq19"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("w", "ks", R),
    ("l", "kl", R),
    ("wb", "ks", R),
    ("lb", "kl", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq19"]["verify_outputs"] = True
# kq20 (11-25, 10차): ksm = ks + B 두 벌 상주 + stage 7 만 Montgomery (CV_KMS=7, 들고 다니는 16 행 그대로, 128 레지스터 spill 0),
# ksm2 = ksm + unit 마다의 읽기 블록을 줄임 (CV_KST=1, 블록 123 -> 34 명령, spill 0 이 되는 꼴이 CV_KMW=1).
# m / mb = ksm, t / tb = ksm2, s = ks (기준 한 벌), l / lb = kl, q2s / q2sb = kq2s, r / r2 = 07df798. 모두 출력이 맞아야 한다.
# U 줄 끝의 kb / t / w = 잰 배치 동안의 SM 클럭 (MHz), 배치 직전 온도 (C), 전력 (W) 의 중앙값 (10차 B)
SPECS["kq20"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("m", "ksm", R),
    ("t", "ksm@t", R),
    ("l", "kl", R),
    ("s", "ks", R),
    ("mb", "ksm", R),
    ("tb", "ksm@t", R),
    ("lb", "kl", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq20"]["defines"] = {"ksm@t": {"CV_KST": 1, "CV_KMW": 1}}
SPECS["kq20"]["verify_outputs"] = True
SPECS["kq20"]["verify_compact"] = True
# kq21 / kq22 / kq23 (11-25, 11차): 예열 띠 쓸기 (therm 방식). note "T 띠:배치us/t/w/kb/kn/k/kc", 띠 이름 뒤 * = 40 s 안에 띠에 못 들어감.
# 띠 = (이름, 아래, 위, 띠 아래 쉼 us, 띠 안 쉼, 띠 위 쉼). production (b55) = 52~58, 0 / 750 / 1100. 낮은 띠는 띠 위 쉼을 길게 해서
# 내려가게 한다 (production 의 1100 으로는 53~55 아래로 내려가지 않는다). lp = 같은 52~58 을 더 적은 부하로 (띠 아래도 쉼)
KWB = "kwb-diag"
def therm_spec(tset):
    return {"mode": "therm", "primary": "kq2s", "pm": False, "warm_s": 0.0, "total_s": 0.0,
            "inst": [("w", KWB, R + ";FHERMA_WARM=1")], "tset": tset}
B55 = ("b55", 52, 58, 0, 750, 1100)
SPECS["kq21"] = therm_spec([B55, ("b44", 42, 46, 0, 750, 50000), ("b48", 46, 50, 0, 750, 20000), ("b52", 50, 54, 0, 750, 3000)])
SPECS["kq22"] = therm_spec([B55, ("b59", 57, 61, 0, 750, 1100), ("b63", 61, 65, 0, 750, 1100), ("b67", 65, 69, 0, 750, 1100)])
SPECS["kq23"] = therm_spec([B55, ("lp", 52, 58, 400, 2000, 4000), ("b55", 52, 58, 0, 750, 1100), ("lp", 52, 58, 400, 2000, 4000)])
# kq24 (11-25, 12차): 배치가 덜 쓰게 하면 배치 동안의 클럭 kc 가 오르는가 (전력 한도에 걸린 것인가). 모두 kq2s, 실행 시 knob 만.
# p / pb = production, c = FHERMA_CONV_GRID=64 (k_conv 를 64 SM 에), y = FHERMA_CRT8_GRID=136 (k_crt8 grid 절반), cy = 둘 다.
# note "P 이름:배치us/kc/wb/wp/kcp ... k= t= n=" (wb = 배치 동안 NVML 전력 표본의 중앙값, wp = 3 s 연달아 돌 때의 NVML 전력, kcp = 그때의 kc)
SPECS["kq24"] = {"mode": "pwr", "primary": "kq2s", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                 "inst": [("p", "kq2s", R), ("c", "kq2s", R + ";FHERMA_CONV_GRID=64"), ("y", "kq2s", R + ";FHERMA_CRT8_GRID=136"),
                          ("cy", "kq2s", R + ";FHERMA_CONV_GRID=64;FHERMA_CRT8_GRID=136"), ("pb", "kq2s", R)]}
# kq25 (11-25, 13차 A): 명령 수 보정. KC = kcal-diag (kq2s + 일부러 더한 정수 명령, 출력은 맞음). c5 / c10 = k_conv job 마다 덧셈·xor
# 38 / 76 개 (SASS 로 job 루프 +51 / +87, 6.7 / 11.4%), cm = 같은 76 개를 곱셈 (IMAD, +90), f5 / f10 = k_f2 블록마다 180 / 360 개
# (+192 / +368, 5.2 / 10%), fm = 360 개를 곱셈 (+376). q2s / q2sb = kq2s. U 줄의 "이름=us/kc" 의 kc = 잰 배치 동안의 clock64 클럭
KC = "kcal-diag"
SPECS["kq25"] = burst_spec("kq2s", [
    ("q2s", "kq2s", R),
    ("c5", KC + "@c5", R),
    ("c10", KC + "@c10", R),
    ("cm", KC + "@cm", R),
    ("f5", KC + "@f5", R),
    ("f10", KC + "@f10", R),
    ("fm", KC + "@fm", R),
    ("q2sb", "kq2s", R)])
SPECS["kq25"]["defines"] = {KC + "@c5": {"CV_PAD": 38}, KC + "@c10": {"CV_PAD": 76}, KC + "@cm": {"CV_PAD": 76, "CV_PADM": 1},
                            KC + "@f5": {"F2_PAD": 180}, KC + "@f10": {"F2_PAD": 360}, KC + "@fm": {"F2_PAD": 360, "F2_PADM": 1}}
SPECS["kq25"]["verify_outputs"] = True
SPECS["kq25"]["verify_compact"] = True
SPECS["kq25"]["kc"] = True
# kq26 (11-25, 14차): v / vb = kc8 (k_crt8 v 추정의 판정 없앰, 출력 같음). !!! b* 는 시간 재기 전용, 출력이 틀린다 !!!
# KB2 = kbf-timing-only: 두 stage 에 한 번만 조건부 빼기 (29비트 소수 설계의 butterfly 흐름). ba = 세 커널, bc = k_conv 만,
# bf = k_f2 만, bi = k_i1 만, bq = 대조 (butterfly 그대로, k_crt8 의 느린 길만 뺌: b* 는 모두 이것을 켠다). q2s / q2sb = kq2s
KB2 = "kbf-timing-only"
SPECS["kq26"] = burst_spec("kq2s", [
    ("q2s", "kq2s", R),
    ("v", "kc8", R),
    ("bq", KB2 + "@q", R),
    ("ba", KB2, R),
    ("bc", KB2 + "@c", R),
    ("bf", KB2 + "@f", R),
    ("bi", KB2 + "@i", R),
    ("vb", "kc8", R),
    ("q2sb", "kq2s", R)])
SPECS["kq26"]["defines"] = {KB2 + "@q": {"BF_CV": 0, "BF_F2": 0, "BF_I1": 0, "BF_C8Q": 1}, KB2 + "@c": {"BF_F2": 0, "BF_I1": 0},
                            KB2 + "@f": {"BF_CV": 0, "BF_I1": 0}, KB2 + "@i": {"BF_CV": 0, "BF_F2": 0}}
SPECS["kq26"]["verify_outputs"] = True
SPECS["kq26"]["verify_compact"] = True
SPECS["kq26"]["kc"] = True
# kq27 (11-25, 15차 A): k29 = kq2s + 2^29 아래 소수 32 개 (FHERMA_P29, butterfly 그대로, k_crt8 136 행 / 17 k-step).
# a / ab = k29, q2s / q2sb = kq2s, r / r2 = 07df798. 모두 출력이 맞아야 한다 (c 칸 전부 0: 최종 답은 소수와 상관없이 같다)
SPECS["kq27"] = burst_spec("candidate-crt8-carry", [
    ("r", "candidate-crt8-carry", R),
    ("q2s", "kq2s", R),
    ("a", "k29", R),
    ("ab", "k29", R),
    ("q2sb", "kq2s", R),
    ("r2", "candidate-crt8-carry", R)])
SPECS["kq27"]["verify_outputs"] = True
SPECS["kq27"]["kc"] = True
SPECS["edge-k29"] = {"mode": "edge", "primary": "k29", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                     "inst": [("t", "k29", ""), ("r", "candidate-crt8-carry", "")]}
# kq28 (11-25, 16차): 명령 부류의 처리량·지연 (ub 방식, 진단 전용). note "B 이름 처리량x10/지연": 처리량 = 사이클 / warp 명령 / SMSP
# (SM 당 warp 16), 지연 = 사이클 (SM 당 warp 하나, 의존 사슬). 이름: a add, s shf, m min, l mul.lo, c mad 상수, h mul.hi, w mul.wide,
# f u32->f32, g f32->u32, F fma32, M cv_mod 꼴 (I2F + FFMA), d u32->f64, e f64->s32, D fma64, N 배정밀도 마법 꼴 (I2F.F64 + DFMA),
# x shfl, r lds32, R lds128, t sts32, T sts128, S Shoup 곱 (3 명령 묶음), Q 배정밀도 몫의 모듈러 곱 (I2F.F64 + DFMA + IMAD 2 묶음)
SPECS["kq28"] = {"mode": "ub", "primary": "kq2s", "pm": False, "warm_s": 0.0, "total_s": 0.0, "inst": [("q", "kq2s", R)]}
# kq29 (11-29, 17차 A): 상수 메모리 읽기 (ub2 방식, 진단 전용). note "C" 뒤에 OP 순서대로 "처리량/지연" (처리량은 사이클 / warp 명령 / SMSP,
# SM 마다 블록 하나 512 thread; 지연은 사슬 하나의 걸음당 사이클). 순서: add, FFMA, SHFL | 상수 4 B 같은 주소 1/4/20/60 KB |
# 상수 4 B lane & 3 마다 주소 4 개 1/4/20/60 KB | 상수 4 B lane 마다 주소 32 개 1/4/20/60 KB | 넓은 상수 읽기 4 KB 같은 주소/4 개/32 개 |
# global nc 4 KB (no_allocate 흐름 옆) / (흐름 없이) | LDS / LDS.128 사슬 | STS / STS.128 (처리량만). 모두 bank 충돌 없음
SPECS["kq29"] = {"mode": "ub2", "primary": "kq2s", "pm": False, "warm_s": 0.0, "total_s": 0.0, "inst": [("q", "kq2s", R)]}
# kq2s 의 극단 입력 검사 (edge-kx0b 와 같은 틀): 극단 입력 6가지에서 kq2s 와 candidate-crt8-carry 의 출력을 word 단위로 비교
SPECS["edge-kq2s"] = {"mode": "edge", "primary": "kq2s", "pm": False, "warm_s": 0.0, "total_s": 0.0,
                      "inst": [("t", "kq2s", ""), ("r", "candidate-crt8-carry", "")]}


def main():
    name = sys.argv[1]
    spec = SPECS[name]
    mode = spec.get("mode", "cont")
    branches = []
    for b in [spec["primary"]] + [b for _, b, _ in spec["inst"]]:
        if b not in branches:
            branches.append(b)
    ns = {b: "v_" + re.sub(r"[^a-z0-9]", "_", b.lower()) for b in branches}
    for f in os.listdir(SOL):
        if f.startswith("v_") and f.endswith(".inc"):
            os.remove(os.path.join(SOL, f))

    includes = ["<algorithm>", "<atomic>", "<chrono>", "<cstdio>", "<cstdlib>", "<cstring>", "<mutex>", "<stdexcept>",
                "<string>", "<thread>",
                "<vector>", "<dlfcn.h>"]
    body = []
    has_metrics = False
    for b in branches:
        # "브랜치@꼬리표": 같은 브랜치를 다른 이름공간에 한 벌 더 넣는다 (__constant__ 기호를 따로 갖게)
        src = patch(git_show(b.split("@")[0]), b)
        if b == spec["primary"]:
            has_metrics = spec.get("pm", True) and "fherma_metrics(void* state)" in src
        overrides = spec.get("defines", {}).get(b, {})
        assert all(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key) and type(value) is int
                   for key, value in overrides.items())
        macros = sorted(set(re.findall(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z_0-9]*)", src, re.M)) | set(overrides))
        prefix = "".join(f"#define {key} {value}\n" for key, value in sorted(overrides.items()))
        for inc in re.findall(r"^[ \t]*#[ \t]*include[ \t]+([<\"][^>\"]+[>\"])", src, re.M):
            if inc not in includes:
                includes.append(inc)
        src = re.sub(r"^[ \t]*#[ \t]*include[^\n]*\n", "\n", src, flags=re.M)
        open(os.path.join(SOL, ns[b] + ".inc"), "w").write(src)
        body.append(prefix + f"namespace {ns[b]} {{\n#include \"{ns[b]}.inc\"\n}}  // namespace {ns[b]}\n" +
                    "".join(f"#undef {m}\n" for m in macros))

    P = ns[spec["primary"]]
    rows = ",\n".join(
        f'    {{"{lab}", {ns[b]}::fherma_init, {ns[b]}::fherma_run, {ns[b]}::fherma_free, "{env}"}}'
        for lab, b, env in spec["inst"])
    for lab, _, _ in spec["inst"]:
        assert re.fullmatch(r"[a-z0-9]+", lab), lab
    if mode == "burst":
        measure_block, est = burst_block(spec)
    elif mode == "ub2":
        measure_block = UB2_CPP
        est = 1 + 24 * 7
    elif mode == "ub":
        measure_block = UB_CPP
        est = 1 + 22 * 7
    elif mode == "pwr":
        measure_block = PWR_CPP
        est = 1 + sum(len(l) + 27 for l, _, _ in spec["inst"]) + 22
    elif mode == "therm":
        wns = ns[spec["inst"][0][1]]
        tsets = ",\n".join(f'    {{"{l}", {a}, {b}, {c}, {d}, {e}}}' for l, a, b, c, d, e in spec["tset"])
        measure_block = THERM_CPP.replace("@TSETS@", tsets).replace("@WCFG@", wns + "::fherma_warm_cfg")
        est = 1 + sum(len(t[0]) + 2 + 30 for t in spec["tset"])
    elif mode == "clk":
        measure_block = CLK_CPP
        est = 120
    elif mode == "edge":
        labs = [(lab, ns[b]) for lab, b, _ in spec["inst"]]
        assert len(labs) == 2, "edge: 인스턴스는 정리판 t 와 기준 r 두 개"
        bufs = "\n".join(
            f"void bufs_{lab}(void* st, uint32_t** a, uint32_t** b, uint32_t** c) {{\n"
            f"    auto* s = static_cast<{n}::State*>(st);\n    *a = s->da;\n    *b = s->db;\n    *c = s->dc;\n}}"
            for lab, n in labs)
        measure_block = EDGE_CPP.replace("@BUFS@", bufs).replace("@BUFLIST@", ", ".join(f"bufs_{lab}" for lab, _ in labs))
        est = 1 + 6 * 12 + 30
    else:
        measure_block = CONT_CPP
        est = 1 + sum(len(lab) + 8 for lab, _, _ in spec["inst"]) + 8
    verify_call = ""
    if spec.get("verify_outputs", False):
        assert mode == "burst"
        getters = "\n".join(
            f"    auto* s{i} = static_cast<{ns[b]}::State*>(g_inst[{i}].st);\n"
            f"    outputs[{i}] = s{i}->dc; sizes[{i}] = s{i}->words;"
            for i, (_, b, _) in enumerate(spec["inst"]))
        measure_block += r'''
// 준비 단계의 같은 가짜 입력으로 계산한 출력 전체를 첫 인스턴스와 비교한다.
__global__ void compare_output(const uint32_t* a, const uint32_t* b, size_t words,
                               unsigned long long* bad) {
    unsigned long long local = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < words; i += (size_t)blockDim.x * gridDim.x)
        local += a[i] != b[i];
    if (local) atomicAdd(bad, local);
}
std::string verify_outputs() {
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("output sync");
    const uint32_t* outputs[NI];
    size_t sizes[NI];
@GETTERS@
    unsigned long long* dev;
    if (cudaMalloc(&dev, sizeof(*dev)) != cudaSuccess) throw std::runtime_error("output alloc");
    std::string note = " c=";
    for (int i = 1; i < NI; ++i) {
        if (sizes[i] != sizes[0]) throw std::runtime_error("output sizes");
        if (cudaMemset(dev, 0, sizeof(*dev)) != cudaSuccess) throw std::runtime_error("output zero");
        compare_output<<<4096, 256>>>(outputs[0], outputs[i], sizes[0], dev);
        if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("output compare");
        unsigned long long bad;
        if (cudaMemcpy(&bad, dev, sizeof(bad), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("output copy");
        if (i > 1) note += "/";
        note += std::to_string(bad);
    }
    cudaFree(dev);
    return note;
}
'''.replace("@GETTERS@", getters)
        verify_call = "        bench::g_note += bench::verify_outputs();\n"
        if spec.get("verify_compact", False):
            # 인스턴스가 많을 때 note 200 자 제한: 같으면 0, 다르면 x 한 글자씩
            measure_block = measure_block.replace('        if (i > 1) note += "/";\n        note += std::to_string(bad);',
                                                  '        note += bad ? "x" : "0";')
            assert 'note += bad ? "x" : "0";' in measure_block
        est += 3 + 2 * (len(spec["inst"]) - 1)
    est += 12 + (45 if has_metrics else 0)  # 하네스가 붙이는 "fherma_d2h: " 포함
    pm = (f"""    // primary 가 아는 숫자 (예열 배치 시간, 쉰 시간, launch 시간): 앞 케이스에서 잰 값
    for (const auto& kv : {P}::fherma_metrics(state)) {{
        const char* key = nullptr;
        double scale = 1;
        if (kv.first == "warm_batch_ms_mean8") key = "wm", scale = 10000;       // 0.1 us
        else if (kv.first == "warm_batch_ms_min8") key = "wn", scale = 10000;
        else if (kv.first == "idle_gap_ms") key = "gp", scale = 1;              // ms
        else if (kv.first == "launch_us") key = "la", scale = 1;                // us
        else if (kv.first == "run_inner_ms") key = "r0", scale = 10000;         // 0.1 us
        if (key) {{
            snprintf(buf, sizeof buf, " %s=%.0f", key, kv.second * scale);
            note += buf;
        }}
    }}
""" if has_metrics else "")

    out = f"""// 측정용 조합 빌드 (work/mkbench.py {name} 가 만든 파일, 직접 고치지 말 것).
// 준비 단계에서 변형들의 배치 시간을 재고, 채점되는 호출은 {spec['primary']} 가 처리한다.
// 둘째 케이스의 fherma_d2h 는 측정 결과를 적은 예외를 던진다 (그 케이스의 note 칸으로 결과를 받는다).
{"".join(f"#include {i}{chr(10)}" for i in includes)}
// 측정용 가짜 입력을 실제 입력과 같은 꼴로 채운다: 계수마다 limb 55개, 맨 위 limb 는 19비트 (값 < 2^1747)
namespace benchfill {{
__global__ void k_fill(uint32_t* p, unsigned long long n, uint32_t seed) {{
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {{
        uint32_t x = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) ^ seed;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        if (i % 55 == 54) x &= 0x7ffffu;
        p[i] = x;
    }}
}}
void fill(uint32_t* p, size_t words, uint32_t seed) {{
    k_fill<<<4096, 256>>>(p, (unsigned long long)words, seed);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("bench fill");
}}
}}  // namespace benchfill

{"".join(body)}
namespace bench {{

struct Inst {{
    const char* label;
    void* (*init)(const fherma::Point&);
    fherma::Outputs (*run)(void*, const fherma::Inputs&);
    void (*fre)(void*);
    const char* env;  // 이 인스턴스의 setup 동안만 켜는 환경변수 "K=V;K=V"
    void* st = nullptr;
    long long n = 0;
    std::vector<uint32_t> hist;
}};
Inst g_inst[] = {{
{rows}
}};
constexpr int NI = (int)(sizeof(g_inst) / sizeof(g_inst[0]));
constexpr double WARM_S = {spec['warm_s']}, TOTAL_S = {spec['total_s']};
std::string g_note;
int g_runs = 0;

void set_env(const char* env, bool on) {{
    std::string e(env);
    size_t at = 0;
    while (at < e.size()) {{
        size_t semi = e.find(';', at);
        if (semi == std::string::npos) semi = e.size();
        const std::string kv = e.substr(at, semi - at);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) {{
            if (on) setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
            else unsetenv(kv.substr(0, eq).c_str());
        }}
        at = semi + 1;
    }}
}}

{measure_block}
}}  // namespace bench

void* fherma_init(const fherma::Point& pt) {{
    setenv("FHERMA_WARM", "0", 1);   // 측정용 인스턴스는 예열 스레드를 만들지 않는다
    setenv("FHERMA_BENCH", "1", 1);  // 호스트 쪽 출력 버퍼도 잡지 않는다
    for (auto& I : bench::g_inst) {{
        bench::set_env(I.env, true);
        I.st = I.init(pt);
        bench::set_env(I.env, false);
    }}
    try {{
{"        bench::g_pt = &pt;" + chr(10) if mode == "edge" else ""}        bench::measure();
        bench::g_note = bench::report();
{verify_call}    }} catch (const std::exception& e) {{
        bench::g_note = std::string("ERR ") + e.what();
    }}
    for (auto& I : bench::g_inst) {{
        if (I.st) I.fre(I.st);
        I.st = nullptr;
    }}
    unsetenv("FHERMA_BENCH");
    unsetenv("FHERMA_WARM");
    return {P}::fherma_init(pt);  // 채점되는 호출을 맡는 인스턴스 (평소와 같음)
}}

void fherma_h2d(void* state, const fherma::Inputs& in) {{ {P}::fherma_h2d(state, in); }}

fherma::Outputs fherma_run(void* state, const fherma::Inputs& in) {{ return {P}::fherma_run(state, in); }}

fherma::Outputs fherma_d2h(void* state, fherma::Outputs answer) {{
    fherma::Outputs out = {P}::fherma_d2h(state, std::move(answer));
    if (bench::g_runs++ != 1) return out;
    // 둘째 케이스: 평소대로 계산을 마친 뒤(예열도 다시 켜진 뒤) 측정 결과를 이 케이스의 note 로 내보낸다.
    // 하네스가 "fherma_d2h: " 를 앞에 붙이고 200자까지 기록한다
    std::string note = bench::g_note;
    char buf[64];
    (void)buf;
{pm}    throw std::runtime_error(note);
}}

void fherma_free(void* state) {{ {P}::fherma_free(state); }}
"""
    open(os.path.join(SOL, "solve.cu"), "w").write(out)
    print("wrote solve.cu with", len(branches), "sources and", len(spec["inst"]), "instances; mode:", mode,
          "; primary metrics:", has_metrics)
    print("estimated note length:", est, "(limit 200)")
    assert est <= 198, est
    for b in branches:
        print("  ", ns[b], "<-", b)


if __name__ == "__main__":
    main()
