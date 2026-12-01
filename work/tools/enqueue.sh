#!/bin/bash
# 측정 대기열에 한 줄을 더한다. 사용: enqueue.sh <라벨> <40자 커밋> [시드 수]
# 러너(qrunner.py)는 따로 도는 프로세스라서, 줄을 더하면 차례가 왔을 때 알아서 잰다.
set -e
label="$1"; commit="$2"; seeds="${3:-}"
[ ${#commit} -eq 40 ] || { echo "커밋은 40자 전체 해시여야 한다: $commit" >&2; exit 1; }
[ -n "$label" ] || { echo "라벨이 비었다" >&2; exit 1; }
line="$label"$'\t'"$commit"
[ -n "$seeds" ] && line="$line"$'\t'"seeds=$seeds"
printf '%s\n' "$line" >> "$HOME/.fherma-queue/queue.tsv"
echo "queued: $line"
