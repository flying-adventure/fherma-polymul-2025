#!/bin/bash
# 사용: build.sh <dir>  → spill, 루프 명령 수 요약
cd /cc/$1 && nvcc -std=c++17 -O3 --use_fast_math -DFHERMA_MODE=0 -gencode=arch=compute_120a,code=sm_120a -Xptxas -v -c solve.cu -o solve.o 2> ptxas.txt || { grep -m5 rror ptxas.txt; exit 1; }
grep spill ptxas.txt | grep -v " 0 bytes spill stores" | sed "s/ptxas info    : //"
grep -o "Used [0-9]* registers" ptxas.txt | tr "\n" " "; echo
cuobjdump -sass solve.o > sass.txt 2>/dev/null
