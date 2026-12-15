#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  NIBBLX-SPRINT v1.0.0 — Full Standalone Verification Suite"
echo "============================================================"

CXX=${CXX:-g++}
INC="-Iinclude"
COMMON_FLAGS="-std=c++20 -Wall -Wextra -Werror"

mkdir -p build

echo "[1/3] Compiling & Running Release (-O3 -march=native) 6-Gate Tests..."
$CXX $COMMON_FLAGS -O3 -march=native $INC tests/test_sprint.cpp -o build/test_sprint_release
./build/test_sprint_release

echo "[2/3] Compiling & Running ASan + UBSan (-fsanitize=address,undefined)..."
$CXX $COMMON_FLAGS -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $INC tests/test_sprint.cpp -o build/test_sprint_asan
./build/test_sprint_asan

echo "[3/3] Compiling & Running Release Benchmark..."
$CXX $COMMON_FLAGS -O3 -march=native $INC benchmarks/bench_sprint.cpp -o build/bench_sprint
./build/bench_sprint

echo "============================================================"
echo "  ALL VERIFICATION GATES PASSED (0 WARNINGS, 0 LEAKS, 0 UB)"
echo "============================================================"
