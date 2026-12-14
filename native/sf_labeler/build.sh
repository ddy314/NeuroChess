#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../.." && pwd)"
SF_SRC="$ROOT_DIR/third_party/Stockfish/src"
BUILD_DIR="$ROOT_DIR/build"
SRC_DIR="$ROOT_DIR/src"

ARCH_MODE="native"
RELINK_LABELER=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      ARCH_MODE="$2"
      shift 2
      ;;
    --relink-labeler)
      RELINK_LABELER=1
      shift 1
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

CXX="${CXX:-clang++}"
LLVM_PROFDATA="${LLVM_PROFDATA:-llvm-profdata}"
NPROC="$(nproc)"

if [[ "$ARCH_MODE" == "native" ]]; then
  ARCH_FLAGS=(
    -march=native -mtune=native
    -msse3 -mpopcnt -DUSE_POPCNT
    -DUSE_AVX2 -mavx2 -mbmi
    -DUSE_VNNI -DUSE_AVXVNNI -mavxvnni
    -DUSE_PEXT -mbmi2
    -DUSE_SSE41 -msse4.1 -DUSE_SSSE3 -mssse3 -DUSE_SSE2 -msse2 -msse
    -DIS_64BIT
  )
elif [[ "$ARCH_MODE" == "vnni512" ]]; then
  ARCH_FLAGS=(
    -march=x86-64-v4 -mtune=znver4
    -msse3 -mpopcnt -DUSE_POPCNT
    -DUSE_AVX2 -mavx2 -mbmi
    -DUSE_AVX512 -DUSE_VNNI -mavx512f -mavx512bw -mavx512vnni -mavx512dq -mavx512vl
    -DUSE_PEXT -mbmi2
    -DUSE_SSE41 -msse4.1 -DUSE_SSSE3 -mssse3 -DUSE_SSE2 -msse2 -msse
    -DIS_64BIT
  )
else
  echo "Unsupported --arch: $ARCH_MODE (expected native or vnni512)" >&2
  exit 2
fi

COMMON_FLAGS=(
  -std=c++17 -O3 -DNDEBUG -fno-exceptions -fomit-frame-pointer -fno-plt
  -funroll-loops -fstrict-aliasing -DUSE_PTHREADS
  "${ARCH_FLAGS[@]}"
  -I"$SF_SRC" -I"$SRC_DIR"
)
LINK_FLAGS=(-lpthread -lrt -lm)

SF_CORE_SRCS=(
  benchmark.cpp bitboard.cpp evaluate.cpp misc.cpp movegen.cpp movepick.cpp
  position.cpp search.cpp thread.cpp timeman.cpp tt.cpp uci.cpp ucioption.cpp
  tune.cpp syzygy/tbprobe.cpp nnue/nnue_accumulator.cpp nnue/nnue_misc.cpp
  nnue/network.cpp nnue/features/half_ka_v2_hm.cpp nnue/features/full_threats.cpp
  engine.cpp score.cpp memory.cpp
)

mkdir -p "$BUILD_DIR"

# Prepare 150-position PGO training FEN file
PGO_FENS="$BUILD_DIR/pgo_train_150.fen"
if [[ -f "$REPO_ROOT/output/sf-budget-audit/sample_meta.json" ]]; then
  "$REPO_ROOT/.venv/bin/python" -c "
import json
meta = json.load(open('$REPO_ROOT/output/sf-budget-audit/sample_meta.json'))
with open('$PGO_FENS', 'w') as f:
    for item in meta[:150]:
        f.write(item['fen'] + '\n')
"
else
  head -n 150 "$REPO_ROOT/neurochess/calibration.fen" > "$PGO_FENS"
fi

compile_parallel() {
  local obj_dir="$1"
  shift
  local extra_flags=()
  local srcs=()
  local sep=0
  for arg in "$@"; do
    if [[ "$arg" == "--" ]]; then
      sep=1
      continue
    fi
    if [[ $sep -eq 0 ]]; then
      extra_flags+=("$arg")
    else
      srcs+=("$arg")
    fi
  done

  mkdir -p "$obj_dir"
  local pids=()
  local objs=()
  for src_abs in "${srcs[@]}"; do
    local base
    base="$(echo "$src_abs" | sed 's|/|_|g; s|\.cpp$||')"
    local obj="$obj_dir/${base}.o"
    objs+=("$obj")
    (
      cd "$SF_SRC"
      "$CXX" "${COMMON_FLAGS[@]}" "${extra_flags[@]}" -c "$src_abs" -o "$obj"
    ) &
    pids+=($!)
    if [[ ${#pids[@]} -ge $NPROC ]]; then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
    fi
  done
  for p in "${pids[@]}"; do
    wait "$p"
  done
}

collect_objs() {
  local obj_dir="$1"
  shift
  local objs=()
  for src_abs in "$@"; do
    local base
    base="$(echo "$src_abs" | sed 's|/|_|g; s|\.cpp$||')"
    objs+=("$obj_dir/${base}.o")
  done
  printf '%s\n' "${objs[@]}"
}

SF_ABS_CORE=()
for s in "${SF_CORE_SRCS[@]}"; do
  SF_ABS_CORE+=("$SF_SRC/$s")
done

# ==============================================================================
# 1. Build standalone Clang 23 CSPGO + Full-LTO stockfish-clang-avxvnni
# ==============================================================================
if [[ "$RELINK_LABELER" -eq 1 && -f "$BUILD_DIR/lbl_cspgo.profdata" ]]; then
  echo "=== [--relink-labeler] Rebuilding sf18_labeler with cached CSPGO profdata + Full LTO ==="
  LABELER_SRCS=("${SF_ABS_CORE[@]}" "$SRC_DIR/sf18_labeler.cpp")
  rm -rf "$BUILD_DIR/lbl_final_obj"
  compile_parallel "$BUILD_DIR/lbl_final_obj" -flto=full "-fprofile-use=$BUILD_DIR/lbl_cspgo.profdata" -- "${LABELER_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/lbl_final_obj" "${LABELER_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=full "-fprofile-use=$BUILD_DIR/lbl_cspgo.profdata" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/sf18_labeler")
  echo "Built: $BUILD_DIR/sf18_labeler"
  rm -rf "$BUILD_DIR/lbl_final_obj"
else
  echo "=== [1/2] Building stockfish-clang-avxvnni (Clang 23 + AVX-VNNI + BMI2 + CSPGO + Full LTO) ==="
  SF_UCI_SRCS=("${SF_ABS_CORE[@]}" "$SF_SRC/main.cpp")

  rm -rf "$BUILD_DIR/sf_pgo1" "$BUILD_DIR/sf_pgo2" "$BUILD_DIR/sf_final_obj"
  compile_parallel "$BUILD_DIR/sf_pgo1/obj" -flto=thin "-fprofile-generate=$BUILD_DIR/sf_pgo1/prof" -- "${SF_UCI_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/sf_pgo1/obj" "${SF_UCI_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=thin "-fprofile-generate=$BUILD_DIR/sf_pgo1/prof" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/sf_pgo1/stockfish")
  "$BUILD_DIR/sf_pgo1/stockfish" bench 16 1 12 >/dev/null 2>&1
  "$LLVM_PROFDATA" merge -output="$BUILD_DIR/sf_pgo1.profdata" "$BUILD_DIR/sf_pgo1/prof"/*.profraw

  compile_parallel "$BUILD_DIR/sf_pgo2/obj" -flto=thin "-fprofile-use=$BUILD_DIR/sf_pgo1.profdata" "-fcs-profile-generate=$BUILD_DIR/sf_pgo2/prof" -- "${SF_UCI_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/sf_pgo2/obj" "${SF_UCI_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=thin "-fprofile-use=$BUILD_DIR/sf_pgo1.profdata" "-fcs-profile-generate=$BUILD_DIR/sf_pgo2/prof" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/sf_pgo2/stockfish")
  "$BUILD_DIR/sf_pgo2/stockfish" bench 16 1 12 >/dev/null 2>&1
  "$LLVM_PROFDATA" merge -output="$BUILD_DIR/sf_cspgo.profdata" "$BUILD_DIR/sf_pgo1.profdata" "$BUILD_DIR/sf_pgo2/prof"/*.profraw

  compile_parallel "$BUILD_DIR/sf_final_obj" -flto=full "-fprofile-use=$BUILD_DIR/sf_cspgo.profdata" -- "${SF_UCI_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/sf_final_obj" "${SF_UCI_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=full "-fprofile-use=$BUILD_DIR/sf_cspgo.profdata" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/stockfish-clang-avxvnni")
  echo "Built: $BUILD_DIR/stockfish-clang-avxvnni"

  # ==============================================================================
  # 2. Build sf18_labeler (Clang 23 + AVX-VNNI + BMI2 + CSPGO + Full LTO)
  # ==============================================================================
  echo "=== [2/2] Building sf18_labeler (Clang 23 + AVX-VNNI + BMI2 + CSPGO + Full LTO) ==="
  LABELER_SRCS=("${SF_ABS_CORE[@]}" "$SRC_DIR/sf18_labeler.cpp")

  rm -rf "$BUILD_DIR/lbl_pgo1" "$BUILD_DIR/lbl_pgo2" "$BUILD_DIR/lbl_final_obj"
  compile_parallel "$BUILD_DIR/lbl_pgo1/obj" -flto=thin "-fprofile-generate=$BUILD_DIR/lbl_pgo1/prof" -- "${LABELER_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/lbl_pgo1/obj" "${LABELER_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=thin "-fprofile-generate=$BUILD_DIR/lbl_pgo1/prof" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/lbl_pgo1/sf18_labeler")
  "$BUILD_DIR/lbl_pgo1/sf18_labeler" --fens "$PGO_FENS" --threads 8 --hash-kb 1024 --pass1-nodes 60000 --pass2-nodes 20000 --pass2-multipv 4 --out-dir "$BUILD_DIR/lbl_pgo1/out" --out-jsonl "$BUILD_DIR/lbl_pgo1/out.jsonl"
  "$LLVM_PROFDATA" merge -output="$BUILD_DIR/lbl_pgo1.profdata" "$BUILD_DIR/lbl_pgo1/prof"/*.profraw

  compile_parallel "$BUILD_DIR/lbl_pgo2/obj" -flto=thin "-fprofile-use=$BUILD_DIR/lbl_pgo1.profdata" "-fcs-profile-generate=$BUILD_DIR/lbl_pgo2/prof" -- "${LABELER_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/lbl_pgo2/obj" "${LABELER_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=thin "-fprofile-use=$BUILD_DIR/lbl_pgo1.profdata" "-fcs-profile-generate=$BUILD_DIR/lbl_pgo2/prof" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/lbl_pgo2/sf18_labeler")
  "$BUILD_DIR/lbl_pgo2/sf18_labeler" --fens "$PGO_FENS" --threads 8 --hash-kb 1024 --pass1-nodes 60000 --pass2-nodes 20000 --pass2-multipv 4 --out-dir "$BUILD_DIR/lbl_pgo2/out"
  head -n 30 "$PGO_FENS" > "$BUILD_DIR/pgo_train_30.fen"
  "$BUILD_DIR/lbl_pgo2/sf18_labeler" --fens "$BUILD_DIR/pgo_train_30.fen" --threads 4 --hash-kb 1024 --pass1-nodes 60000 --pass2-nodes 20000 --early-stop --out-jsonl "$BUILD_DIR/lbl_pgo2/out_es.jsonl"
  "$LLVM_PROFDATA" merge -output="$BUILD_DIR/lbl_cspgo.profdata" "$BUILD_DIR/lbl_pgo1.profdata" "$BUILD_DIR/lbl_pgo2/prof"/*.profraw

  compile_parallel "$BUILD_DIR/lbl_final_obj" -flto=full "-fprofile-use=$BUILD_DIR/lbl_cspgo.profdata" -- "${LABELER_SRCS[@]}"
  mapfile -t OBJS < <(collect_objs "$BUILD_DIR/lbl_final_obj" "${LABELER_SRCS[@]}")
  (cd "$SF_SRC" && "$CXX" "${COMMON_FLAGS[@]}" -flto=full "-fprofile-use=$BUILD_DIR/lbl_cspgo.profdata" "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "$BUILD_DIR/sf18_labeler")
  echo "Built: $BUILD_DIR/sf18_labeler"

  # Cleanup intermediate PGO builds to keep disk tidy
  rm -rf "$BUILD_DIR/sf_pgo1" "$BUILD_DIR/sf_pgo2" "$BUILD_DIR/sf_final_obj" \
         "$BUILD_DIR/lbl_pgo1" "$BUILD_DIR/lbl_pgo2" "$BUILD_DIR/lbl_final_obj"
fi

echo "=== Verifying hardware AVX-VNNI & BMI2 instructions ==="
objdump -d "$BUILD_DIR/sf18_labeler" | grep -m 5 "vpdpbusd" || true
objdump -d "$BUILD_DIR/sf18_labeler" | grep -m 5 "pext" || true
echo "=== Compiler string check ==="
"$BUILD_DIR/stockfish-clang-avxvnni" compiler
