#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#
# Compare the Rust runtime with the last C++ runtime (tag cpp-runtime-3.2.2, or prebuilt
# C++ binaries) on a DX-M1. Builds both sides, runs every check with each, and compares
# the output files byte for byte.
#
#   tools/parity.sh [--work DIR] [--wrap CMD] [--rust DIR] [--cpp DIR] [--cpp-ref REF]
#                   [--cpp-llm PATH] [--cpp-vlm PATH] CHECK...
#
# CHECK is one of
#   vision:MODEL:INPUT_DIR:FRAMES   dx_open_rt --run on FRAMES frames; every output file compared
#   llm:PACK:GRAPHS:IDS             dense decoder: teacher-forced logits (when IDS has a second
#                                   line) and 128 greedy tokens
#   lfm3:PACK:GRAPHS:IDS            the same with --lfm3; Rust runs with --compat-3.0
#   vlm:PACK:GRAPHS:IDS[:CTX[:OPTS]] dx_open_vlm: logits of every traced row (when IDS has a
#                                   second line) and 64 greedy tokens; OPTS is a comma list of
#                                   prefill (batched prefill, then the continuation rows) and
#                                   outliers
#
# --work DIR      build and output directory (default /tmp/dx-parity)
# --wrap CMD      prefix for every device command, such as a lock wrapper
# --rust DIR      use prebuilt Rust dx_open_rt, dx_open_llm and dx_open_vlm from DIR
# --cpp DIR       use prebuilt C++ dx_open_rt, dx_open_llm and dx_open_vlm from DIR
# --cpp-ref REF   git ref to archive C++ sources from (default cpp-runtime-3.2.2)
# --cpp-llm PATH  prebuilt C++ dx_open_llm to compare with
# --cpp-vlm PATH  prebuilt C++ dx_open_vlm to compare with
#
# The C++ side is built as the dense bit-exactness claim requires: CMake with
# -DDX_OPEN_NATIVE=ON (GCC 15.2 on a Zen 5 host for the documented results). Without CMake
# the same flags are passed to g++ directly. Exit status 1 if any check differs.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
work=/tmp/dx-parity
wrap=""
cpp_ref="cpp-runtime-3.2.2"
cpp_llm=""
cpp_vlm=""
rust_dir=""
cpp_dir=""
checks=()
while [ $# -gt 0 ]; do
    case $1 in
        --work) work=$2; shift 2 ;;
        --wrap) wrap=$2; shift 2 ;;
        --cpp-ref) cpp_ref=$2; shift 2 ;;
        --cpp-llm) cpp_llm=$2; shift 2 ;;
        --cpp-vlm) cpp_vlm=$2; shift 2 ;;
        --rust) rust_dir=$2; shift 2 ;;
        --cpp) cpp_dir=$2; shift 2 ;;
        -h|--help) sed -n '4,32p' "$0"; exit 0 ;;
        *) checks+=("$1"); shift ;;
    esac
done
[ ${#checks[@]} -gt 0 ] || { sed -n '4,32p' "$0"; exit 2; }
mkdir -p "$work"
work=$(cd "$work" && pwd)

need_rt=0
need_llm=0
need_vlm=0
for check in "${checks[@]}"; do
    case ${check%%:*} in
        vision) need_rt=1 ;;
        llm|lfm3) need_llm=1 ;;
        vlm) need_vlm=1 ;;
    esac
done

cpp="$work/cpp"
if [ -n "$cpp_dir" ]; then
    cpp_rt="$cpp_dir/dx_open_rt"
    cpp_llm=${cpp_llm:-$cpp_dir/dx_open_llm}
    cpp_vlm=${cpp_vlm:-$cpp_dir/dx_open_vlm}
else
    need_build=0
    [ "$need_rt" = 1 ] && [ ! -x "$cpp/build/dx_open_rt" ] && need_build=1
    [ "$need_llm" = 1 ] && [ -z "$cpp_llm" ] && [ ! -x "$cpp/build/dx_open_llm" ] && need_build=1
    [ "$need_vlm" = 1 ] && [ -z "$cpp_vlm" ] && [ ! -x "$cpp/build/dx_open_vlm" ] && need_build=1
    if [ "$need_build" = 1 ]; then
        if ! git -C "$repo" rev-parse --verify --quiet "$cpp_ref^{tree}" >/dev/null; then
            echo "parity.sh: git ref '$cpp_ref' not found; pass --cpp, --cpp-llm or --cpp-vlm" >&2
            exit 2
        fi
        rm -rf "$cpp" && mkdir -p "$cpp"
        git -C "$repo" archive "$cpp_ref" runtime | tar -x -C "$cpp"
        if command -v cmake >/dev/null; then
            cmake -S "$cpp/runtime" -B "$cpp/build" -DCMAKE_BUILD_TYPE=Release -DDX_OPEN_NATIVE=ON >/dev/null
            cmake --build "$cpp/build" --parallel >/dev/null
        else
            (cd "$cpp/runtime"
             o="-O3 -DNDEBUG -std=c++20"
             n="-march=native -fopenmp-simd -DDX_OPEN_SIMD"
             g++ $o -c dx_open_rt.cpp -o dx_open_rt.o
             mkdir -p ../build
             if [ "$need_rt" = 1 ]; then
                 g++ $o -c dx_open_rt_cli.cpp -o dx_open_rt_cli.o
                 g++ dx_open_rt_cli.o dx_open_rt.o -o ../build/dx_open_rt
             fi
             if [ "$need_llm" = 1 ] && [ -z "$cpp_llm" ]; then
                 g++ $o $n -c dx_open_llm.cpp -o dx_open_llm.o
                 g++ $o $n -ffp-contract=off -c lfm3.cpp -o lfm3.o
                 g++ dx_open_llm.o lfm3.o dx_open_rt.o -o ../build/dx_open_llm
             fi
             if [ "$need_vlm" = 1 ] && [ -z "$cpp_vlm" ]; then
                 g++ $o $n -fopenmp -c dx_open_vlm.cpp -o dx_open_vlm.o
                 g++ -fopenmp dx_open_vlm.o dx_open_rt.o -o ../build/dx_open_vlm
             fi)
        fi
    fi
    cpp_rt="$cpp/build/dx_open_rt"
    cpp_llm=${cpp_llm:-$cpp/build/dx_open_llm}
    cpp_vlm=${cpp_vlm:-$cpp/build/dx_open_vlm}
fi

# Rust from this checkout.
if [ -n "$rust_dir" ]; then
    rust_rt="$rust_dir/dx_open_rt" rust_llm="$rust_dir/dx_open_llm" rust_vlm="$rust_dir/dx_open_vlm"
else
    # From the repository: cargo reads .cargo/config.toml (AVX2, FMA) from the working directory.
    (cd "$repo" && cargo build --release --quiet --manifest-path runtime/Cargo.toml --target-dir "$work/rust")
    r="$work/rust/release"
    rust_rt="$r/dx_open_rt" rust_llm="$r/dx_open_llm" rust_vlm="$r/dx_open_vlm"
fi

failed=0
report() {  # report NAME FILE_A FILE_B
    if cmp -s "$2" "$3"; then echo "identical  $1"; else echo "DIFFER     $1"; failed=1; fi
}

n=0
for check in "${checks[@]}"; do
    n=$((n + 1))
    IFS=: read -r kind a b c d e <<< "$check"
    out="$work/out/$n-$kind"
    rm -rf "$out" && mkdir -p "$out/cpp" "$out/rust"
    case $kind in
        vision)
            $wrap "$cpp_rt" --run "$a" "$b" "$out/cpp" "$c" > "$out/cpp.log"
            $wrap "$rust_rt" --run "$a" "$b" "$out/rust" "$c" > "$out/rust.log"
            files=0 diff=0
            for f in "$out"/cpp/*.bin; do
                files=$((files + 1))
                cmp -s "$f" "$out/rust/$(basename "$f")" || diff=$((diff + 1))
            done
            [ "$(find "$out/rust" -name '*.bin' | wc -l)" = "$files" ] || diff=$((diff + 1))
            if [ "$diff" = 0 ]; then
                echo "identical  $(basename "$a"): $files output files"
            else
                echo "DIFFER     $(basename "$a"): $diff of $files output files"; failed=1
            fi ;;
        llm|lfm3)
            extra=(); rextra=()
            [ "$kind" = lfm3 ] && { extra=(--lfm3); rextra=(--lfm3 --compat-3.0); }
            stem=$(basename "${c%.*}")
            base=(--pack "$a" --graphs "$b" --ctx "${d:-1024}" --ids "$c")
            if [ "$(wc -l < "$c")" -ge 2 ]; then
                $wrap "$cpp_llm" "${base[@]}" "${extra[@]}" --trace --continuation-only --output "$out/cpp/trace" > "$out/cpp-trace.log"
                $wrap "$rust_llm" "${base[@]}" "${rextra[@]}" --trace --continuation-only --output "$out/rust/trace" > "$out/rust-trace.log"
                report "$stem logits" "$out/cpp/trace/$stem.logits.f32" "$out/rust/trace/$stem.logits.f32"
            fi
            head -n 1 "$c" > "$out/prompt.ids"
            base=(--pack "$a" --graphs "$b" --ctx "${d:-1024}" --ids "$out/prompt.ids" --max-new 128)
            $wrap "$cpp_llm" "${base[@]}" "${extra[@]}" --output "$out/cpp/gen" > "$out/cpp-gen.log"
            $wrap "$rust_llm" "${base[@]}" "${rextra[@]}" --output "$out/rust/gen" > "$out/rust-gen.log"
            report "$stem tokens" "$out/cpp/gen/prompt.tokens" "$out/rust/gen/prompt.tokens" ;;
        vlm)
            opts=(); trace=(--trace)
            case ",${e:-}," in *,prefill,*) opts+=(--prefill); trace=(--trace --continuation-only) ;; esac
            case ",${e:-}," in *,outliers,*) opts+=(--outliers) ;; esac
            stem=$(basename "${c%.*}")
            base=(--pack "$a" --graphs "$b" --ctx "${d:-320}" "${opts[@]}")
            if [ "$(wc -l < "$c")" -ge 2 ]; then
                $wrap "$cpp_vlm" "${base[@]}" --ids "$c" "${trace[@]}" --output "$out/cpp/trace" > "$out/cpp-trace.log"
                $wrap "$rust_vlm" "${base[@]}" --ids "$c" "${trace[@]}" --output "$out/rust/trace" > "$out/rust-trace.log"
                report "$stem logits" "$out/cpp/trace/$stem.logits.f32" "$out/rust/trace/$stem.logits.f32"
            fi
            head -n 1 "$c" > "$out/prompt.ids"
            $wrap "$cpp_vlm" "${base[@]}" --ids "$out/prompt.ids" --max-new 64 --output "$out/cpp/gen" > "$out/cpp-gen.log"
            $wrap "$rust_vlm" "${base[@]}" --ids "$out/prompt.ids" --max-new 64 --output "$out/rust/gen" > "$out/rust-gen.log"
            report "$stem tokens" "$out/cpp/gen/prompt.tokens" "$out/rust/gen/prompt.tokens" ;;
        *) echo "unknown check $check" >&2; exit 2 ;;
    esac
done
exit $failed
