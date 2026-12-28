#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Check which files `scripts/install.sh --with-capi` puts in PREFIX, using a stub cargo on PATH
# that writes the release layout (tools, libraries and .d/.rlib leftovers) without compiling.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-runtime-test.XXXXXX")
trap 'rm -rf "$work"' EXIT

mkdir "$work/bin"
cat > "$work/bin/cargo" <<'STUB'
#!/bin/sh
set -eu
target=""
while [ "$#" -gt 0 ]; do
    if [ "$1" = --target-dir ]; then target=$2; shift 2; else shift; fi
done
mkdir -p "$target/release"
for b in dx_open_rt dx_open_llm dx_open_vlm dx_open_vision dx_open_vla dx_open_tts dx_open_ctc dx_open_rnnt dx_open_whisper dx_open_pack dx_open_prof; do
    printf '#!/bin/sh\nexit 0\n' > "$target/release/$b"
    chmod +x "$target/release/$b"
done
for f in libdx_open.so libdx_open.a libdx_open.d libdx_open.rlib; do
    : > "$target/release/$f"
done
STUB
chmod +x "$work/bin/cargo"

PATH="$work/bin:$PATH" bash "$here/scripts/install.sh" --with-capi \
    --prefix "$work/prefix" --target-dir "$work/target" >/dev/null
test -x "$work/prefix/bin/dx_open_rnnt"
test -x "$work/prefix/bin/dx_open_whisper"
test "$(readlink "$work/prefix/bin/whisper_dx")" = dx_open_whisper
test -x "$work/prefix/bin/dx_open_vision"

got=$(cd "$work/prefix" && find lib include -type f | sort | tr '\n' ' ')
want="include/dx_open.h lib/libdx_open.a lib/libdx_open.so "
if [[ $got != "$want" ]]; then
    echo "FAIL with-capi: got '$got', want '$want'" >&2
    exit 1
fi
echo "ok with-capi"
