#!/bin/bash
# SPDX-License-Identifier: MIT
# Build the small C ABI adapter against stock FLM. Engines are built separately.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
# GCC resolves include directory symlinks before expanding __FILE__.
# Pass physical paths to both the include search and prefix maps.
stock=$(realpath -e "$1")
engine=$(realpath -e "$2")
libs=$3
programs=$4
inventory=$5
rust=$6
obj=$(realpath -m "$7")
out=$8
q4lib=$(realpath -e "$9")
test -s "$q4lib/libq4_npu_eXpress.so"
cxx=${CXX:-g++}
dll="$engine/flm-dev-kit/FLM_DLL"
sdk=$(realpath -e "${FLM_SDK:-/opt/fastflowlm}")
xr=${XRT_INCLUDE:-/usr/include/xrt}
blas=${OPENBLAS_INCLUDE:-/usr/include/openblas}
cmp "$sdk/include/AutoModel/model_extension.h" "$stock/src/include/AutoModel/model_extension.h"
printf '%s  %s\n' ed4a19e55054bc23dc2f6851eb4e618463a93fd96080cb9a60c67c0fcb7c7425 "$sdk/include/AutoModel/model_extension.h" \
    4dde408a6f35526ecdb79778f9c52c92f294669fc0b108efc447facf6e4e512a "$inventory" | sha256sum --strict -c -
test -s "$rust"
mkdir -p "$obj"
python3.14 -IB "$here/catalog.py" "$inventory" "$libs" "$out" "$programs" "$obj/pins.inc"
common=(-std=c++20 -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -fno-gnu-unique
        -fno-fast-math -ffp-contract=off -fstack-protector-strong -pthread -Wall -Wextra
        "-ffile-prefix-map=$here=/src/nemotron" "-ffile-prefix-map=$obj=/build/extension"
        "-ffile-prefix-map=$stock=/src/stock" "-ffile-prefix-map=$engine=/src/engine"
        "-ffile-prefix-map=$sdk=/sdk"
        -I"$obj" -I"$sdk/include" -isystem "$stock/src/include")
"$cxx" "${common[@]}" -c "$here/register.cpp" -o "$obj/register.o"
"$cxx" "${common[@]}" -c "$here/identity.cpp" -o "$obj/identity.o"
"$cxx" "${common[@]}" -include climits -march=x86-64-v4 -mavx512bf16 -fopenmp \
    -isystem "$xr" -isystem "$blas" -I"$dll/detail/nemotron_lightning_npu" \
    -isystem "$dll/detail/q4nx" -isystem "$dll/include" \
    -c "$here/backend.cpp" -o "$obj/backend.o"
"$cxx" "${common[@]}" -c "$here/frontend.cpp" -o "$obj/frontend.o"
"$cxx" -shared -pthread -Wl,-z,defs,-z,now,-z,relro,-z,noexecstack -Wl,-Bsymbolic-functions \
    -Wl,--version-script="$here/exports.map" -Wl,-rpath,'$ORIGIN' \
    "$obj"/{register,identity,frontend,backend}.o "$rust" -L"$out" -Wl,-rpath-link,"$q4lib" \
    -lnemotron_lightning_npu -lnemotron_npu -lxrt_coreutil -lcrypto -ldl \
    -o "$out/nemotron-xdna2.so"
test "$(nm -D --defined-only "$out/nemotron-xdna2.so" | awk '{print $3}')" = flm_model_extension_query_v1
