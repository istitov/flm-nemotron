#!/bin/bash
# SPDX-License-Identifier: MIT
# Offline rebuild of the two XRT engines and FLM ABI v1 adapter.
set -euo pipefail
umask 077
if (( $# < 2 )); then
    echo "Usage: bash build.sh NEW_WORKDIR DISTFILES [prepare|programs|engines|text|extension|check] ..." >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
work=$(realpath -m "$1")
dist=$(realpath -e "$2")
shift 2
if (( $# == 0 )); then set -- prepare programs engines text extension check; fi
if [[ $work == *[[:space:]]* ]]; then
    echo "Choose a build directory without whitespace for the FLM development kit" >&2
    exit 2
fi
export TMPDIR="$work/tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export CARGO_HOME="$work/cargo" CARGO_TARGET_DIR="$work/target" CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=1
FLM_SDK=$(realpath -e "${FLM_SDK:-/opt/fastflowlm}")
export FLM_SDK
# Gentoo uses lib64. The Ubuntu XRT package installs in lib.
q4lib="$FLM_SDK/lib64"
if [[ ! -s $q4lib/libq4_npu_eXpress.so ]]; then q4lib="$FLM_SDK/lib"; fi
if [[ ! -s $q4lib/libq4_npu_eXpress.so ]]; then
    echo "Missing libq4_npu_eXpress.so in $FLM_SDK/lib64 or $FLM_SDK/lib" >&2
    exit 1
fi
export XRT_INCLUDE=${XRT_INCLUDE:-/usr/include/xrt}
export OPENBLAS_INCLUDE=${OPENBLAS_INCLUDE:-/usr/include/openblas}
cc=${CXX:-g++}
root="$work/stock"
kit="$root/flm-dev-kit"
out="$work/runtime"
images="$work/xclbins"
nano=NVIDIA-Nemotron-3-Nano-4B-NPU2
lt=NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NPU2
prepare() {
    (cd "$here"; sha256sum --strict --quiet -c SHA256SUMS)
    (cd "$dist"; b2sum --strict -c "$here/flm.b2")
    mkdir "$work"
    mkdir "$TMPDIR" "$root"
    tar --strip-components=1 --no-same-owner --no-same-permissions -C "$root" -xf "$dist/fastflowlm-1.0.17.tar.gz"
    # Each engine binds the checked program table before creating a kernel.
    # A missing binding must not silently reassemble a command at runtime.
    python3.14 -IB - "$kit/FLM_DLL/include/npu_utils/npu_utils.hpp" <<'PY'
import hashlib
from pathlib import Path
import sys
header = Path(sys.argv[1])
raw = header.read_bytes()
original = b"            elf_buf_size = this->_gen_elf(&elf_buf, data);"
if hashlib.sha256(raw).hexdigest() != "875bfc6508bfbdb8774ac32041e146d3263277fcf845206f214144a03275ee5c" or raw.count(original) != 1:
    raise ValueError("Unexpected FLM development header")
header.write_bytes(raw.replace(original, b'            throw std::runtime_error("Nemotron requires a prebuilt control program");'))
PY
    for dir in FLM_DLL/detail/nemotron_npu FLM_DLL/detail/nemotron_lightning_npu \
               FLM_Xclbin/NemotronNano FLM_Xclbin/NemotronLightning; do
        test ! -e "$kit/$dir"
        cp -R "$here/flm-dev-kit/$dir" "$kit/$dir"
    done
    python3.14 -IB "$here/vendor.py" "$here/Cargo.lock" "$CARGO_HOME" "$dist"
}
programs() {
    local unit name file
    for name in shared q8 mm; do
        unit="$kit/FLM_Xclbin/NemotronNano/$name"
        flm-aie make -C "$unit" -j1 MODEL_TYPE=NANO_4B bitstream
        file=lm_head
        if [[ $name == mm ]]; then file=dequant_mm; fi
        install -Dm644 "$unit/build/NANO_4B/xclbins/$file.xclbin" "$images/$nano/$name.xclbin"
    done
    unit="$kit/FLM_Xclbin/NemotronLightning/paired"
    flm-aie make -C "$unit" -j1 MODEL_TYPE=LIGHTNING_30B bitstream
    install -Dm644 "$unit/build/LIGHTNING_30B/xclbins/lm_head.xclbin" "$images/$lt/shared.xclbin"
    for name in recurrence router; do
        unit="$kit/FLM_Xclbin/NemotronLightning/$name"
        flm-aie make -C "$unit" -j1 MODEL_TYPE=LIGHTNING_30B bitstream
        install -Dm644 "$unit/build/LIGHTNING_30B/xclbins/$name.xclbin" "$images/$lt/$name.xclbin"
    done
}
engines() {
    local name
    for name in nemotron_npu nemotron_lightning_npu; do
        make -j1 -C "$kit/FLM_DLL/detail/$name" CXX="$cc" FLM_USE_HRX=0 \
            XRT_ROOT="${XRT_ROOT:-/usr}" AIEBU="${AIEBU:-/usr/lib64/libaiebu.a}" \
            Q4_LIB_DIR="$q4lib" FINAL_LIB_DIR="$work/lib" \
            CPPFLAGS="-I$XRT_INCLUDE -I$OPENBLAS_INCLUDE -ffile-prefix-map=$work=/build" \
            PAIR_IMAGE="$images/$lt/shared.xclbin"
    done
}
text() {
    export RUSTFLAGS="--remap-path-prefix=$CARGO_HOME=/src/cargo --remap-path-prefix=$here=/src/nemotron --remap-path-prefix=$CARGO_TARGET_DIR=/build/text -C relocation-model=pic"
    export CFLAGS="-O2 -fPIC -ffile-prefix-map=$CARGO_HOME=/src/cargo -ffile-prefix-map=$CARGO_TARGET_DIR=/build/text"
    cargo build --frozen --lib --release --jobs 1 --manifest-path "$here/Cargo.toml"
}
extension() {
    bash "$here/adapter.sh" "$root" "$root" "$work/lib" "$images" "$here/models.json" \
        "$CARGO_TARGET_DIR/release/libnemotron_text.a" "$work/objects" "$out" "$q4lib"
    cp "$here"/{README.md,NOTICE.md,LICENSE,LICENSE-NUMPY,NOTICE-XRT.txt,LICENSE-AIE-API} "$out/"
    cp "$root/THIRD_PARTY_NOTICES.txt" "$out/"
    python3.14 -IB "$here/notices.py" "$here/Cargo.lock" "$CARGO_HOME/vendor" "$out/RUST-NOTICES.txt"
    (cd "$out"; find . -type f ! -name SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
}
check() {
    (cd "$out"; sha256sum --strict -c SHA256SUMS)
    LD_LIBRARY_PATH="$q4lib" ldd -r "$out/nemotron-xdna2.so" > "$work/linked.txt"
    if grep -E 'not found|undefined symbol' "$work/linked.txt"; then exit 1; fi
    for engine in "$out"/libnemotron*.so; do
        if LC_ALL=C grep -aqF 'aiebu_assembler_get_elf' "$engine"; then
            echo "Unexpected runtime AIEBU dependency in $engine" >&2
            exit 1
        fi
    done
    grep -F 'libq4_npu_eXpress.so =>' "$work/linked.txt"
    grep -F 'libxrt_coreutil.so' "$work/linked.txt"
}
for action; do
    case "$action" in
        prepare|programs|engines|text|extension|check) "$action" ;;
        *) echo "Unknown step $action" >&2; exit 2 ;;
    esac
done
