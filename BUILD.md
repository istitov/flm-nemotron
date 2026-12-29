# Rebuild the FLM extension offline

The source archive includes the extension, both engines, the sources for six XDNA 2
device programs, model file metadata and a pinned Rust dependency lock.
It contains no weights or prebuilt libraries. The build reuses the XRT
SDK and Q4NX shared library of a stock FastFlowLM 1.0.17 installation.
It compiles the new engines and leaves the existing client untouched.
The build changes one branch in a temporary copy of the development kit
so a missing control program raises an error. Only the build tools
need the AIEBU assembler.

In this extension both engines allow up to 8,192 tokens. The stock
benchmark requests at least this capacity for multi-turn models.
Lightning keeps its usual 4,096-token default and processes at most
1,024 tokens per expert window. Its KV storage grows with the input.

The offline control generators target baseline x86-64. Inference still
requires x86-64-v4 and AVX-512 BF16. Your build tools and system
libraries must also support the build host. The generators link with
the specified AIEBU archive without adding a Boost.Filesystem link flag.

## Requirements

- Linux x86-64-v4 with AVX-512 BF16. Install FastFlowLM 1.0.17 with XRT,
  its extension SDK and shared libraries. The example uses
  `FLM_SDK=/opt/fastflowlm` with `include/AutoModel/model_extension.h`
  and `libq4_npu_eXpress.so`. The build searches the SDK's `lib64`
  directory first, then `lib`. The official Ubuntu 24.04 XRT package
  uses the second path. The build checks the hashes of the conversion
  metadata and the ABI header.
- The system XRT development files, AIEBU, Boost, OpenBLAS, OpenSSL,
  GNU Make, an x86-64 C++20 compiler, Rust, Cargo, Python 3.14, tar
  and zstd. Set `XRT_ROOT`, `XRT_INCLUDE`, `OPENBLAS_INCLUDE` and
  `AIEBU` if the system paths differ. The tested host uses
  `/usr`, `/usr/include/xrt`, `/usr/include/openblas` and
  `/usr/lib64/libaiebu.a`.
- The version 1.0.17 FLM MLIR-AIE and Peano toolchain with the
  `flm-aie` wrapper. It supplies the compiler tools, Python bindings
  and the MLIR_AIE_INSTALL_DIR and PEANO_INSTALL_DIR variables to make.
- One local directory containing the [FastFlowLM release source](https://github.com/ROCm/FastFlowLM/archive/refs/tags/v1.0.17.tar.gz)
  named `fastflowlm-1.0.17.tar.gz` and the 80 registry archives in
  `Cargo.lock`, named `NAME-VERSION.crate`. The build verifies the
  release digest in `flm.b2` and every registry checksum.

On Ubuntu 24.04 the XRT 2.25 development package uses the multiarch
library directory. For the pthread variant of OpenBLAS, set

```bash
export AIEBU=/usr/lib/x86_64-linux-gnu/libaiebu.a
export OPENBLAS_INCLUDE=/usr/include/x86_64-linux-gnu/openblas-pthread
```

These settings cover the library layout. You still need the matching
development tools and `flm-aie` wrapper for the device programs.

## Build and verify

Run inside an extracted source kit. Use a fresh path with no spaces
for the upstream makefiles. Leave the system installation untouched.

```bash
sha256sum --strict -c SHA256SUMS
base=$(mktemp -d)
work="$base/build"
export CXX=g++ FLM_SDK=/opt/fastflowlm
bash build.sh "$work" "${DISTDIR:?set DISTDIR to the offline archive directory}"
(cd "$work/runtime" && sha256sum --strict -c SHA256SUMS)
flm list --model-extension "$work/runtime/manifest.json"
```

All runtime files must stay together when moving the directory. XCLBIN
identifiers can change on each build. The host checks the actual images
and model inputs before loading an engine. The manifests therefore describe
a particular build. Keep the matching binaries, images and metadata together.

For a staged build, call `build.sh` with the same two paths and one
or more step names, in order. The steps are `prepare`, `programs`,
`engines`, `text`, `extension`, and `check`. The first step needs an
unused build directory. The extension step needs a new output directory.

## Optional tokenizer checks

Install the Python packages `tokenizers` and `jinja2` for this comparison.
The check uses the pinned tokenizer and template from the relevant
download. It does not open XRT or read model weights. Run it before
removing the build directory.

```bash
"$CXX" -std=c++20 -O1 -fvisibility=hidden -I"$FLM_SDK/include" \
    -I"$work/stock/src/include" check.cpp "$work/objects/identity.o" \
    "$work/objects/frontend.o" "$work/target/release/libnemotron_text.a" \
    -pthread -ldl -lcrypto -o "$work/check"
export TOKENIZERS_PARALLELISM=false
python3.14 -IB test.py "$work/check" nano "$nano_model"
python3.14 -IB test.py "$work/check" lightning "$lightning_model"
```

Set `nano_model` and `lightning_model` to the corresponding model
directories before running a comparison. The check covers every vocabulary
entry including partial UTF-8 bytes, one- and two-turn formatting, raw
text and rejected inputs. See [the usage guide](README.md) to run FLM.
