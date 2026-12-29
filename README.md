# Nemotron-H for stock FastFlowLM 1.0.17

This optional Linux XRT extension adds two Q4NX tags to FastFlowLM when
you pass its manifest. The model runs inside the existing `flm` process.
The extension needs no Python service, extra launcher or replacement
FLM executable.

| Tag | Checkpoint | Approximate download | Maximum context |
|---|---|---:|---:|
| `nemotron3-nano:4b` | [Nano 4B](https://huggingface.co/jeremyfowers/NVIDIA-Nemotron-3-Nano-4B-NPU2) | 3.35 GB | 8,192 |
| `nemotron3.5-lightning:30b-a3b` | [Lightning 30B-A3B](https://huggingface.co/istitov/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NPU2) | 22.16 GB | 8,192 |

The target is a Linux XDNA 2 system with the XRT build of FastFlowLM 1.0.17,
a CPU with x86-64-v4 and AVX-512 BF16, the matching XRT and XDNA plugin,
OpenBLAS, OpenSSL and compatible C++ and OpenMP runtimes. We tested on a
Gentoo Framework 13 with Ryzen AI 9 HX 370 and XRT 2.21.75. Check the
library requirements of your archive before loading it. OpenSSL and
libstdc++ versions can differ between distributions. Use the source kit
to rebuild against your system libraries. HRX and Windows are outside
the scope of this extension.

Version 0.1.1 changes the rounding of one step in Lightning's
softplus calculation for closer agreement between Linux math libraries.
The weights, tokenizer, six device programs and command syntax are
unchanged. Use one complete runtime directory per version.

## Use the runtime directory

An FLM extension contains executable native code. Review it and verify the
source of the archive before loading it. Only use matching files from one
build. In a terminal inside the extracted runtime directory run

```bash
sha256sum --strict -c SHA256SUMS
ext="$PWD/manifest.json"
flm version
flm list --model-extension "$ext"
```

Connect AC power, use an executable local filesystem and keep the NPU free
for one session at a time. Leave enough space on a fast local SSD for the
model cache. Keep the laptop cool and monitor memory during inference.
The extension does not supervise the system. The test machine used two
logical CPUs with these thread settings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
tag=nemotron3-nano:4b
flm pull "$tag" --model-extension "$ext" --dry-run
flm pull "$tag" --model-extension "$ext"
flm run "$tag" --model-extension "$ext"
```

Use `/clear` to reset and `/bye` to quit. Stock FLM keeps its usual
history and settings. The manifest adds these tags for the current
command only. Omitting the flag uses the usual catalog again.

For Lightning set `tag=nemotron3.5-lightning:30b-a3b` and repeat the
pull and run commands. Access to the checkpoint is required. The catalog
pins the original model revisions and downloads data only. It never
fetches the extension as part of a model pull. The runtime verifies
all model files and its own device images on each load.

For local HTTP requests exit chat first, then run

```bash
flm serve "$tag" --model-extension "$ext" --host 127.0.0.1 --port 19251
```

Supply the complete message list on each request. The default window is
4,096 tokens including the answer. Set `--ctx-len` before loading to
change it, up to 8,192 tokens. Count both the prompt and requested
answer when choosing the window.
Prompts may exceed 256 tokens. Nano processes up to 256 tokens at a
time internally. Lightning groups routed work over up to 1,024 tokens.

For a short benchmark run
`flm bench "$tag" --ctx-len 1024 --bench-iterations 1 --model-extension "$ext"`.
FLM 1.0.17 requests an 8,192-token capacity even for this one stage.
The Lightning catalog caps the benchmark sweep at 4,096 tokens. The
ordinary chat and server defaults stay at 4,096. Large prompts need
more time, memory and cooling.

## Optional Lightning settings

By default XDNA 2 handles projections, expert routing and the recurrent
scan with a buffered reader and six cached expert pairs per layer.
For a fast internal Linux NVMe filesystem supporting aligned direct
reads, try this in a fresh shell with the same thread settings.

```bash
export FLM_LIGHTNING_PLACEMENT=cpu-experts
export FLM_LIGHTNING_CACHE_PAIRS=32
export FLM_LIGHTNING_EXPERT_IO=direct
flm run nemotron3.5-lightning:30b-a3b --model-extension "$PWD/manifest.json"
```

This moves routed experts, routing and scan to the CPU. The dense and
vocabulary projections still need the NPU. Omit the cache setting to
reduce memory use. If the disk rejects direct reads, unset
`FLM_LIGHTNING_EXPERT_IO` and restart. To restore all defaults use

```bash
unset FLM_LIGHTNING_PLACEMENT FLM_LIGHTNING_CACHE_PAIRS FLM_LIGHTNING_EXPERT_IO
```

## Limitations

- Only these two pinned conversions and direct text responses are supported.
  No image, audio, tool calling, reasoning mode or speculative decoding.
  Optional tool definitions are omitted. Send plain text messages.
- If the previous terminal response was cut short, start a new conversation
  with `/clear`. FLM's extension interface does not expose a sampled token
  that never entered the engine. A terminal follow-up cannot safely recover it.
- A stock build already containing either tag will reject a duplicate.
  Use the built-in tag on a patched installation that includes it.
- This is an experimental community project. Verify generated answers.
  See [notices](NOTICE.md) for attribution and model terms.
