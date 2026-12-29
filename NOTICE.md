# Origin and license notices

The original work by istitov and contributors in the extension, engines and
device programs is available under the [MIT license](LICENSE). Upstream
sources retain their own terms.

- The extension uses the C model extension API and development kit of
  [FastFlowLM 1.0.17](https://github.com/ROCm/FastFlowLM/tree/v1.0.17),
  copyright 2026 Advanced Micro Devices, Inc. It adds Nemotron-H providers
  and XDNA 2 programs. The shared and batched projections adapt FLM's
  Q4 and DMA primitives. Nano also uses the development kit's original
  matrix multiplication kernel. The XRT control programs are assembled
  during the build. This kit changes the development header for these
  engines to require those programs and omit the runtime assembler.
  FLM supplies the installed Q4NX reader and owns the accelerator device.
- The runtime includes FastFlowLM's complete `THIRD_PARTY_NOTICES.txt`.
  It contains the upstream license and notices for the bundled headers
  including minja and nlohmann/json. The source build takes the notices
  from the pinned upstream tree. Some upstream components are unused here.
- The extension links Hugging Face [Tokenizers](https://github.com/huggingface/tokenizers)
  0.21.4 with Oniguruma through a small Rust interface. See `Cargo.lock`
  for exact versions in the source kit. The runtime also supplies
  `RUST-NOTICES.txt` with the registry inventory and original notices
  from the verified archives, including the Unicode terms and Oniguruma.
- The vector exponential uses an adaptation of NumPy code. Keep the
  [NumPy copyright and license](LICENSE-NUMPY).
- The device builds use the [AIE API](https://github.com/jgmelber/aie_api/tree/2a4080598ff02a374b797bc04c3c9f44c95a2b3e)
  headers under [MIT](LICENSE-AIE-API). XRT headers carry their own
  [notices](NOTICE-XRT.txt). The FLM installation, XRT, drivers, OpenBLAS,
  OpenSSL and compiler toolchains remain separate system dependencies.

The extension contains no model weights, model tokenizer files, credentials
or training data. The two linked model repositories supply their own
licenses. The Lightning conversion carries NVIDIA's OpenMDW 1.1 terms.
This independent project has no affiliation with AMD, NVIDIA or Framework.
