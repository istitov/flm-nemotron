#!/usr/bin/env python3
"""Stage two pinned Linux XRT engines and generate the stock FLM catalog."""
# SPDX-License-Identifier: MIT
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write("\n")


def array(name, records):
    result = f"constexpr Pin {name}[] = {{\n"
    for record in records:
        filename, size, sha = (record[k] for k in ("path", "size", "sha256"))
        if not (re.fullmatch("[a-z0-9._]+", filename) and size > 0
                and re.fullmatch("[a-f0-9]{64}", sha)):
            raise ValueError(f"Bad file pin {filename}")
        result += f'    {{"{filename}", {size}LL, "{sha}"}},\n'
    return result + "};\n"


def stage(inventory, libraries, root, images, pins):
    manifest = json.loads(inventory.read_text())
    programs = {
        "nano": ("nemotron3-nano", "4b", ("mm", "q8", "shared")),
        "lightning": ("nemotron3.5-lightning", "30b-a3b", ("recurrence", "router", "shared")),
    }
    if manifest["schema_version"] != 1 or len(manifest["models"]) != 2:
        raise ValueError("Expected the two supported Nemotron-H models")
    root.mkdir()
    code = ""
    for key, (family, size, kernels) in programs.items():
        entry = manifest["models"][family][size]
        provider = "nemotron-" + key + "-xdna2"
        if entry["details"]["family"] != "nemotron-h" or entry["backend"] != "flm":
            raise ValueError(f"Unexpected model type for {family}")
        # In 1.0.17 file_sources opts into pinned upstream verification even
        # without URL overrides. In particular Lightning has no flm_version
        # field. Keep the actual runtime floor and original config.json.
        entry.update(frontend_provider=provider, backend_provider=provider,
                     label=["chat"], tools=False, file_sources={},
                     max_bench_length=8192 if key == "nano" else 4096)
        entry["details"]["think"] = False
        records = entry["file_records"]
        if ([r["path"] for r in records] != entry["files"]
                or sum(r["size"] for r in records) != entry["size"]
                or entry["flm_min_version"] != "1.0.17"
                or entry["supported_platforms"] != ["aie2p"]
                or entry["max_prefill_len"] != 256):
            raise ValueError(f"Unexpected catalog geometry for {family}")
        code += array(key + "_model", records)
        assets = root / "assets" / key
        assets.mkdir(parents=True)
        folder = images / entry["name"]
        data = []
        for image in kernels:
            file = folder / (image + ".xclbin")
            if not file.is_file() or file.is_symlink() or not 0 < file.stat().st_size <= 4 << 20:
                raise ValueError(f"Missing XDNA 2 program {file}")
            shutil.copyfile(file, assets / file.name)
            sha = digest(assets / file.name)
            data.append({"path": file.name, "size": file.stat().st_size, "sha256": sha})
            if key == "lightning" and image == "shared":
                binary = (libraries / "libnemotron_lightning_npu.so").read_bytes()
                if sha.encode() not in binary or b"FLM_LIGHTNING_EXPERT_IO" not in binary:
                    raise ValueError("Need the matching XRT Lightning -r4 library and program")
        code += array(key + "_programs", data)
    with pins.open("x", encoding="ascii") as out:
        out.write(code)
    for name in ("libnemotron_npu.so", "libnemotron_lightning_npu.so"):
        shutil.copyfile(libraries / name, root / name)
    write_json(root / "model-list.json", manifest)
    write_json(root / "manifest.json", {
        "schema_version": 1, "name": "nemotron-xdna2", "version": "0.1.1",
        "library": "nemotron-xdna2.so", "asset_root": "assets", "catalog": "model-list.json",
    })


if __name__ == "__main__":
    stage(*(Path(arg).resolve() for arg in sys.argv[1:]))
