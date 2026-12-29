#!/usr/bin/env python3
"""Collect the exact dependency notices from verified offline Rust sources."""
# SPDX-License-Identifier: MIT
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import tomllib


def collect(lock, vendor, output):
    packages = [p for p in tomllib.loads(lock.read_text())["package"] if "source" in p]
    texts = defaultdict(list)
    index = []
    for package in sorted(packages, key=lambda p: (p["name"], p["version"])):
        key = package["name"] + "-" + package["version"]
        root = vendor / key
        entry = tomllib.loads((root / "Cargo.toml").read_text())["package"]
        if (entry["name"], entry["version"]) != (package["name"], package["version"]):
            raise ValueError(f"Unexpected crate {key}")
        index.append(f"{key}  ({entry['license']})")
        found = False
        for path in sorted(root.rglob("*")):
            if not path.name.lower().startswith(("licen", "copying", "copyright", "notice", "unlicense")):
                continue
            if path.is_file() and not path.is_symlink():
                texts[path.read_bytes()].append(path.relative_to(vendor).as_posix())
                found = True
        if not found:
            if key != "r-efi-5.3.0":
                raise ValueError(f"No notices in {key}")
            index.append("  EFI target only. The crate declares the terms above in Cargo.toml.")
    if len(packages) != 80:
        raise ValueError("Unexpected registry inventory")
    with output.open("xb") as stream:
        stream.write(b"Rust dependencies of the Nemotron-H extension\n")
        stream.write(b"Includes build and target-specific packages in Cargo.lock.\n")
        stream.write(b"Each group below shares the same notice bytes.\n\n")
        stream.write("\n".join(index).encode("utf-8") + b"\n")
        for data, paths in sorted(texts.items(), key=lambda row: row[1]):
            stream.write(b"\n" + b"=" * 76 + b"\n")
            stream.write("\n".join(paths).encode("utf-8") + b"\n")
            stream.write(f"SHA256 {hashlib.sha256(data).hexdigest()}\n\n".encode())
            stream.write(data + b"\n")


if __name__ == "__main__":
    collect(*(Path(arg) for arg in sys.argv[1:]))
