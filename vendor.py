#!/usr/bin/env python3
"""Materialize only the Rust packages pinned by the Gentoo tokenizer lock."""

import argparse
import hashlib
import json
import tarfile
import tomllib
from pathlib import Path


def vendor(lock, home, caches):
    packages = tomllib.loads(lock.read_text())["package"]
    vendor_dir = home / "vendor"
    vendor_dir.mkdir(parents=True, exist_ok=False)
    for package in packages:
        if "source" not in package:
            continue
        if package["source"] != "registry+https://github.com/rust-lang/crates.io-index":
            raise ValueError(f"unrecognized Rust source for {package['name']}")
        key = f"{package['name']}-{package['version']}"
        name = f"{key}.crate"
        archive = next(
            (base / name for base in caches if (base / name).is_file()), None
        )
        if archive is None:
            raise FileNotFoundError(f"{name} missing from the offline caches")
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != package["checksum"]:
                raise ValueError(f"wrong Cargo.lock checksum for {name}")
            f.seek(0)
            with tarfile.open(fileobj=f, mode="r:gz") as tar:
                if any(
                    m.name.split("/")[0] != key or not (m.isfile() or m.isdir())
                    for m in tar
                ):
                    raise ValueError(f"unexpected contents in {name}")
                tar.extractall(vendor_dir, filter="data")
        root = vendor_dir / key
        files = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.is_file() and p.name != ".cargo-checksum.json"
        }
        (root / ".cargo-checksum.json").write_text(
            json.dumps({"package": package["checksum"], "files": files}, sort_keys=True)
        )
    (home / "config.toml").write_text(
        '[source.crates-io]\nreplace-with = "vendored"\n'
        "[source.vendored]\ndirectory = " + json.dumps(str(vendor_dir.resolve())) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lock", type=Path)
    p.add_argument("home", type=Path)
    p.add_argument("caches", nargs="+", type=Path)
    vendor(**vars(p.parse_args()))
