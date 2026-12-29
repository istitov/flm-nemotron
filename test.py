#!/usr/bin/env python3
"""Check all token byte strings and selected text requests without an NPU."""
# SPDX-License-Identifier: MIT
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def test(binary, key, model):
    family, size = ("nemotron3-nano", "4b") if key == "nano" else ("nemotron3.5-lightning", "30b-a3b")
    inventory = Path(__file__).with_name("models.json")
    files = json.loads(inventory.read_text())["models"][family][size]["file_records"]
    for entry in files:
        if entry["path"] in ("tokenizer.json", "chat_template.jinja"):
            digest = hashlib.sha256((model / entry["path"]).read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"{key} tokenizer inputs differ")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = environment.from_string((model / "chat_template.jinja").read_text())

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    def render(messages):
        return template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)

    def user(text):
        return {"role": "user", "content": text}

    def single(text):
        return encode(render([user(text)]))

    records, expected = [], []

    def add(request, result=None, held=(), rendered=None):
        row = dict(input=request, held=held)
        if rendered is not None:
            row["template"] = rendered
        records.append(json.dumps(row))
        expected.append(result)

    ask = "One word. Capital of France?"
    next_turn = "Which country is that in? One word."
    held = single(ask) + encode("Paris") + [11]
    add({"prompt": ask}, single(ask))
    add({"prompt": next_turn}, held + single(next_turn)[4:], held)
    add({"prompt": next_turn}, held=held[:-1])
    add({"prompt": "not a <|im_start|>turn"})
    add({"prompt": " \n  "})
    add({"prompt": ask, "images": ["example"]})
    add({"messages": [user(ask)], "tools": [{"type": "function"}]}, single(ask))
    add({"messages": [user(ask)], "tools": "bad"})
    add({"prompt": ask, "continue_final_message": True})
    for content in (ask, "Καλημέρα 🌍\nСколько будет 7 × 6?", "你好\u0000été", " x" * 981):
        add({"text_completion": True, "prompt": content}, encode(content), held)
        add({"prompt": content}, single(content))
    for n in (4097, 8192):
        content = " x" * n
        raw = encode(content)
        if len(raw) != n:
            raise ValueError(f"{key} context fixture must contain {n} tokens")
        add({"text_completion": True, "prompt": content}, raw)
    for messages in (
        [user(ask)],
        [{"role": "system", "content": "Answer briefly."}, user("夢と現実")],
        [user(ask), {"role": "assistant", "content": "Paris"}, user(next_turn)],
        [user("a"), {"role": "assistant", "content": "<think>test</think>b"}, user("c")],
    ):
        text = render(messages)
        add({"messages": messages}, encode(text), held, text)
    data = subprocess.run([binary, key, model], input=("\n".join(records) + "\n").encode(),
                          stdout=subprocess.PIPE, check=True).stdout
    output = io.BytesIO(data)
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in printable]
    alphabet = {chr(i): i for i in printable} | {chr(256+i): b for i, b in enumerate(other)}
    extra = tokenizer.get_added_tokens_decoder()
    for i in range(131072):
        expected_bytes = (extra[i].content.encode() if i in extra
                          else bytes(alphabet[c] for c in tokenizer.id_to_token(i)))
        length, = struct.unpack("<I", output.read(4))
        if output.read(length) != expected_bytes:
            raise ValueError(f"{key} token {i}")
    for i, (line, reference) in enumerate(zip(output.readlines(), expected, strict=True)):
        if json.loads(line) != reference:
            raise ValueError(f"{key} request {i}")
    print(f"{key} matched all 131072 token byte strings and {len(expected)} request cases")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[2] not in ("nano", "lightning"):
        raise SystemExit("Usage: test.py CHECK_BINARY nano|lightning MODEL_DIRECTORY")
    test(Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve())
